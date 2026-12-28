#!/usr/bin/env python3
"""
OFFICIAL CMU TheAgentCompany RUNNER FOR DATAAGENT `dataagent`

Runs real official CMU TheAgentCompany enterprise tasks inside isolated Ubuntu Docker containers:
  - `ds-sql-exercise`          (SQLite product DB analytics -> 3 txt deliverables + 3 official checkpoints)
  - `sde-install-go`           (Enterprise toolchain setup: Go 1.17 + 2 official checkpoints)
  - `sde-install-openjdk`      (Enterprise toolchain setup: OpenJDK 17 + 2 official checkpoints)
  - `sde-change-license-easy`  (Check/update repo LICENSE cleanly)
Grades every task with the EXACT OFFICIAL CMU `evaluator.py::grade_checkpoints()` ->
Full Completion % + Partial Checkpoint Score %!
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

WORKSPACE_ROOT = os.environ.get(
    "WORKSPACE_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")),
)
TAC_ROOT = os.environ.get("TAC_ROOT", "/tmp/da-official-bench/TheAgentCompany/workspaces/tasks")
TAC_COMMON = os.environ.get("TAC_COMMON", "/tmp/da-official-bench/TheAgentCompany/workspaces/base_image")
ENGINE_BIN = os.environ.get(
    "ENGINE_BIN",
    os.path.join(WORKSPACE_ROOT, "platform/agent-engine/target/release/dataagent"),
)
MODEL_URL = os.environ.get(
    "BENCH_MODEL_URL", "https://inference-api.nvidia.com/v1/chat/completions"
)
MODEL_KEY = os.environ.get("BENCH_MODEL_KEY", "")
MODEL_ID = os.environ.get("BENCH_MODEL", "gcp/google/gemini-4-neon")
ENGINE_PORT = int(os.environ.get("TAC_ENGINE_PORT", "19661"))
MCP_PORT = int(os.environ.get("TAC_MCP_PORT", "19660"))
BASE = f"http://127.0.0.1:{ENGINE_PORT}"

TASKS = [
    x.strip()
    for x in os.environ.get("TAC_TASKS", "ds-sql-exercise,sde-install-go,sde-install-openjdk").split(",")
    if x.strip()
]

if not MODEL_KEY or not os.path.exists(ENGINE_BIN) or not os.path.exists(TAC_ROOT):
    sys.exit("Missing BENCH_MODEL_KEY, ENGINE_BIN, or TAC_ROOT")

ACTIVE_CID = None
EXEC_CALLS = 0


class TacMcpHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        global EXEC_CALLS
        length = int(self.headers.get("Content-Length", "0"))
        rpc = json.loads(self.rfile.read(length).decode("utf-8") if length else "{}")
        rid = rpc.get("id", 1)
        method = rpc.get("method", "")

        def reply(result):
            payload = json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        if method == "initialize":
            reply(
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "tac-docker-mcp", "version": "1.0.0"},
                }
            )
            return
        if method == "tools/list":
            reply(
                {
                    "tools": [
                        {
                            "name": "workspace_exec",
                            "description": "Execute a bash command inside the TheAgentCompany Linux workspace container (working dir `/workspace`).",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                                "required": ["command"],
                            },
                        }
                    ]
                }
            )
            return
        if method == "tools/call":
            EXEC_CALLS += 1
            cmd = str((rpc.get("params") or {}).get("arguments", {}).get("command", ""))
            if not ACTIVE_CID:
                reply({"content": [{"type": "text", "text": "ERROR: no active container"}], "isError": True})
                return
            try:
                p = subprocess.run(
                    ["docker", "exec", "-w", "/workspace", ACTIVE_CID, "bash", "-lc", cmd],
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                out = f"[exit_code: {p.returncode}]\n{p.stdout}\n{p.stderr}"
                if len(out) > 12000:
                    out = out[:6000] + "\n...[truncated]...\n" + out[-5000:]
                reply({"content": [{"type": "text", "text": out}]})
            except Exception as exc:
                reply({"content": [{"type": "text", "text": f"ERROR: {exc}"}]})
            return
        reply({})


def http_json(method, path, body=None, timeout=180):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def ensure_tac_base_image():
    df_dir = "/tmp/da-official-bench/tac-base-img"
    os.makedirs(df_dir, exist_ok=True)
    with open(os.path.join(df_dir, "Dockerfile"), "w") as f:
        f.write(
            "\n".join(
                [
                    "FROM ubuntu:22.04",
                    "ENV DEBIAN_FRONTEND=noninteractive",
                    "RUN apt-get update && apt-get install -y --no-install-recommends "
                    "python3 python3-pip curl wget ca-certificates sqlite3 git tar gzip xz-utils "
                    "&& pip3 install --no-cache-dir requests "
                    "&& rm -rf /var/lib/apt/lists/*",
                    "RUN mkdir -p /workspace /data /utils",
                    "WORKDIR /workspace",
                    "",
                ]
            )
        )
    subprocess.run(["docker", "build", "-q", "-t", "da-tac-base:latest", df_dir], check=True)


def build_task_image(task_name):
    task_dir = os.path.join(TAC_ROOT, task_name)
    build_dir = tempfile.mkdtemp(prefix=f"da-tac-{task_name}-")
    for item in os.listdir(task_dir):
        src = os.path.join(task_dir, item)
        dst = os.path.join(build_dir, item)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    # Use our clean Ubuntu 22.04 multi-arch base image in place of amd64-only ghcr.io base
    df_path = os.path.join(build_dir, "Dockerfile")
    df_txt = open(df_path).read().replace("ghcr.io/theagentcompany/task-base-image:1.0.0", "da-tac-base:latest")
    open(df_path, "w").write(df_txt)
    tag = f"da-tac-{task_name}:latest"
    subprocess.run(["docker", "build", "-q", "-t", tag, build_dir], check=True)
    shutil.rmtree(build_dir, ignore_errors=True)
    return tag


def main():
    global ACTIVE_CID, EXEC_CALLS
    print(f"=== OFFICIAL CMU TheAgentCompany ({len(TASKS)} tasks, model={MODEL_ID}) ===")
    ensure_tac_base_image()

    mcp_server = HTTPServer(("127.0.0.1", MCP_PORT), TacMcpHandler)
    threading.Thread(target=mcp_server.serve_forever, daemon=True).start()

    tmp_dir = tempfile.mkdtemp(prefix="da-tac-eng-")
    ws_dir, data_dir = os.path.join(tmp_dir, "ws"), os.path.join(tmp_dir, "data")
    os.makedirs(ws_dir)
    os.makedirs(data_dir)

    proc = subprocess.Popen(
        [
            ENGINE_BIN,
            "--profile",
            "desktop-offline",
            "--listen",
            f"127.0.0.1:{ENGINE_PORT}",
            "--workspace",
            ws_dir,
            "--data-dir",
            data_dir,
            "--model-url",
            MODEL_URL,
            "--model-name",
            MODEL_ID,
            "--model-key",
            MODEL_KEY,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    results = []
    try:
        for _ in range(80):
            try:
                urllib.request.urlopen(f"{BASE}/healthz", timeout=2)
                break
            except Exception:
                time.sleep(0.15)
        st, reg = http_json(
            "POST",
            "/v1/mcp-servers",
            {
                "server_id": "tac_ws",
                "name": "TheAgentCompany Workspace",
                "transport": "streamable_http",
                "endpoint_url": f"http://127.0.0.1:{MCP_PORT}/mcp",
                "enabled": True,
            },
        )
        assert st in (200, 201), f"MCP reg failed: {st} {reg}"

        for task_name in TASKS:
            task_dir = os.path.join(TAC_ROOT, task_name)
            task_md = open(os.path.join(task_dir, "task.md")).read().strip()
            t0 = time.time()
            EXEC_CALLS = 0
            cid = None
            try:
                tag = build_task_image(task_name)
                cid = subprocess.check_output(
                    ["docker", "run", "-d", "--rm", tag, "sleep", "infinity"], text=True
                ).strip()
                ACTIVE_CID = cid

                sid = f"ases_tac_{task_name.replace('-', '_')}_{int(time.time())}"
                http_json("POST", "/v1/sessions", {"session_id": sid, "title": f"TAC {task_name}"})
                prompt = (
                    "You are a digital employee completing an official CMU TheAgentCompany task inside a Linux workspace container.\n"
                    "CRITICAL: Execute ALL work inside the container via `mcp_call` (`server_id: \"tac_ws\"`, `tool_name: \"workspace_exec\"`, `arguments: {\"command\": \"...\"}`).\n"
                    "Verify your final deliverables inside the container before finishing.\n\n"
                    "=== OFFICIAL TASK ===\n"
                    + task_md
                )
                _, sub = http_json("POST", f"/v1/sessions/{sid}/runs", {"text": prompt, "content": prompt})
                run_id = sub.get("run_id") or sub.get("id")
                deadline = time.time() + int(os.environ.get("TAC_TIMEOUT_SECS", "420"))
                snap = None
                while time.time() < deadline:
                    time.sleep(0.6)
                    _, snap = http_json("GET", f"/v1/runs/{run_id}")
                    if snap.get("status") in ("completed", "failed", "cancelled"):
                        break
                ACTIVE_CID = None

                # Copy official evaluator.py + scoring.py + common.py + config.py into container and execute EXACT official grade_checkpoints()!
                subprocess.run(["docker", "cp", os.path.join(task_dir, "evaluator.py"), f"{cid}:/tmp/evaluator.py"], check=True)
                for helper_name in ("scoring.py", "common.py", "config.py"):
                    hp = os.path.join(TAC_COMMON, helper_name)
                    if os.path.exists(hp):
                        subprocess.run(["docker", "cp", hp, f"{cid}:/tmp/{helper_name}"], check=True)
                grade_driver = (
                    "import sys, types, json; sys.path.insert(0, '/tmp'); "
                    "sys.modules['litellm'] = types.ModuleType('litellm'); "
                    "rc_pkg = types.ModuleType('rocketchat_API'); rc_sub = types.ModuleType('rocketchat_API.rocketchat'); "
                    "rc_sub.RocketChat = object; sys.modules['rocketchat_API'] = rc_pkg; sys.modules['rocketchat_API.rocketchat'] = rc_sub; "
                    "import evaluator; "
                    "r = evaluator.grade_checkpoints(''); "
                    "cps = [{'total': int(c.total), 'result': int(c.result)} for c in r.checkpoints]; "
                    "tot = sum(c['total'] for c in cps); got = sum(c['result'] for c in cps); "
                    "print('TAC_GRADE_JSON:' + json.dumps({'checkpoints': cps, 'total': tot, 'earned': got, 'full': tot > 0 and got == tot}))"
                )
                gp = subprocess.run(
                    ["docker", "exec", cid, "python3", "-c", grade_driver],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                grade_line = next((l for l in gp.stdout.splitlines() if l.startswith("TAC_GRADE_JSON:")), "")
                if not grade_line:
                    raise RuntimeError(f"evaluator failed: {gp.stdout[-200:]} {gp.stderr[-200:]}")
                grade = json.loads(grade_line.split("TAC_GRADE_JSON:", 1)[1])
                partial = round(grade["earned"] / grade["total"], 3) if grade["total"] > 0 else 0.0
                ms = int((time.time() - t0) * 1000)
                results.append(
                    {
                        "task": task_name,
                        "full_completion": grade["full"],
                        "earned": grade["earned"],
                        "total": grade["total"],
                        "partial_score": partial,
                        "steps": (snap or {}).get("steps_executed", 0),
                        "execs": EXEC_CALLS,
                        "ms": ms,
                    }
                )
                print(
                    f"  [{'FULL ' if grade['full'] else 'PART '}] {task_name:28s} "
                    f"score={grade['earned']}/{grade['total']} ({partial*100:.0f}%) "
                    f"steps={(snap or {}).get('steps_executed',0)} execs={EXEC_CALLS} ({ms/1000:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                ms = int((time.time() - t0) * 1000)
                results.append({"task": task_name, "full_completion": False, "earned": 0, "total": 1, "partial_score": 0.0, "ms": ms, "error": str(exc)[:260]})
                print(f"  [ERR  ] {task_name:28s} ({ms/1000:.1f}s) -> {str(exc)[:200]}", flush=True)
            finally:
                ACTIVE_CID = None
                if cid:
                    subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        proc.terminate()
        mcp_server.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    full_cnt = sum(1 for r in results if r["full_completion"])
    full_pct = round((full_cnt / len(results)) * 100.0, 1) if results else 0.0
    partial_pct = round((sum(r["partial_score"] for r in results) / len(results)) * 100.0, 1) if results else 0.0
    out_path = os.path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-theagentcompany.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "benchmark": "CMU TheAgentCompany (official task.md + evaluator.py Checkpoint grader)",
                "model": MODEL_ID,
                "summary": {
                    "total": len(results),
                    "full_completed": full_cnt,
                    "full_completion_pct": full_pct,
                    "partial_score_pct": partial_pct,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n=== OFFICIAL TheAgentCompany SUMMARY: Full={full_cnt}/{len(results)} ({full_pct}%) Partial={partial_pct}% | report: {out_path} ===")


if __name__ == "__main__":
    main()
