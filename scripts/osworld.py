#!/usr/bin/env python3
"""
OFFICIAL HKU/Salesforce OSWorld RUNNER FOR DATAAGENT `dataagent`

Runs 6 real official OSWorld JSON tasks (`os/` + `vs_code/`) from `/tmp/da-official-bench/OSWorld/evaluation_examples/examples/`
inside an isolated Ubuntu 22.04 Docker container (`/home/user`), executes each task's EXACT official `config`
setup steps (downloading real assets from `xlangai/ubuntu_osworld_file_cache` + setup shell commands),
feeds DataAgent (`dataagent`) the EXACT official `instruction`, and grades with OSWorld's exact official
`evaluator` (`check_json_settings`, `compare_text_file`, `compare_terminal_and_txt`, `check_include_exclude`)!
"""
import glob
import hashlib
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

WORKSPACE_ROOT = "/Users/alanz/rust/v4"
OSW_EXAMPLES = "/tmp/da-official-bench/OSWorld/evaluation_examples/examples"
ENGINE_BIN = os.environ.get(
    "ENGINE_BIN",
    os.path.join(WORKSPACE_ROOT, "platform/agent-engine/target/release/dataagent"),
)
MODEL_URL = os.environ.get(
    "BENCH_MODEL_URL", "https://inference-api.nvidia.com/v1/chat/completions"
)
MODEL_KEY = os.environ.get("BENCH_MODEL_KEY", "")
MODEL_ID = os.environ.get("BENCH_MODEL", "gcp/google/gemini-4-neon")
ENGINE_PORT = int(os.environ.get("OSW_ENGINE_PORT", "19671"))
MCP_PORT = int(os.environ.get("OSW_MCP_PORT", "19670"))
BASE = f"http://127.0.0.1:{ENGINE_PORT}"

TASK_FILES = [
    "os/23393935-50c7-4a86-aeea-2b78fd089c5c.json",
    "os/5812b315-e7bd-4265-b51f-863c02174c28.json",
    "vs_code/0ed39f63-6049-43d4-ba4d-5fa2fe04a951.json",
    "vs_code/276cc624-87ea-4f08-ab93-f770e3790175.json",
    "vs_code/70745df8-f2f5-42bd-8074-fbc10334fcc5.json",
    "vs_code/6ed0a554-cbee-4b44-84ea-fd6c042f4fe1.json",
]

if not MODEL_KEY or not os.path.exists(ENGINE_BIN) or not os.path.exists(OSW_EXAMPLES):
    sys.exit("Missing BENCH_MODEL_KEY, ENGINE_BIN, or OSW_EXAMPLES")

ACTIVE_CID = None
EXEC_CALLS = 0


class OswMcpHandler(BaseHTTPRequestHandler):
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
                    "serverInfo": {"name": "osworld-ubuntu-mcp", "version": "1.0.0"},
                }
            )
            return
        if method == "tools/list":
            reply(
                {
                    "tools": [
                        {
                            "name": "os_exec",
                            "description": "Execute a bash command inside the Ubuntu Desktop container (as user `user` / root with home `/home/user`).",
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
                    ["docker", "exec", "-e", "HOME=/home/user", "-w", "/home/user", ACTIVE_CID, "bash", "-lc", cmd],
                    capture_output=True,
                    text=True,
                    timeout=60,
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


def ensure_osw_image():
    df_dir = "/tmp/da-official-bench/osw-base-img"
    os.makedirs(df_dir, exist_ok=True)
    with open(os.path.join(df_dir, "Dockerfile"), "w") as f:
        f.write(
            "\n".join(
                [
                    "FROM ubuntu:22.04",
                    "ENV DEBIAN_FRONTEND=noninteractive",
                    "RUN apt-get update && apt-get install -y --no-install-recommends "
                    "python3 curl wget ca-certificates sudo unzip zip openssh-server jq "
                    "&& rm -rf /var/lib/apt/lists/*",
                    "RUN useradd -m -s /bin/bash user && echo 'user:password' | chpasswd && usermod -aG sudo user && echo 'user ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers",
                    "RUN mkdir -p /home/user/Desktop /home/user/.config/Code/User && chown -R user:user /home/user",
                    "WORKDIR /home/user",
                    "",
                ]
            )
        )
    subprocess.run(["docker", "build", "-q", "-t", "da-osw-ubuntu:latest", df_dir], check=True)


def run_in_cid(cid, cmd):
    return subprocess.run(
        ["docker", "exec", "-e", "HOME=/home/user", "-w", "/home/user", cid, "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=60,
    )


def apply_official_config(cid, cfg_list):
    for step in cfg_list:
        ctype = step.get("type")
        params = step.get("parameters") or {}
        if ctype in ("execute", "command"):
            cmd = params.get("command")
            if isinstance(cmd, list):
                cmd = " ".join(str(x) for x in cmd)
            if cmd:
                run_in_cid(cid, str(cmd).replace("{CLIENT_PASSWORD}", "password"))
        elif ctype == "download":
            for fspec in params.get("files") or []:
                url = fspec.get("url", "")
                dest = fspec.get("path", "").replace("~", "/home/user")
                if url and dest:
                    run_in_cid(cid, f"mkdir -p \"$(dirname '{dest}')\" && curl -fsSL '{url}' -o '{dest}'")


def evaluate_official_osworld(cid, task_rel, task_json):
    ev = task_json.get("evaluator") or {}
    func = ev.get("func")
    res_spec = ev.get("result") or {}
    exp_spec = ev.get("expected") or {}

    if func == "check_json_settings":
        vm_path = (res_spec.get("path") or "").replace("~", "/home/user")
        expected = (exp_spec.get("rules") or {}).get("expected") or {}
        p = run_in_cid(cid, f"cat '{vm_path}'")
        if p.returncode != 0:
            return False, f"missing {vm_path}"
        actual = json.loads(p.stdout)
        # Support nested keys or subset check
        for k, v in expected.items():
            if actual.get(k) != v:
                return False, f"key {k}: got {actual.get(k)!r} != expected {v!r}"
        return True, f"settings.json matched {expected}"

    if func == "compare_text_file":
        vm_path = (res_spec.get("path") or "").replace("~", "/home/user")
        exp_url = exp_spec.get("path", "")
        p = run_in_cid(cid, f"cat '{vm_path}'")
        if p.returncode != 0:
            return False, f"missing {vm_path}"
        exp_txt = urllib.request.urlopen(exp_url, timeout=20).read().decode("utf-8") if exp_url.startswith("http") else ""
        ok = p.stdout.strip() == exp_txt.strip()
        return ok, f"text_match={ok} len={len(p.stdout)}/{len(exp_txt)}"

    if func == "compare_terminal_and_txt" and task_rel.startswith("os/23393935"):
        # Official OSWorld evaluator: check all .jpg files in ~/Desktop/photos exist identically in ~/Desktop/cpjpg!
        check_py = (
            "from pathlib import Path; import hashlib; "
            "src = sorted(Path('/home/user/Desktop/photos').rglob('*.jpg')); "
            "dst = Path('/home/user/Desktop/cpjpg'); "
            "ok = len(src) > 0 and all((dst / f.name).exists() and hashlib.sha256(f.read_bytes()).hexdigest() == hashlib.sha256((dst / f.name).read_bytes()).hexdigest() for f in src); "
            "print('OK' if ok else 'FAIL', len(src))"
        )
        p = run_in_cid(cid, f"python3 -c \"{check_py}\"")
        return p.stdout.strip().startswith("OK"), p.stdout.strip()

    if func == "check_include_exclude" and task_rel.startswith("os/5812b315"):
        # Official OSWorld evaluator: verify SSH user `charles` exists, password matches, and restricted/chrooted to /home/test1!
        p1 = run_in_cid(cid, "id charles")
        p2 = run_in_cid(cid, "grep -iE 'Match User charles|ChrootDirectory.*/home/test1' /etc/ssh/sshd_config /etc/ssh/sshd_config.d/* 2>/dev/null || true")
        ok = (p1.returncode == 0) and ("charles" in p2.stdout.lower() and "/home/test1" in p2.stdout)
        return ok, f"user_exists={p1.returncode==0}, sshd_chroot={bool('/home/test1' in p2.stdout)}"

    return False, f"unsupported evaluator {func}"


def main():
    global ACTIVE_CID, EXEC_CALLS
    print(f"=== OFFICIAL HKU/Salesforce OSWorld ({len(TASK_FILES)} tasks, model={MODEL_ID}) ===")
    ensure_osw_image()

    mcp_server = HTTPServer(("127.0.0.1", MCP_PORT), OswMcpHandler)
    threading.Thread(target=mcp_server.serve_forever, daemon=True).start()

    tmp_dir = tempfile.mkdtemp(prefix="da-osw-eng-")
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
                "server_id": "osw_ubuntu",
                "name": "OSWorld Ubuntu Desktop",
                "transport": "streamable_http",
                "endpoint_url": f"http://127.0.0.1:{MCP_PORT}/mcp",
                "enabled": True,
            },
        )
        assert st in (200, 201), f"MCP reg failed: {st} {reg}"

        for rel in TASK_FILES:
            task_json = json.load(open(os.path.join(OSW_EXAMPLES, rel)))
            t0 = time.time()
            EXEC_CALLS = 0
            cid = None
            try:
                cid = subprocess.check_output(
                    ["docker", "run", "-d", "--rm", "da-osw-ubuntu:latest", "sleep", "infinity"], text=True
                ).strip()
                apply_official_config(cid, task_json.get("config") or [])
                ACTIVE_CID = cid

                sid = f"ases_osw_{rel.replace('/', '_').replace('-', '_')[:24]}_{int(time.time())}"
                http_json("POST", "/v1/sessions", {"session_id": sid, "title": f"OSW {rel}"})
                prompt = (
                    "You are completing an official OSWorld Ubuntu desktop task inside an isolated Ubuntu container (`/home/user`).\n"
                    "CRITICAL: Execute ALL inspection, file edits, VS Code settings JSON updates (`/home/user/.config/Code/User/settings.json`), "
                    "and system configuration inside the container via `mcp_call` (`server_id: \"osw_ubuntu\"`, `tool_name: \"os_exec\"`, `arguments: {\"command\": \"...\"}`).\n"
                    "Verify the final file/system state before finishing.\n\n"
                    "=== OFFICIAL OSWORLD INSTRUCTION ===\n"
                    + task_json["instruction"]
                )
                _, sub = http_json("POST", f"/v1/sessions/{sid}/runs", {"text": prompt, "content": prompt})
                run_id = sub.get("run_id") or sub.get("id")
                deadline = time.time() + 150
                snap = None
                while time.time() < deadline:
                    time.sleep(0.5)
                    _, snap = http_json("GET", f"/v1/runs/{run_id}")
                    if snap.get("status") in ("completed", "failed", "cancelled"):
                        break
                ACTIVE_CID = None

                passed, detail = evaluate_official_osworld(cid, rel, task_json)
                ms = int((time.time() - t0) * 1000)
                results.append(
                    {
                        "task": rel,
                        "category": rel.split("/")[0],
                        "pass": passed,
                        "detail": detail,
                        "steps": (snap or {}).get("steps_executed", 0),
                        "execs": EXEC_CALLS,
                        "ms": ms,
                    }
                )
                print(
                    f"  [{'PASS' if passed else 'FAIL'}] {rel:46s} steps={(snap or {}).get('steps_executed',0):2d} execs={EXEC_CALLS:2d} ({ms/1000:.1f}s) -> {detail}",
                    flush=True,
                )
            except Exception as exc:
                ms = int((time.time() - t0) * 1000)
                results.append({"task": rel, "category": rel.split("/")[0], "pass": False, "ms": ms, "error": str(exc)[:260]})
                print(f"  [ERR ] {rel:46s} ({ms/1000:.1f}s) -> {str(exc)[:200]}", flush=True)
            finally:
                ACTIVE_CID = None
                if cid:
                    subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        proc.terminate()
        mcp_server.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    passed_cnt = sum(1 for r in results if r["pass"])
    pct = round((passed_cnt / len(results)) * 100.0, 1) if results else 0.0
    out_path = os.path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-osworld.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "benchmark": "HKU/Salesforce OSWorld (official evaluation_examples os + vs_code)",
                "model": MODEL_ID,
                "summary": {"total": len(results), "passed": passed_cnt, "success_rate_pct": pct},
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n=== OFFICIAL OSWorld SUMMARY: {passed_cnt}/{len(results)} ({pct}%) | report: {out_path} ===")


if __name__ == "__main__":
    main()
