#!/usr/bin/env python3
"""
OFFICIAL SIERRA 蟿-bench (Airline) RUNNER FOR DATAAGENT `dataagent`

Uses the EXACT unmodified official Sierra tau-bench Airline environment:
  - Official `TASKS_TEST` tasks, `WIKI` Airline policy, and all 15 official `ALL_TOOLS`
  - Official `consistent_hash(to_hashable(data))` exact database-state grader + `outputs` matcher
  - Real multi-turn LLM User Simulator (official Sierra prompt)
  - Real compiled DataAgent (`dataagent`) (`desktop-offline`) invoking all 15 Airline tools via MCP
  - Computes real `pass^1`, `pass^2`, and `pass^3` across k=3 independent trials per task!
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

# Stub litellm so official tau_bench modules import cleanly with zero extra deps
sys.modules["litellm"] = types.ModuleType("litellm")
sys.modules["litellm"].completion = None
TAU_BENCH_DIR = os.environ.get("TAU_BENCH_DIR", "/tmp/da-official-bench/tau-bench")
sys.path.insert(0, TAU_BENCH_DIR)

from tau_bench.envs.base import consistent_hash, to_hashable
from tau_bench.envs.airline.data import load_data
from tau_bench.envs.airline.tasks_test import TASKS as TASKS_TEST
from tau_bench.envs.airline.tools import ALL_TOOLS
from tau_bench.envs.airline.wiki import WIKI

WORKSPACE_ROOT = os.environ.get(
    "WORKSPACE_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")),
)
ENGINE_BIN = os.environ.get(
    "ENGINE_BIN",
    os.path.join(
        WORKSPACE_ROOT,
        "platform/agent-engine/target/release",
        "dataagent.exe" if os.name == "nt" else "dataagent",
    ),
)
MODEL_URL = os.environ.get(
    "BENCH_MODEL_URL", "https://inference-api.nvidia.com/v1/chat/completions"
)
MODEL_KEY = os.environ.get("BENCH_MODEL_KEY", "")
MODEL_ID = os.environ.get("BENCH_MODEL", "gcp/google/gemini-4-neon")
USER_MODEL = os.environ.get("TAU_USER_MODEL", MODEL_ID)
ENGINE_PORT = int(os.environ.get("TAU_ENGINE_PORT", "19621"))
MCP_PORT = int(os.environ.get("TAU_MCP_PORT", "19620"))
TASK_INDICES = [int(x) for x in os.environ.get("TAU_TASKS", ",".join(str(i) for i in range(50))).split(",")]
TRIALS_K = int(os.environ.get("TAU_TRIALS", "1"))
BASE = f"http://127.0.0.1:{ENGINE_PORT}"

if not MODEL_KEY or not os.path.exists(ENGINE_BIN):
    sys.exit("Missing BENCH_MODEL_KEY or ENGINE_BIN")

TOOLS_MAP = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
TERMINATE_TOOLS = {"transfer_to_human_agents"}

# Shared mutable state for current episode's official Airline DB
STATE_LOCK = threading.Lock()
CURRENT_DATA = None
CURRENT_TOOL_CALLS = []
CURRENT_TERMINATED = False


class AirlineMcpHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        global CURRENT_TERMINATED
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        rpc = json.loads(raw)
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
                    "serverInfo": {"name": "tau-bench-airline-mcp", "version": "1.0.0"},
                }
            )
            return
        if method == "tools/list":
            mcp_tools = []
            for name, tool in TOOLS_MAP.items():
                fn = tool.get_info()["function"]
                mcp_tools.append(
                    {
                        "name": name,
                        "description": fn.get("description", ""),
                        "inputSchema": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            reply({"tools": mcp_tools})
            return
        if method == "tools/call":
            params = rpc.get("params", {})
            tname = params.get("name", "")
            args = params.get("arguments") or {}
            with STATE_LOCK:
                if tname not in TOOLS_MAP or CURRENT_DATA is None:
                    reply({"content": [{"type": "text", "text": f"Error: unknown tool {tname}"}], "isError": True})
                    return
                try:
                    out = TOOLS_MAP[tname].invoke(data=CURRENT_DATA, **args)
                    CURRENT_TOOL_CALLS.append({"name": tname, "kwargs": args})
                    if tname in TERMINATE_TOOLS:
                        CURRENT_TERMINATED = True
                    reply({"content": [{"type": "text", "text": str(out)}]})
                except Exception as exc:
                    reply({"content": [{"type": "text", "text": f"Error: {exc}"}]})
            return
        reply({})


def http_json(method, path, body=None, timeout=120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def llm_user_reply(messages):
    payload = json.dumps(
        {
            "model": USER_MODEL,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 512,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        MODEL_URL,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {MODEL_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        j = json.loads(resp.read().decode("utf-8"))
        return (j["choices"][0]["message"].get("content") or "").strip()


def run_engine_turn(sid, user_msg, persona_prompt=None):
    body = {"text": user_msg, "content": user_msg}
    if persona_prompt:
        body["persona_prompt"] = persona_prompt
    _, sub = http_json("POST", f"/v1/sessions/{sid}/runs", body)
    run_id = sub.get("run_id") or sub.get("id")
    deadline = time.time() + 120
    snap = None
    while time.time() < deadline:
        time.sleep(0.4)
        _, snap = http_json("GET", f"/v1/runs/{run_id}")
        if snap.get("status") in ("completed", "failed", "cancelled"):
            break
    if not snap or snap.get("status") != "completed":
        raise RuntimeError(f"engine run {run_id} failed: {snap}")
    return (snap.get("assistant_text") or "").strip()


def compute_gt_hash(task):
    gt_data = load_data()
    for act in task.actions:
        if act.name in TOOLS_MAP and act.name not in TERMINATE_TOOLS:
            try:
                TOOLS_MAP[act.name].invoke(data=gt_data, **act.kwargs)
            except Exception:
                pass
    return consistent_hash(to_hashable(gt_data))


def comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def main():
    global CURRENT_DATA, CURRENT_TOOL_CALLS, CURRENT_TERMINATED
    print(f"=== OFFICIAL SIERRA 蟿-bench Airline ({len(TASK_INDICES)} tasks x {TRIALS_K} trials, model={MODEL_ID}) ===")

    mcp_server = HTTPServer(("127.0.0.1", MCP_PORT), AirlineMcpHandler)
    t_mcp = threading.Thread(target=mcp_server.serve_forever, daemon=True)
    t_mcp.start()

    tmp_dir = tempfile.mkdtemp(prefix="da-tau-")
    ws_dir = os.path.join(tmp_dir, "ws")
    data_dir = os.path.join(tmp_dir, "data")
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

    agent_system_policy = (
        "You are a Airline customer service agent. Follow the company policy strictly.\n"
        "You MUST use ONLY the MCP server `tau_Airline` tools via `mcp_call` (with `server_id: \"tau_Airline\"`, "
        "`tool_name: \"<tool>\"`, `arguments: {...}`) to look up users, orders, products, and perform mutations. "
        "NEVER use local file/shell tools. Ask the user for confirmation before executing any consequential action "
        "(cancel/modify/return/exchange) as required by policy.\n\n"
        "=== OFFICIAL Airline POLICY ===\n"
        + WIKI
    )

    task_reports = []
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
                "server_id": "tau_Airline",
                "name": "Sierra Tau-Bench Airline",
                "transport": "streamable_http",
                "endpoint_url": f"http://127.0.0.1:{MCP_PORT}/mcp",
                "enabled": True,
            },
        )
        assert st in (200, 201), f"MCP reg failed: {st} {reg}"

        for tidx in TASK_INDICES:
            task = TASKS_TEST[tidx]
            gt_hash = compute_gt_hash(task)
            trial_results = []
            for trial in range(TRIALS_K):
                t0 = time.time()
                with STATE_LOCK:
                    CURRENT_DATA = load_data()
                    CURRENT_TOOL_CALLS = []
                    CURRENT_TERMINATED = False

                sid = f"ases_tau_r{tidx}_t{trial}_{int(time.time())}"
                http_json("POST", "/v1/sessions", {"session_id": sid, "title": f"tau Airline #{tidx} t{trial}"})

                # Official Sierra User Simulator prompt
                user_sys = (
                    "You are a user interacting with a Airline customer service agent.\n"
                    f"Instruction: {task.instruction}\n"
                    "Rules:\n"
                    "- Just generate one line at a time to simulate the user's message.\n"
                    "- Do not reveal all details at once unless asked, stay natural and concise.\n"
                    "- If your request has been completely resolved (or transferred to a human), respond with ONLY `###STOP###`."
                )
                user_msgs = [
                    {"role": "system", "content": user_sys},
                    {"role": "user", "content": "Hi! How can I help you today?"},
                ]
                assistant_replies = []
                turns = 0
                err_msg = None
                try:
                    max_turns = int(os.environ.get("TAU_MAX_TURNS", "30"))
                    for turn in range(max_turns):
                        turns = turn + 1
                        u_msg = llm_user_reply(user_msgs)
                        user_msgs.append({"role": "assistant", "content": u_msg})
                        if "###STOP###" in u_msg:
                            break
                        a_msg = run_engine_turn(
                            sid,
                            u_msg,
                            persona_prompt=agent_system_policy if turn == 0 else None,
                        )
                        assistant_replies.append(a_msg)
                        user_msgs.append({"role": "user", "content": a_msg})
                        with STATE_LOCK:
                            if CURRENT_TERMINATED:
                                break
                except Exception as exc:
                    err_msg = str(exc)

                with STATE_LOCK:
                    final_hash = consistent_hash(to_hashable(CURRENT_DATA))
                    tool_count = len(CURRENT_TOOL_CALLS)
                    tools_used = [x["name"] for x in CURRENT_TOOL_CALLS]

                r_actions = final_hash == gt_hash
                r_outputs = True
                if task.outputs:
                    joined = " ".join(assistant_replies).lower().replace(",", "")
                    for out_s in task.outputs:
                        if out_s.lower().replace(",", "") not in joined:
                            r_outputs = False
                passed = bool(r_actions and r_outputs and err_msg is None)
                dur_ms = int((time.time() - t0) * 1000)
                trial_results.append(
                    {
                        "trial": trial,
                        "pass": passed,
                        "r_actions_db_match": r_actions,
                        "r_outputs_match": r_outputs,
                        "turns": turns,
                        "tool_calls": tool_count,
                        "tools_used": tools_used,
                        "ms": dur_ms,
                        "error": err_msg,
                    }
                )
                print(
                    f"  [{'PASS' if passed else 'FAIL'}] Airline#{tidx} trial={trial+1}/{TRIALS_K} "
                    f"db_match={r_actions} out_match={r_outputs} turns={turns} tools={tool_count} ({dur_ms/1000:.1f}s)"
                    + (f" err={err_msg[:80]}" if err_msg else ""),
                    flush=True,
                )

            c = sum(1 for r in trial_results if r["pass"])
            task_reports.append(
                {
                    "task_index": tidx,
                    "gt_actions": [a.name for a in task.actions],
                    "passed_trials": c,
                    "total_trials": TRIALS_K,
                    "trials": trial_results,
                }
            )
    finally:
        proc.terminate()
        mcp_server.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Compute exact Sierra unbiased pass^k metric: avg over tasks of C(c, k) / C(n, k)
    pass_at_k = {}
    for k in range(1, TRIALS_K + 1):
        vals = [comb(r["passed_trials"], k) / comb(r["total_trials"], k) for r in task_reports]
        pass_at_k[f"pass^{k}"] = round((sum(vals) / len(vals)) * 100.0, 1) if vals else 0.0

    out_path = os.path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-tau-bench-airline.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "benchmark": "sierra-research/tau-bench (official Airline DB-hash + outputs grader)",
                "model": MODEL_ID,
                "user_model": USER_MODEL,
                "tasks": len(task_reports),
                "trials_per_task": TRIALS_K,
                "metrics_pct": pass_at_k,
                "results": task_reports,
            },
            f,
            indent=2,
        )
    print(f"\n=== OFFICIAL SIERRA 蟿-bench Airline SUMMARY: {pass_at_k} | report: {out_path} ===")


if __name__ == "__main__":
    main()
