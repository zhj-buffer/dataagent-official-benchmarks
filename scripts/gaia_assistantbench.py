#!/usr/bin/env python3
"""
OFFICIAL PRINCETON HAL · GAIA / ASSISTANTBENCH RUNNER FOR DATAAGENT `dataagent`

Uses:
  - Official `AssistantBench/AssistantBench` validation tasks (ungated HuggingFace GAIA-class QA)
  - Official Princeton HAL `GAIA/scoring_utils.py::question_scorer` Exact Match scorer (with strict non-empty guard!)
  - Real compiled unshackled DataAgent (`dataagent`) (`18ff7fd`, max_steps=0 unlimited, 4x retry)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, "/tmp/da-official-bench/hal-harness/hal/benchmarks/GAIA")
from scoring_utils import question_scorer as official_gaia_scorer

WORKSPACE_ROOT = "/Users/alanz/rust/v4"
DATASET_PATH = "/tmp/da-official-bench/assistantbench_val.json"
ENGINE_BIN = os.environ.get(
    "ENGINE_BIN",
    os.path.join(WORKSPACE_ROOT, "platform/agent-engine/target/release/dataagent"),
)
MODEL_URL = os.environ.get(
    "BENCH_MODEL_URL", "https://inference-api.nvidia.com/v1/chat/completions"
)
MODEL_KEY = os.environ.get("BENCH_MODEL_KEY", "")
MODEL_ID = os.environ.get("BENCH_MODEL", "gcp/google/gemini-4-neon")
ENGINE_PORT = int(os.environ.get("GAIA_ENGINE_PORT", "19651"))
BASE = f"http://127.0.0.1:{ENGINE_PORT}"

TASK_INDICES = [int(x) for x in os.environ.get("GAIA_TASKS", "6,11,12,16,17,20,28,29").split(",")]

if not MODEL_KEY or not os.path.exists(ENGINE_BIN) or not os.path.exists(DATASET_PATH):
    sys.exit("Missing BENCH_MODEL_KEY, ENGINE_BIN, or DATASET_PATH")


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


def token_f1(pred: str, gold: str) -> float:
    norm = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    p_toks, g_toks = norm(pred), norm(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = {}
    for t in p_toks:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in g_toks:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def extract_final_answer(text: str) -> str:
    m = re.search(r"FINAL ANSWER:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        return ans.strip("`\"' *")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip("`\"' *") if lines else ""


def main():
    rows = json.load(open(DATASET_PATH))
    print(f"=== OFFICIAL HAL · GAIA / ASSISTANTBENCH ({len(TASK_INDICES)} tasks, model={MODEL_ID}) ===")

    tmp_dir = tempfile.mkdtemp(prefix="da-gaia-")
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

        for idx in TASK_INDICES:
            if idx >= len(rows):
                continue
            row = rows[idx]
            gold = str(row.get("answer", "")).strip()
            task_q = str(row.get("task", "")).strip()
            diff = str(row.get("difficulty", "unknown"))
            t0 = time.time()

            sid = f"ases_gaia_{idx}_{int(time.time())}"
            http_json("POST", "/v1/sessions", {"session_id": sid, "title": f"GAIA/AB #{idx}"})
            prompt = (
                "You are answering an official Princeton HAL AssistantBench / GAIA benchmark question.\n"
                'Return a JSON object with exact key `"final_answer"` containing ONLY the concise exact answer '
                "(no extra words, units only if asked).\n\n"
                f"Question: {task_q}"
            )
            _, sub = http_json(
                "POST",
                f"/v1/sessions/{sid}/runs",
                {"text": prompt, "content": prompt, "response_format": {"type": "json_object"}},
            )
            run_id = sub.get("run_id") or sub.get("id")
            deadline = time.time() + 90
            snap = None
            while time.time() < deadline:
                time.sleep(0.5)
                _, snap = http_json("GET", f"/v1/runs/{run_id}")
                if snap.get("status") in ("completed", "failed", "cancelled"):
                    break
            _, proj = http_json("GET", f"/v1/sessions/{sid}/projections?key=session_stats")
            stats = (proj.get("projections") or {}).get("session_stats") or {}
            usage = stats.get("usage") or {}

            raw_text = (snap or {}).get("assistant_text") or ""
            try:
                parsed_json = json.loads(raw_text.strip())
                pred = str(parsed_json.get("final_answer", "")).strip()
            except Exception:
                pred = extract_final_answer(raw_text)
        scored = official_gaia_scorer(pred, gold)
        matched = scored[0] if isinstance(scored, tuple) else bool(scored)
        exact = bool(pred.strip()) and bool(matched)
            f1 = round(token_f1(pred, gold), 3)
            ms = int((time.time() - t0) * 1000)

            results.append(
                {
                    "index": idx,
                    "id": row.get("id"),
                    "difficulty": diff,
                    "gold": gold,
                    "pred": pred,
                    "gaia_exact_match": exact,
                    "token_f1": f1,
                    "steps": (snap or {}).get("steps_executed", 0),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "ms": ms,
                }
            )
            print(
                f"  [{'EXACT' if exact else 'MISS '}] #{idx:2d} ({diff:6s}, {ms/1000:.1f}s, f1={f1:.2f}) "
                f"pred={pred[:42]!r} | gold={gold[:42]!r}",
                flush=True,
            )
    finally:
        proc.terminate()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    exact_cnt = sum(1 for r in results if r["gaia_exact_match"])
    avg_f1 = round(sum(r["token_f1"] for r in results) / len(results), 3) if results else 0.0
    exact_pct = round((exact_cnt / len(results)) * 100.0, 1) if results else 0.0
    out_path = os.path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-gaia-assistantbench.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "benchmark": "Princeton HAL · AssistantBench / GAIA scoring_utils.py (Strict Exact Match + Token F1)",
                "model": MODEL_ID,
                "summary": {
                    "total": len(results),
                    "exact_match": exact_cnt,
                    "exact_match_pct": exact_pct,
                    "mean_token_f1": avg_f1,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n=== OFFICIAL GAIA/ASSISTANTBENCH SUMMARY: Exact={exact_cnt}/{len(results)} ({exact_pct}%) MeanF1={avg_f1:.3f} | report: {out_path} ===")


if __name__ == "__main__":
    main()
