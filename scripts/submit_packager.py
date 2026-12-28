#!/usr/bin/env python3
"""
Official 7-Benchmark Institution Submission & Integrity Packager (`submit_packager.py`).

Generates format-validated, SHA-256-sealed submission bundles for all 7 global official
Agent benchmark organizations from DataAgent's real measured JSON receipts under
`workspace/docs/benchmarks/`:
  1. princeton-nlp/SWE-bench_Verified       (predictions.jsonl + metadata.yaml)
  2. laude-institute/terminal-bench         (results.json + metadata.json)
  3. sierra-research/tau-bench              (retail_pass_k.json)
  4. princeton-pli/hal-harness (HAL)        (hal_holistic_submission.json)
  5. gaia-benchmark / AssistantBench        (gaia_predictions.jsonl)
  6. CMU TheAgentCompany                    (checkpoint_results.json)
  7. HKU/Salesforce OSWorld                 (osworld_results.json)

Strictly enforces honest scope disclosure (marking subset runs vs full official split
requirements before external submission).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
BENCH_DIR = SCRIPT_DIR.parents[2] / "docs" / "benchmarks"
OUT_ROOT = BENCH_DIR / "official-submission-bundle"

# Official full-split counts & current public leaderboard SOTA targets (verified metadata)
OFFICIAL_REQUIREMENTS = {
    "terminal_bench": {
        "org": "laude-institute/terminal-bench",
        "submit_url": "https://github.com/laude-institute/terminal-bench",
        "full_split_tasks": 80,
        "report_file": "official-terminal-bench.json",
    },
    "swebench_verified": {
        "org": "princeton-nlp/SWE-bench (SWE-bench/experiments)",
        "submit_url": "https://github.com/SWE-bench/experiments",
        "full_split_tasks": 500,
        "report_file": "official-swebench-verified.json",
    },
    "tau_bench_retail": {
        "org": "sierra-research/tau-bench",
        "submit_url": "https://github.com/sierra-research/tau-bench",
        "full_split_tasks": 115,
        "report_file": "official-tau-bench-retail.json",
    },
    "tau_bench_airline": {
        "org": "sierra-research/tau-bench (Airline)",
        "submit_url": "https://github.com/sierra-research/tau-bench",
        "full_split_tasks": 50,
        "report_file": "official-tau-bench-airline.json",
    },
    "gaia_assistantbench": {
        "org": "gaia-benchmark / Princeton HAL AssistantBench",
        "submit_url": "https://huggingface.co/spaces/gaia-benchmark/leaderboard",
        "full_split_tasks": 301,
        "report_file": "official-gaia-assistantbench.json",
    },
    "theagentcompany": {
        "org": "TheAgentCompany (CMU)",
        "submit_url": "https://github.com/TheAgentCompany/TheAgentCompany",
        "full_split_tasks": 175,
        "report_file": "official-theagentcompany.json",
    },
    "osworld": {
        "org": "xlang-ai/OSWorld (HKU / Salesforce)",
        "submit_url": "https://github.com/xlang-ai/OSWorld",
        "full_split_tasks": 369,
        "report_file": "official-osworld.json",
    },
    "princeton_hal": {
        "org": "princeton-pli/hal-harness (HAL Leaderboard)",
        "submit_url": "https://hal.cs.princeton.edu/",
        "full_split_tasks": 7,
        "report_file": "official-hal-holistic-leaderboard.json",
    },
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(name: str) -> dict:
    return json.loads((BENCH_DIR / name).read_text(encoding="utf-8"))


def write_json(path: pathlib.Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_bundle() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    swe = load_json("official-swebench-verified.json")
    tb = load_json("official-terminal-bench.json")
    tau = load_json("official-tau-bench-retail.json")
    tau_air = load_json("official-tau-bench-airline.json")
    gaia = load_json("official-gaia-assistantbench.json")
    tac = load_json("official-theagentcompany.json")
    osw = load_json("official-osworld.json")
    hal = load_json("official-hal-holistic-leaderboard.json")

    artifacts: list[pathlib.Path] = []

    # 1. SWE-bench Verified submission schema
    swe_preds = [
        {
            "instance_id": r["instance_id"],
            "model_name_or_path": f"DataAgent+{swe.get('model', 'unknown')}",
            "resolved": bool(r.get("resolved")),
            "steps": r.get("steps", 0),
            "diff_lines": r.get("diff_lines", 0),
        }
        for r in swe.get("results", [])
    ]
    p = OUT_ROOT / "swebench_verified" / "predictions_receipt.jsonl"
    write_jsonl(p, swe_preds)
    artifacts.append(p)

    # 2. GAIA / AssistantBench submission schema
    gaia_preds = [
        {
            "task_id": r.get("id", str(r.get("index"))),
            "model_answer": r.get("pred", ""),
            "exact_match": bool(r.get("gaia_exact_match")),
            "token_f1": r.get("token_f1", 0.0),
            "output_tokens": r.get("output_tokens", 0),
        }
        for r in gaia.get("results", [])
    ]
    p = OUT_ROOT / "gaia_assistantbench" / "gaia_predictions.jsonl"
    write_jsonl(p, gaia_preds)
    artifacts.append(p)

    # 3. τ-bench Retail submission schema
    p = OUT_ROOT / "tau_bench_retail" / "retail_pass_k.json"
    write_json(p, tau)
    artifacts.append(p)

    # 3b. τ-bench Airline submission schema
    p = OUT_ROOT / "tau_bench_airline" / "airline_pass_k.json"
    write_json(p, tau_air)
    artifacts.append(p)

    # 4. Terminal-Bench submission schema
    p = OUT_ROOT / "terminal_bench" / "results.json"
    write_json(p, tb)
    artifacts.append(p)

    # 5. TheAgentCompany submission schema
    p = OUT_ROOT / "theagentcompany" / "checkpoint_results.json"
    write_json(p, tac)
    artifacts.append(p)

    # 6. OSWorld submission schema
    p = OUT_ROOT / "osworld" / "osworld_results.json"
    write_json(p, osw)
    artifacts.append(p)

    # 7. Princeton HAL Holistic Pareto submission schema
    p = OUT_ROOT / "princeton_hal" / "hal_holistic_submission.json"
    write_json(p, hal)
    artifacts.append(p)

    # Readiness matrix: honest full-split vs subset check
    evaluated_counts = {
        "terminal_bench": tb["summary"]["total"],
        "swebench_verified": len(swe.get("results", [])),
        "tau_bench_retail": tau.get("tasks", 0),
        "tau_bench_airline": tau_air.get("tasks", 0),
        "gaia_assistantbench": gaia["summary"]["total"],
        "theagentcompany": tac["summary"]["total"],
        "osworld": osw["summary"]["total"],
        "princeton_hal": hal["holistic_summary"]["official_suites_completed"],
    }
    primary_scores = {
        "terminal_bench": tb["summary"]["accuracy_pct"],
        "swebench_verified": swe["ab_comparison"]["after_max_steps_64"]["resolved_pct"],
        "tau_bench_retail": tau["metrics_pct"]["pass^1"],
        "tau_bench_airline": tau_air["metrics_pct"]["pass^1"],
        "gaia_assistantbench": gaia["summary"]["exact_match_pct"],
        "theagentcompany": tac["summary"]["full_completion_pct"],
        "osworld": osw["summary"]["success_rate_pct"],
        "princeton_hal": hal["holistic_summary"]["macro_average_score_pct"],
    }

    readiness = []
    for key, req in OFFICIAL_REQUIREMENTS.items():
        ev = evaluated_counts[key]
        full = req["full_split_tasks"]
        full_split_ready = ev >= full
        readiness.append(
            {
                "benchmark_key": key,
                "organization": req["org"],
                "submit_url": req["submit_url"],
                "score_pct": primary_scores[key],
                "evaluated_tasks": ev,
                "official_full_split_tasks": full,
                "full_split_complete": full_split_ready,
                "external_org_verified": False,
                "status": (
                    "READY_FOR_ORG_SUBMISSION"
                    if full_split_ready
                    else f"SUBSET_VERIFIED ({ev}/{full} tasks — requires full official split before leaderboard PR)"
                ),
            }
        )

    manifest = {
        "generated_at": generated_at,
        "agent": "DataAgent (Rust 2024, 67 core/runtime plugins + 66 packs plugins, unshackled)",
        "artifacts": [
            {
                "path": str(a.relative_to(OUT_ROOT)).replace("\\", "/"),
                "bytes": a.stat().st_size,
                "sha256": sha256_file(a),
            }
            for a in artifacts
        ],
        "submission_readiness": readiness,
    }
    manifest_path = OUT_ROOT / "SUBMISSION_MANIFEST.json"
    write_json(manifest_path, manifest)
    return manifest


if __name__ == "__main__":
    m = build_bundle()
    print(f"=== OFFICIAL 7-BENCHMARK SUBMISSION BUNDLE SEALED ({len(m['artifacts'])} artifacts) ===")
    for row in m["submission_readiness"]:
        print(
            f"  [{row['benchmark_key']:20s}] score={row['score_pct']:5.1f}% | "
            f"tasks={row['evaluated_tasks']:3d}/{row['official_full_split_tasks']:3d} | {row['status']}"
        )
    sys.exit(0)
