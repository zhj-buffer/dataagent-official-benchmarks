# DataAgent 官方 7 大 Agent Benchmark 机构上报与全量复现手册

本文档记录 DataAgent (`platform/agent-engine` Rust 2024 + `platform/packs` 74 闭环插件) 针对全球 7 大官方 Agent Benchmark 机构的真实实弹跑分状态、SHA-256 封缄提交物路径，以及向各官方评测机构提交 PR / 轨迹获取官方榜单认可的标准步骤。

> **诚实披露原则**：本文严格区分「官方全集（Full Split）已达标可提交 (`READY_FOR_ORG_SUBMISSION`)」与「子集验证 (`SUBSET_VERIFIED`)」，绝不以子集分数冒充全集入榜；外部机构审核与入榜认可以各官方榜单公示为准。

---

## 一、7 大官方评测机构现状与提交通道总览

| # | 官方评测机构 / 榜单 | 官方全集规模 | 提交入口 | 当前实弹状态 | 阻塞 / 所需条件 |
|---|---|---:|---|---|---|
| 1 | **Sierra `τ-bench` (Retail + Airline)** | **Retail 115 + Airline 50 = 165 题** | `https://github.com/sierra-research/tau-bench` | **Retail `115/115` 全集完成：`98/115` (`pass^1 = 85.2%`)，已标记 `READY_FOR_ORG_SUBMISSION`**；Airline `50/50` 全集同步实测归档中 | 需使用外部 GitHub 账号提交 PR 并由 Sierra 维护者审核入榜 |
| 2 | **Princeton NLP `SWE-bench Verified`** | 500 题 | `https://github.com/SWE-bench/experiments` | 子集 `6/500` (`66.7%`, Flask+Pytest `4/4=100%`) | 需带 Docker Engine 的 Linux/macOS 宿主跑完全量 500 题并按 `predictions.jsonl` + `trajs/` 提 PR |
| 3 | **Laude Institute `Terminal-Bench`** | 80 题 | `https://github.com/laude-institute/terminal-bench` | 子集 `8/80` (`62.5%`, 有效容器 `5/5=100%`) | 需带 Docker Engine 的 Linux/macOS 宿主跑完全量 80 题 |
| 4 | **HKU / Salesforce `OSWorld`** | 369 题 | `https://github.com/xlang-ai/OSWorld` | 子集 `6/369` (`100.0%`) | 需带 Docker/VM 桌面环境的 Linux 宿主跑完全量 369 题 |
| 5 | **CMU `TheAgentCompany`** | 175 题 | `https://github.com/TheAgentCompany/TheAgentCompany` | 子集 `3/175` (`66.7%`) | 需带 Docker Compose 全栈沙箱的 Linux 宿主跑完全量 175 题 |
| 6 | **GAIA / AssistantBench (Princeton HAL)** | GAIA 301 / AB Val 33 | `https://huggingface.co/spaces/gaia-benchmark/leaderboard` | 8 题子集 `75.0%`；AssistantBench `33/33` 全量验证集纯离线基线 `24.2%` | 需接通带商业检索 Key/无头浏览器的联网轨迹跑完官方全集后上传 HuggingFace |
| 7 | **Princeton HAL Holistic Leaderboard** | 聚合全套官方轨迹 | `https://hal.cs.princeton.edu/` (`princeton-pli/hal-harness`) | 当前 6 套件宏均 `76.0%`（376+ 局） | 待上述 6 项全集完成后，经 `hal-eval` 上传完整成本-精度 Pareto 轨迹包 |

---

## 二、一键封缄与校验提交包

每次跑完新批次后，执行以下两行命令即可自动重算总榜并重新生成带 SHA-256 校验码的 7 机构标准提交包（输出至 `workspace/docs/benchmarks/official-submission-bundle/`）：

```bash
python3 workspace/scripts/benchmarks/official/hal_pareto.py
python3 workspace/scripts/benchmarks/official/submit_packager.py
```

校验清单路径：`workspace/docs/benchmarks/official-submission-bundle/SUBMISSION_MANIFEST.json`。

---

## 三、Linux / macOS Docker 宿主全量跑分复现命令

在具备 Docker Engine 与 `BENCH_MODEL_KEY` 的 Linux/macOS 节点上，执行以下命令补齐全部 4 项容器化官方全集：

```bash
# 1. 编译无上限最新 --release dataagent
cargo build --release --manifest-path platform/agent-engine/Cargo.toml -p dataagent --bin dataagent

# 2. SWE-bench Verified (500 题全量)
BENCH_MODEL_KEY="$BENCH_MODEL_KEY" node workspace/scripts/benchmarks/run-official-swebench-verified.mjs

# 3. Terminal-Bench (80 题全量)
BENCH_MODEL_KEY="$BENCH_MODEL_KEY" node workspace/scripts/benchmarks/run-official-terminal-bench.mjs

# 4. OSWorld (369 题全量)
BENCH_MODEL_KEY="$BENCH_MODEL_KEY" python3 workspace/scripts/benchmarks/official/osworld.py

# 5. TheAgentCompany (175 题全量)
BENCH_MODEL_KEY="$BENCH_MODEL_KEY" python3 workspace/scripts/benchmarks/official/theagentcompany.py
```
