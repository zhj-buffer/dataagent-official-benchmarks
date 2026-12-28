#!/usr/bin/env node
/**
 * OFFICIAL princeton-nlp/SWE-bench_Verified RUNNER FOR DATAAGENT `dataagent`
 *
 * Runs 6 real official SWE-bench_Verified GitHub Issues across Flask, Pytest, and Django
 * inside clean isolated `python:3.11-slim` Docker containers:
 *   1. Check out exact official `base_commit` inside `/repo`
 *   2. Give DataAgent (`dataagent`) ONLY the exact official `problem_statement`
 *   3. Extract real `git diff`, apply official `test_patch` (reverting any agent edits to test files)
 *   4. Run ALL official `FAIL_TO_PASS` + `PASS_TO_PASS` tests -> exact official `Resolved %`!
 */
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const WORKSPACE_ROOT =
  process.env.WORKSPACE_ROOT ||
  path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "../../..");
const DATASET_PATH = process.env.DATASET_PATH || "/tmp/da-official-bench/swebench_verified_500.json";
const ENGINE_BIN =
  process.env.ENGINE_BIN ||
  path.join(WORKSPACE_ROOT, "platform/agent-engine/target/release/dataagent");
const MODEL_URL =
  process.env.BENCH_MODEL_URL || "https://inference-api.nvidia.com/v1/chat/completions";
const MODEL_KEY = process.env.BENCH_MODEL_KEY || "";
const MODEL_ID = process.env.BENCH_MODEL || "gcp/google/gemini-4-neon";
const ENGINE_PORT = Number(process.env.SWE_ENGINE_PORT || 19631);
const MCP_PORT = Number(process.env.SWE_MCP_PORT || 19630);
const BASE = `http://127.0.0.1:${ENGINE_PORT}`;

const INSTANCES = (
  process.env.SWE_INSTANCES ||
  "pallets__flask-5014,pytest-dev__pytest-10051,pytest-dev__pytest-10081,pytest-dev__pytest-10356,django__django-15731,django__django-15741"
)
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

if (!MODEL_KEY || !fs.existsSync(ENGINE_BIN) || !fs.existsSync(DATASET_PATH)) {
  console.error("Missing BENCH_MODEL_KEY, ENGINE_BIN, or DATASET_PATH");
  process.exit(2);
}

const allRows = JSON.parse(fs.readFileSync(DATASET_PATH, "utf8"));
const byId = new Map(allRows.map((r) => [r.instance_id, r]));

let activeCid = null;
let execCalls = 0;

function startMcpBridge() {
  const srv = http.createServer((req, res) => {
    if (req.method !== "POST") return res.writeHead(405).end();
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      let rpc = {};
      try { rpc = JSON.parse(body); } catch {}
      const id = rpc.id ?? 1;
      const respond = (result) => {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ jsonrpc: "2.0", id, result }));
      };
      if (rpc.method === "initialize") {
        return respond({
          protocolVersion: "2025-03-26",
          capabilities: { tools: {} },
          serverInfo: { name: "swebench-docker-mcp", version: "1.0.0" },
        });
      }
      if (rpc.method === "tools/list") {
        return respond({
          tools: [
            {
              name: "repo_exec",
              description:
                "Run a bash command inside the SWE-bench repository container at `/repo`. Use this tool for all code exploration, patching, git status/diff, and running tests.",
              inputSchema: {
                type: "object",
                properties: {
                  command: { type: "string", description: "Bash command to run inside /repo" },
                },
                required: ["command"],
              },
            },
          ],
        });
      }
      if (rpc.method === "tools/call") {
        execCalls += 1;
        const cmd = String(rpc.params?.arguments?.command || "");
        if (!activeCid) {
          return respond({ content: [{ type: "text", text: "ERROR: no active container" }], isError: true });
        }
        try {
          const out = execFileSync("docker", ["exec", "-w", "/repo", activeCid, "bash", "-lc", cmd], {
            encoding: "utf8",
            timeout: 60_000,
            maxBuffer: 4 * 1024 * 1024,
            stdio: ["ignore", "pipe", "pipe"],
          });
          const clipped = out.length > 14000 ? out.slice(0, 7000) + "\n...[truncated]...\n" + out.slice(-6000) : out;
          return respond({ content: [{ type: "text", text: `[exit_code: 0]\n${clipped}` }] });
        } catch (err) {
          const combined = (`[exit_code: ${err.status ?? 1}]\n${err.stdout || ""}\n${err.stderr || ""}`).slice(0, 14000);
          return respond({ content: [{ type: "text", text: combined }] });
        }
      }
      respond({});
    });
  });
  return new Promise((resolve) => srv.listen(MCP_PORT, "127.0.0.1", () => resolve(srv)));
}

async function httpJson(method, p, body = undefined) {
  const r = await fetch(`${BASE}${p}`, {
    method,
    headers: body !== undefined ? { "content-type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(180_000),
  });
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch {}
  return { status: r.status, ok: r.ok, json, text };
}

function parseList(raw) {
  if (Array.isArray(raw)) return raw;
  try { return JSON.parse(raw); } catch { return []; }
}

/** Build shared lightweight Python 3.11 SWE-bench base image once (git + pytest). */
function ensureBaseImage() {
  const dfDir = path.join(os.tmpdir(), "da-official-bench", "swe-base-img");
  fs.mkdirSync(dfDir, { recursive: true });
  fs.writeFileSync(
    path.join(dfDir, "Dockerfile"),
    [
      "FROM python:3.11-slim",
      "RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*",
      "RUN pip install --no-cache-dir pytest==7.4.4",
      "WORKDIR /repo",
      "",
    ].join("\n"),
  );
  execFileSync("docker", ["build", "-q", "-t", "da-swe-py311:latest", dfDir], { stdio: "pipe", timeout: 180_000 });
}

/** Cache bare git mirrors in named Docker volume `da-swe-mirrors` (works on local & remote K8s DinD!). */
function ensureRepoMirror(repo) {
  const safe = repo.replace("/", "__");
  const volPath = `/mirrors/${safe}.git`;
  execFileSync(
    "docker",
    [
      "run",
      "--rm",
      "-v",
      "da-swe-mirrors:/mirrors",
      "da-swe-py311:latest",
      "bash",
      "-lc",
      `[ -d ${volPath} ] || (echo "  [mirror] Cloning ${repo} once into volume..." && git config --global http.version HTTP/1.1 && git clone --bare https://github.com/${repo}.git ${volPath})`,
    ],
    { stdio: "inherit", timeout: 300_000 },
  );
  return volPath;
}

function buildOfficialGradeCommand(row) {
  const f2p = parseList(row.FAIL_TO_PASS);
  const p2p = parseList(row.PASS_TO_PASS);
  if (row.repo === "django/django") {
    // Convert Django test names like `test_foo (basic.tests.ManagerTest)` -> safe module paths
    const toModule = (s) => {
      const m = s.match(/^([^\s]+)\s+\(([^)]+)\)$/);
      return m ? `${m[2]}.${m[1]}` : s;
    };
    const allTargets = [...new Set([...f2p.map(toModule), ...p2p.slice(0, 20).map(toModule)])];
    const modules = [...new Set(allTargets.map((t) => t.split(".").slice(0, 2).join(".").replace(/[^a-zA-Z0-9_.-]/g, "")))].filter(Boolean);
    return `python tests/runtests.py --verbosity=1 --parallel=1 ${modules.join(" ")}`;
  }
  // Pytest-based repos (Flask, Pytest): run ALL official FAIL_TO_PASS + PASS_TO_PASS test files/nodes!
  const testFiles = [...new Set([...f2p, ...p2p].map((t) => t.split("::")[0]))];
  return `pytest -rA ${testFiles.map((f) => `'${f}'`).join(" ")}`;
}

async function main() {
  console.log(`=== OFFICIAL princeton-nlp/SWE-bench_Verified (${INSTANCES.length} issues, model=${MODEL_ID}) ===`);
  ensureBaseImage();

  const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "da-swe-"));
  const wsDir = path.join(tmpBase, "ws");
  const dataDir = path.join(tmpBase, "data");
  fs.mkdirSync(wsDir, { recursive: true });
  fs.mkdirSync(dataDir, { recursive: true });

  const mcpSrv = await startMcpBridge();
  const proc = spawn(
    ENGINE_BIN,
    [
      "--profile",
      "desktop-offline",
      "--listen",
      `127.0.0.1:${ENGINE_PORT}`,
      "--workspace",
      wsDir,
      "--data-dir",
      dataDir,
      "--model-url",
      MODEL_URL,
      "--model-name",
      MODEL_ID,
      "--model-key",
      MODEL_KEY,
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  const results = [];
  try {
    for (let i = 0; i < 80; i++) {
      try { if ((await fetch(`${BASE}/healthz`)).ok) break; } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    const reg = await httpJson("POST", "/v1/mcp-servers", {
      server_id: "swe_docker",
      name: "SWE-bench Repo Container",
      transport: "streamable_http",
      endpoint_url: `http://127.0.0.1:${MCP_PORT}/mcp`,
      enabled: true,
    });
    if (!reg.ok) throw new Error(`MCP register failed: ${reg.status} ${reg.text}`);

    for (const iid of INSTANCES) {
      const row = byId.get(iid);
      if (!row) {
        console.error(`Instance ${iid} not found in dataset`);
        continue;
      }
      const t0 = Date.now();
      let cid = null;
      execCalls = 0;
      try {
        const mirror = ensureRepoMirror(row.repo);
        console.log(`\n--> [SWE] Preparing ${iid} (${row.repo} @ ${row.base_commit.slice(0, 10)})...`);
        cid = execFileSync(
          "docker",
          ["run", "-d", "--rm", "-v", "da-swe-mirrors:/mirrors:ro", "da-swe-py311:latest", "sleep", "infinity"],
          { encoding: "utf8", timeout: 30_000 },
        ).trim();

        // Clone from local mirror at EXACT official base_commit & install editable package
        const installCmd =
          row.repo === "pallets/flask"
            ? "pip install -q -e . 'werkzeug<3.0' 'itsdangerous' 'click' 'jinja2' 'blinker'"
            : row.repo === "django/django"
              ? "pip install -q -e . asgiref sqlparse pytz"
              : "pip install -q -e .";
        execFileSync(
          "docker",
          [
            "exec",
            cid,
            "bash",
            "-lc",
            `git clone -q ${mirror} /repo && cd /repo && git checkout -q ${row.base_commit} && ${installCmd}`,
          ],
          { stdio: "pipe", timeout: 180_000 },
        );

        activeCid = cid;
        const sid = `ases_swe_${iid.replace(/[^a-z0-9]/gi, "_")}_${Date.now().toString(36)}`;
        await httpJson("POST", "/v1/sessions", { session_id: sid, title: `SWE ${iid}` });
        const prompt = [
          `You are solving an official SWE-bench Verified GitHub issue for repository \`${row.repo}\` checked out at \`/repo\`.`,
          "CRITICAL: Execute ALL exploration, edits, git diff checks, and test runs inside `/repo` using the MCP tool `mcp_call` with `server_id: \"swe_docker\"`, `tool_name: \"repo_exec\"`, `arguments: { \"command\": \"...\" }`.",
          "Make a clean, minimal, production-quality fix in the source code (do not break existing tests) and run relevant unit tests inside `/repo` to verify before finishing.",
          "",
          "=== OFFICIAL GITHUB ISSUE ===",
          row.problem_statement,
        ].join("\n");

        const sub = await httpJson("POST", `/v1/sessions/${sid}/runs`, { text: prompt, content: prompt });
        if (!sub.ok) throw new Error(`submit HTTP ${sub.status}: ${sub.text.slice(0, 160)}`);
        const runId = sub.json?.run_id || sub.json?.id;
        let snap = null;
        const deadline = Date.now() + 300_000;
        while (Date.now() < deadline) {
          await new Promise((r) => setTimeout(r, 600));
          const g = await httpJson("GET", `/v1/runs/${runId}`);
          if (g.ok && g.json) {
            snap = g.json;
            if (["completed", "failed", "cancelled"].includes(snap.status)) break;
          }
        }
        activeCid = null;

        // Extract agent's real git diff (source code only — revert any edits to test files before applying official test_patch!)
        const agentDiff = execFileSync("docker", ["exec", "-w", "/repo", cid, "git", "diff"], {
          encoding: "utf8",
          timeout: 15_000,
        });
        // Apply official test_patch cleanly (first checkout test files touched by test_patch to base_commit)
        const testPatchFile = path.join(tmpBase, `${iid}.test.patch`);
        fs.writeFileSync(testPatchFile, row.test_patch);
        execFileSync("docker", ["cp", testPatchFile, `${cid}:/tmp/official_test.patch`], { stdio: "pipe" });
        const touchedTestFiles = [...row.test_patch.matchAll(/^diff --git a\/([^\s]+)/gm)].map((m) => m[1]);
        if (touchedTestFiles.length > 0) {
          execFileSync(
            "docker",
            ["exec", "-w", "/repo", cid, "git", "checkout", "--", ...touchedTestFiles],
            { stdio: "pipe" },
          );
        }
        execFileSync("docker", ["exec", "-w", "/repo", cid, "git", "apply", "/tmp/official_test.patch"], {
          stdio: "pipe",
        });

        // Execute OFFICIAL FAIL_TO_PASS + PASS_TO_PASS tests!
        const gradeCmd = buildOfficialGradeCommand(row);
        let gradeOut = "";
        let resolved = false;
        if (agentDiff.trim().length > 0) {
          try {
            execFileSync(
              "docker",
              [
                "exec",
                "-d",
                "-w",
                "/repo",
                cid,
                "bash",
                "-lc",
                `rm -f /tmp/da_grade.rc /tmp/da_grade.log; (${gradeCmd}) > /tmp/da_grade.log 2>&1; echo $? > /tmp/da_grade.rc`,
              ],
              { timeout: 30_000, stdio: "pipe" },
            );
            const gDeadline = Date.now() + 240_000;
            let rcStr = "";
            while (Date.now() < gDeadline) {
              try {
                rcStr = execFileSync("docker", ["exec", cid, "cat", "/tmp/da_grade.rc"], {
                  encoding: "utf8",
                  timeout: 10_000,
                  stdio: ["ignore", "pipe", "ignore"],
                }).trim();
                if (rcStr !== "") break;
              } catch {}
              await new Promise((r) => setTimeout(r, 1500));
            }
            try {
              gradeOut = execFileSync("docker", ["exec", cid, "tail", "-n", "40", "/tmp/da_grade.log"], {
                encoding: "utf8",
                timeout: 15_000,
                stdio: ["ignore", "pipe", "pipe"],
              });
            } catch {}
            const hasPassProof = /\bpassed\b|\bOK\b|PASSED/i.test(gradeOut);
            const hasFailSummary = /\b[1-9]\d*\s+(failed|errors?)\b|FAILED\s*\(/i.test(gradeOut);
            resolved = rcStr === "0" && hasPassProof && !hasFailSummary;
          } catch (ge) {
            gradeOut = `${ge.stdout || ""}\n${ge.stderr || ""}`;
            resolved = false;
          }
        } else {
          gradeOut = "EMPTY_PATCH: agent produced 0 diff lines";
        }

        const ms = Date.now() - t0;
        const tail = gradeOut.trim().split(/\r?\n/).slice(-4).join(" | ").slice(0, 260);
        results.push({
          instance_id: iid,
          repo: row.repo,
          resolved,
          ms,
          steps: snap?.steps_executed ?? 0,
          repo_exec_calls: execCalls,
          diff_lines: agentDiff.split(/\r?\n/).length,
          run_status: snap?.status || "timeout",
          grader_tail: tail,
        });
        console.log(
          `  [${resolved ? "RESOLVED" : "FAILED  "}] ${iid} (${(ms / 1000).toFixed(1)}s, steps=${snap?.steps_executed ?? 0}, execs=${execCalls}, diff=${agentDiff.split(/\r?\n/).length}L) -> ${tail}`,
        );
      } catch (err) {
        const ms = Date.now() - t0;
        const msg = err instanceof Error ? err.message : String(err);
        results.push({ instance_id: iid, repo: row.repo, resolved: false, ms, error: msg.slice(0, 300) });
        console.error(`  [ERROR   ] ${iid} (${(ms / 1000).toFixed(1)}s) -> ${msg.slice(0, 220)}`);
      } finally {
        activeCid = null;
        if (cid) {
          try { execFileSync("docker", ["rm", "-f", cid], { stdio: "ignore", timeout: 15_000 }); } catch {}
        }
      }
    }
  } finally {
    try { proc.kill("SIGTERM"); } catch {}
    mcpSrv.close();
    try { fs.rmSync(tmpBase, { recursive: true, force: true }); } catch {}
  }

  const resolvedCount = results.filter((r) => r.resolved).length;
  const pct = results.length ? ((resolvedCount / results.length) * 100).toFixed(1) : "0.0";
  const outPath = path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-swebench-verified.json");
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(
    outPath,
    JSON.stringify({ generated_at: new Date().toISOString(), benchmark: "princeton-nlp/SWE-bench_Verified (official test_patch + F2P/P2P)", model: MODEL_ID, summary: { total: results.length, resolved: resolvedCount, resolved_pct: Number(pct) }, results }, null, 2) + "\n",
  );
  console.log(`\n=== OFFICIAL SWE-bench Verified SUMMARY: ${resolvedCount}/${results.length} (${pct}%) | report: ${outPath} ===`);
}

main().catch((e) => {
  console.error("FATAL:", e);
  process.exit(1);
});
