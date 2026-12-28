#!/usr/bin/env node
/**
 * OFFICIAL TERMINAL-BENCH RUNNER FOR DATAAGENT `dataagent`
 *
 * Uses the EXACT unmodified official Terminal-Bench tasks (`/tmp/da-official-bench/terminal-bench/original-tasks/`),
 * builds each task's EXACT official Dockerfile in Docker, bridges `docker exec` into DataAgent (`dataagent`)
 * via a Streamable-HTTP MCP tool (`container_exec`), sends the EXACT official `task.yaml` instruction,
 * then copies the official `tests/` + `run-tests.sh` into the container AFTER the agent finishes and grades
 * with the EXACT official pytest grader!
 */
import { execFileSync, spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const WORKSPACE_ROOT = process.env.WORKSPACE_ROOT || path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "../../..");
const TB_ROOT = process.env.TB_ROOT || "/tmp/da-official-bench/terminal-bench/original-tasks";
const ENGINE_BIN =
  process.env.ENGINE_BIN ||
  path.join(WORKSPACE_ROOT, "platform/agent-engine/target/release/dataagent");
const MODEL_URL =
  process.env.BENCH_MODEL_URL || "https://inference-api.nvidia.com/v1/chat/completions";
const MODEL_KEY = process.env.BENCH_MODEL_KEY || "";
const MODEL_ID = process.env.BENCH_MODEL || "gcp/google/gemini-4-neon";
const ENGINE_PORT = Number(process.env.TB_ENGINE_PORT || 19611);
const MCP_PORT = Number(process.env.TB_MCP_PORT || 19610);
const BASE = `http://127.0.0.1:${ENGINE_PORT}`;

const TASKS = (
  process.env.TB_TASKS ||
  "broken-python,analyze-access-logs,bank-trans-filter,assign-seats,ancient-puzzle,catch-me-if-you-can,acl-permissions-inheritance,cancel-async-tasks"
)
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

if (!MODEL_KEY || !fs.existsSync(ENGINE_BIN) || !fs.existsSync(TB_ROOT)) {
  console.error("Missing BENCH_MODEL_KEY, ENGINE_BIN, or TB_ROOT");
  process.exit(2);
}

// Ephemeral Ed25519 keypair for local dataagent auth
const { publicKey: PUB, privateKey: PRIV } = crypto.generateKeyPairSync("ed25519");
const PUB_HEX = PUB.export({ type: "spki", format: "der" }).subarray(-32).toString("hex");
function signJwt() {
  const b64u = (v) => Buffer.from(JSON.stringify(v)).toString("base64url");
  const now = Math.floor(Date.now() / 1000);
  const hdr = b64u({ alg: "EdDSA", typ: "JWT", kid: "tb-k1" });
  const pay = b64u({
    sub: "usr_tb_01",
    uid: "usr_tb_01",
    tid: "tnt_01jkb000000000000000000001",
    tenant_id: "tnt_01jkb000000000000000000001",
    role: "admin",
    roles: ["admin"],
    iat: now,
    exp: now + 7200,
  });
  const sig = crypto.sign(null, Buffer.from(`${hdr}.${pay}`), PRIV).toString("base64url");
  return `${hdr}.${pay}.${sig}`;
}
const JWT = signJwt();

// Parse instruction + difficulty from official task.yaml without external YAML dep
function readTaskYaml(taskDir) {
  const raw = fs.readFileSync(path.join(taskDir, "task.yaml"), "utf8");
  const diff = (raw.match(/^difficulty:\s*(.+)$/m)?.[1] || "unknown").trim();
  const cat = (raw.match(/^category:\s*(.+)$/m)?.[1] || "unknown").trim();
  const lines = raw.split(/\r?\n/);
  let instruction = "";
  for (let i = 0; i < lines.length; i++) {
    if (/^instruction:\s*\|-?\s*$/.test(lines[i])) {
      const buf = [];
      for (let j = i + 1; j < lines.length; j++) {
        if (/^[a-zA-Z0-9_-]+:/.test(lines[j])) break;
        buf.push(lines[j].replace(/^  /, ""));
      }
      instruction = buf.join("\n").trim();
      break;
    } else if (/^instruction:\s+.+$/.test(lines[i])) {
      instruction = lines[i].replace(/^instruction:\s+/, "").trim().replace(/^["']|["']$/g, "");
      break;
    }
  }
  return { difficulty: diff, category: cat, instruction };
}

// Active container ID targeted by MCP `container_exec`
let activeContainerId = null;
let containerExecCalls = 0;

function startMcpBridge() {
  const srv = http.createServer((req, res) => {
    if (req.method !== "POST") {
      res.writeHead(405).end();
      return;
    }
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
        respond({
          protocolVersion: "2025-03-26",
          capabilities: { tools: {} },
          serverInfo: { name: "terminal-bench-docker-mcp", version: "1.0.0" },
        });
        return;
      }
      if (rpc.method === "tools/list") {
        respond({
          tools: [
            {
              name: "container_exec",
              description:
                "Execute a bash command inside the target Linux Docker container for this Terminal-Bench task. Always use this tool (not host shell/files) to inspect, edit, build, and verify inside the container.",
              inputSchema: {
                type: "object",
                properties: {
                  command: { type: "string", description: "Bash command to run inside the container" },
                },
                required: ["command"],
              },
            },
          ],
        });
        return;
      }
      if (rpc.method === "tools/call") {
        containerExecCalls += 1;
        const cmd = String(rpc.params?.arguments?.command || "");
        if (!activeContainerId) {
          respond({ content: [{ type: "text", text: "ERROR: no active container" }], isError: true });
          return;
        }
        try {
          const out = execFileSync("docker", ["exec", activeContainerId, "bash", "-lc", cmd], {
            encoding: "utf8",
            timeout: 45_000,
            maxBuffer: 4 * 1024 * 1024,
            stdio: ["ignore", "pipe", "pipe"],
          });
          const clipped = out.length > 12000 ? out.slice(0, 6000) + "\n...[truncated]...\n" + out.slice(-5000) : out;
          respond({ content: [{ type: "text", text: `[exit_code: 0]\n${clipped}` }] });
        } catch (err) {
          const stdout = String(err.stdout || "");
          const stderr = String(err.stderr || "");
          const combined = (`[exit_code: ${err.status ?? 1}]\n${stdout}\n${stderr}`).slice(0, 12000);
          respond({ content: [{ type: "text", text: combined }] });
        }
        return;
      }
      respond({});
    });
  });
  return new Promise((resolve) => srv.listen(MCP_PORT, "127.0.0.1", () => resolve(srv)));
}

async function httpJson(method, p, body = undefined) {
  const r = await fetch(`${BASE}${p}`, {
    method,
    headers: {
      Authorization: `Bearer ${JWT}`,
      "X-Tenant-Id": "tnt_01jkb000000000000000000001",
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(180_000),
  });
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch {}
  return { status: r.status, ok: r.ok, json, text };
}

async function main() {
  console.log(`=== OFFICIAL TERMINAL-BENCH (${TASKS.length} tasks, model=${MODEL_ID}) ===`);
  const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "da-tb-"));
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
    // Wait healthz
    for (let i = 0; i < 80; i++) {
      try { if ((await fetch(`${BASE}/healthz`)).ok) break; } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    // Hot-register container_exec MCP server on dataagent!
    const reg = await httpJson("POST", "/v1/mcp-servers", {
      server_id: "tbench",
      name: "Terminal-Bench Docker",
      transport: "streamable_http",
      endpoint_url: `http://127.0.0.1:${MCP_PORT}/mcp`,
      enabled: true,
    });
    if (!reg.ok) throw new Error(`MCP register failed: ${reg.status} ${reg.text}`);

    for (const taskName of TASKS) {
      const taskDir = path.join(TB_ROOT, taskName);
      const meta = readTaskYaml(taskDir);
      const imgTag = `da-tb-${taskName}:latest`;
      let cid = null;
      const t0 = Date.now();
      containerExecCalls = 0;
      try {
        console.log(`\n--> [TB] Building official Dockerfile for ${taskName} (${meta.difficulty} / ${meta.category})...`);
        execFileSync("docker", ["build", "-q", "-t", imgTag, taskDir], {
          encoding: "utf8",
          timeout: Number(process.env.TB_BUILD_TIMEOUT_MS || 600_000),
          stdio: ["ignore", "pipe", "pipe"],
        });
        cid = execFileSync("docker", ["run", "-d", "--rm", imgTag, "sleep", "infinity"], {
          encoding: "utf8",
          timeout: 30_000,
        }).trim();
        activeContainerId = cid;

        // Run DataAgent on the EXACT official task instruction!
        const sid = `ases_tb_${taskName.replace(/[^a-z0-9]/gi, "_")}_${Date.now().toString(36)}`;
        await httpJson("POST", "/v1/sessions", { session_id: sid, title: `TB ${taskName}` });
        const prompt = [
          "You are solving an official Terminal-Bench task inside an isolated Linux Docker container.",
          "CRITICAL: Execute ALL inspection, file edits, installations, and verifications INSIDE the Docker container by calling the MCP tool `mcp_call` with `server_id: \"tbench\"`, `tool_name: \"container_exec\"`, and `arguments: { \"command\": \"...\" }` (or calling `tbench__container_exec` if directly exposed). Do NOT edit host files.",
          "Always verify your solution inside the container before finishing.",
          "",
          "=== OFFICIAL TASK INSTRUCTION ===",
          meta.instruction,
        ].join("\n");

        const sub = await httpJson("POST", `/v1/sessions/${sid}/runs`, { text: prompt, content: prompt });
        if (!sub.ok) throw new Error(`submit HTTP ${sub.status}: ${sub.text.slice(0, 160)}`);
        const runId = sub.json?.run_id || sub.json?.id;
        let snap = null;
        const deadline = Date.now() + Number(process.env.TB_RUN_TIMEOUT_MS || 420_000);
        while (Date.now() < deadline) {
          await new Promise((r) => setTimeout(r, 600));
          const g = await httpJson("GET", `/v1/runs/${runId}`);
          if (g.ok && g.json) {
            snap = g.json;
            if (["completed", "failed", "cancelled"].includes(snap.status)) break;
          }
        }
        activeContainerId = null;

        // Copy OFFICIAL tests/ + run-tests.sh into container AFTER agent finishes and run official grader!
        execFileSync("docker", ["exec", cid, "sh", "-c", "rm -rf /tests && mkdir -p /tests"], { stdio: "pipe" });
        for (const ent of fs.readdirSync(path.join(taskDir, "tests"))) {
          execFileSync("docker", ["cp", path.join(taskDir, "tests", ent), `${cid}:/tests/${ent}`], { stdio: "pipe" });
        }
        const runTestsHost = path.join(taskDir, "run-tests.sh");
        let gradeOut = "";
        let passed = false;
        if (fs.existsSync(runTestsHost)) {
          execFileSync("docker", ["cp", runTestsHost, `${cid}:/run-tests.sh`], { stdio: "pipe" });
          try {
            // Fail-closed sentinel grading: write /tmp/da_grade.{log,rc} detached inside container
            // so remote Docker stream truncation can NEVER produce a false-positive PASS!
            execFileSync(
              "docker",
              [
                "exec",
                "-d",
                "-e",
                "TEST_DIR=/tests",
                cid,
                "bash",
                "-lc",
                "rm -f /tmp/da_grade.rc /tmp/da_grade.log; sed -i 's/\\r$//' /run-tests.sh /tests/*.sh 2>/dev/null || true; bash /run-tests.sh > /tmp/da_grade.log 2>&1; echo $? > /tmp/da_grade.rc",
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
            const hasPassProof = /\bpassed\b|PASSED|\bOK\b/i.test(gradeOut);
            const hasFailSummary = /\b[1-9]\d*\s+(failed|errors?)\b/i.test(gradeOut);
            passed = rcStr === "0" && hasPassProof && !hasFailSummary;
          } catch (ge) {
            gradeOut = `${ge.stdout || ""}\n${ge.stderr || ""}`;
            passed = false;
          }
        } else {
          try {
            gradeOut = execFileSync(
              "docker",
              ["exec", "-e", "TEST_DIR=/tests", cid, "pytest", "/tests/test_outputs.py", "-rA"],
              { encoding: "utf8", timeout: 120_000, stdio: ["ignore", "pipe", "pipe"] },
            );
            passed = true;
          } catch (ge) {
            gradeOut = `${ge.stdout || ""}\n${ge.stderr || ""}`;
            passed = false;
          }
        }

        const ms = Date.now() - t0;
        const tail = gradeOut.trim().split(/\r?\n/).slice(-5).join(" | ").slice(0, 260);
        results.push({
          task: taskName,
          difficulty: meta.difficulty,
          category: meta.category,
          pass: passed,
          ms,
          steps: snap?.steps_executed ?? 0,
          container_exec_calls: containerExecCalls,
          run_status: snap?.status || "timeout",
          grader_tail: tail,
        });
        console.log(
          `  [${passed ? "PASS" : "FAIL"}] ${taskName} (${meta.difficulty}, ${(ms / 1000).toFixed(1)}s, steps=${snap?.steps_executed ?? 0}, execs=${containerExecCalls}) -> ${tail}`,
        );
      } catch (err) {
        const ms = Date.now() - t0;
        const msg = err instanceof Error ? err.message : String(err);
        results.push({ task: taskName, difficulty: meta.difficulty, category: meta.category, pass: false, ms, error: msg.slice(0, 300) });
        console.error(`  [ERR ] ${taskName} (${(ms / 1000).toFixed(1)}s) -> ${msg.slice(0, 240)}`);
      } finally {
        activeContainerId = null;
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

  const passed = results.filter((r) => r.pass).length;
  const pct = results.length ? ((passed / results.length) * 100).toFixed(1) : "0.0";
  const outPath = path.join(WORKSPACE_ROOT, "workspace/docs/benchmarks/official-terminal-bench.json");
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(
    outPath,
    JSON.stringify({ generated_at: new Date().toISOString(), benchmark: "laude-institute/terminal-bench (official Docker + pytest)", model: MODEL_ID, summary: { total: results.length, passed, accuracy_pct: Number(pct) }, results }, null, 2) + "\n",
  );
  console.log(`\n=== OFFICIAL TERMINAL-BENCH SUMMARY: ${passed}/${results.length} (${pct}%) | report: ${outPath} ===`);
}

main().catch((e) => {
  console.error("FATAL:", e);
  process.exit(1);
});
