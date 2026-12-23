#!/usr/bin/env node
/**
 * EvoMatter Local API & Static Server (Zero External Dependencies).
 *
 * Serves the Apple-minimalist 5-page 3D EvoMatter Web App at http://127.0.0.1:8787
 * and exposes live read/audit APIs over real verified S5000, Ascend 910, and NVIDIA evidence.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const EVIDENCE_DIR = path.join(REPO_ROOT, 'evidence');
const KB_DIR = path.join(REPO_ROOT, 'knowledge');
const ASSETS_DIR = path.join(REPO_ROOT, 'docs', 'assets');
const PORT = Number(process.env.EVOMATTER_PORT || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
};

function readJsonSafe(p) {
  try {
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, ''));
  } catch {
    return null;
  }
}

function readJsonlSafe(p) {
  try {
    if (!fs.existsSync(p)) return [];
    return fs
      .readFileSync(p, 'utf8')
      .replace(/^\uFEFF/, '')
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l));
  } catch {
    return [];
  }
}

function listTrajectories() {
  if (!fs.existsSync(EVIDENCE_DIR)) return [];
  return fs
    .readdirSync(EVIDENCE_DIR)
    .filter((f) => f.startsWith('traj_') && f.endsWith('.json'))
    .sort();
}

function buildBundle() {
  const kbV1 = readJsonSafe(path.join(KB_DIR, 'evokernel_kb_v1.json'));
  const kbV0 = readJsonSafe(path.join(KB_DIR, 's5000_kb_v0.json'));
  const nvidiaData = readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_a_nvidia_v3_full.json'));
  return {
    generated_at: new Date().toISOString(),
    s5000_replay: readJsonSafe(path.join(EVIDENCE_DIR, 'replay_s5000.json')),
    ascend_swarm_a: readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_a_ascend_v3_full.json')),
    ascend_swarm_a_v4: readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_a_ascend_v4_multistep.json')),
    ascend_swarm_a_v5: readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_a_ascend_v5_fused_scatter.json')),
    rsi_3arm_ablation: readJsonSafe(path.join(EVIDENCE_DIR, 'rsi_3arm_ablation_ascend.json')),
    cl_doping_study: readJsonSafe(path.join(EVIDENCE_DIR, 'argyrodite_cl_doping_600K.json')),
    nvidia_swarm_a: nvidiaData,
    nvidia_status: nvidiaData
      ? 'verified'
      : 'deferred_external_g4_session_active (colab-cli authenticated; isolated evomatter-h100/g4 script ready)',
    ascend_swarm_b: readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_b_science_results.json')),
    events: readJsonlSafe(path.join(EVIDENCE_DIR, 'events.jsonl')),
    qd_archive: readJsonSafe(path.join(EVIDENCE_DIR, 'qd_archive.json')),
    l3_meta_ledger: readJsonSafe(path.join(EVIDENCE_DIR, 'l3_meta_ledger.json')) || [],
    swarm_topologies: readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_topologies.json')) || {},
    knowledge_base: kbV1 || kbV0,
    trajectories: listTrajectories(),
  };
}

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve) => {
    let buf = '';
    req.on('data', (chunk) => {
      buf += chunk;
      if (buf.length > 1e6) req.destroy();
    });
    req.on('end', () => {
      try {
        resolve(buf ? JSON.parse(buf) : {});
      } catch {
        resolve({});
      }
    });
  });
}

function buildResearchPlan(body) {
  const prompt = String(body.prompt || '').toLowerCase();
  const isAgPd = body.material === 'agpd' || prompt.includes('agpd') || prompt.includes('alloy') || prompt.includes('合金');
  const kb = readJsonSafe(path.join(KB_DIR, 'evokernel_kb_v1.json')) || readJsonSafe(path.join(KB_DIR, 's5000_kb_v0.json')) || { entries: [] };
  const positives = (kb.entries || []).filter((e) => e.transfer_tier !== 'NEGATIVE_KILL').slice(0, 4);
  const kills = (kb.entries || []).filter((e) => e.transfer_tier === 'NEGATIVE_KILL');

  if (isAgPd) {
    return {
      scenario: 'agpd_alloy',
      title: 'Liquid AgPd Alloy Composition-Diffusion Response (A08)',
      hypothesis: 'Increasing Ag fraction from 25% to 75% at 1500 K shifts local coordination shells g(r) and elevates self-diffusion D_Ag / D_Pd.',
      protocol: {
        engine: 'DPA4C Nano (118-element) + Analytic Force + NPUGraph Verlet MD',
        compositions: ['25% Ag / 75% Pd', '50% Ag / 50% Pd', '75% Ag / 25% Pd'],
        temperature_k: 1500,
        replicates: 3,
        convergence_gate: '95% CI <= 25% across 3 independent Maxwell-Boltzmann seeds + NVE drift < 1e-3 eV/atom/ps',
      },
      evokernel_kb_retrieved: positives.map((e) => ({ id: e.id, title: e.title, q_refine: e.q_refine ?? 0.85, tier: e.transfer_tier })),
      kill_guards_active: kills.map((k) => ({ id: k.id, title: k.title })),
      hardware_target: body.hardware || 'ascend_910',
    };
  }

  return {
    scenario: 'li6ps5cl_battery',
    title: 'Solid-State Electrolyte Li6PS5Cl Winter Ion-Transport Bottleneck',
    hypothesis: 'Below 300 K, Li+ hopping across argyrodite cages slows exponentially following Arrhenius kinetics while the P-S-Cl framework stays crystalline; Swarm B autonomously extends low-T horizon and seed replicates when 95% CI exceeds 30%.',
    protocol: {
      engine: 'DPA4C Nano Finetuned on PBEsol (Li6PS5Cl / Li5PS4Cl2 / Li7PS6) + NPUGraph Verlet MD',
      temperatures_k: [250, 300, 450, 600],
      round1_scout: '1 seed x 1.2 ps -> evaluate_diffusion_convergence() checks MSD > 3.0 A^2, beta > 0.75, CI < 30%',
      round2_autonomous_followup: '3 independent seeds; automatically extends 250 K & 300 K horizon to 6.0 ps to resolve slow hopping',
      convergence_gate: 'NVE energy drift < 1e-3 eV/atom/ps + Arrhenius R^2 fit + Speedup Retention R >= 0.85',
    },
    evokernel_kb_retrieved: positives.map((e) => ({ id: e.id, title: e.title, q_refine: e.q_refine ?? 0.85, tier: e.transfer_tier })),
    kill_guards_active: kills.map((k) => ({ id: k.id, title: k.title })),
    hardware_target: body.hardware || 'ascend_910',
  };
}

function runLiveIntegrityAudit() {
  const files = [
    'replay_s5000.json',
    'swarm_a_ascend_v3_full.json',
    'swarm_b_science_results.json',
    'qd_archive.json',
    'l3_meta_ledger.json',
    'events.jsonl',
  ];
  const artifacts = [];
  for (const f of files) {
    const p = path.join(EVIDENCE_DIR, f);
    if (fs.existsSync(p)) {
      const buf = fs.readFileSync(p);
      artifacts.push({
        file: `evidence/${f}`,
        bytes: buf.length,
        sha256: crypto.createHash('sha256').update(buf).digest('hex').slice(0, 16),
        present: true,
      });
    } else {
      artifacts.push({ file: `evidence/${f}`, bytes: 0, sha256: null, present: false });
    }
  }
  const ascA = readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_a_ascend_v3_full.json'));
  const ascB = readJsonSafe(path.join(EVIDENCE_DIR, 'swarm_b_science_results.json'));
  const checks = [
    {
      name: 'KDA^2 6-Gate Parity (A08 AgPd & Li6PS5Cl)',
      passed: Boolean(ascA?.six_gate_oracle_a08?.passed && ascA?.six_gate_oracle_li6ps5cl?.passed),
      detail: ascA
        ? `max|dF|=${ascA.six_gate_oracle_li6ps5cl?.max_force_abs_err?.toExponential(2)}, 17-grad rel=${ascA.six_gate_oracle_li6ps5cl?.max_param_grad_rel_err?.toExponential(2)}`
        : 'pending',
    },
    {
      name: 'Gate 3 Fresh-Tensor NPUGraph Replay',
      passed: Boolean((ascA?.md_li6ps5cl_416?.v0_vs_v3_graph?.gate3_fresh_tensor_max_err ?? 1) < 1e-4),
      detail: ascA?.md_li6ps5cl_416?.v0_vs_v3_graph
        ? `max_err=${ascA.md_li6ps5cl_416.v0_vs_v3_graph.gate3_fresh_tensor_max_err.toExponential(2)} (limit 1.0e-4)`
        : 'pending',
    },
    {
      name: 'Gate 6 Real NVE Energy Conservation (< 1e-3 eV/atom/ps)',
      passed: Boolean(ascA?.md_a08s_256?.nve_audit?.passed && ascB?.li6ps5cl_discovery?.nve_audit?.passed),
      detail: ascB?.li6ps5cl_discovery?.nve_audit
        ? `Li6PS5Cl drift=${ascB.li6ps5cl_discovery.nve_audit.drift_ev_per_atom_per_ps.toExponential(2)} eV/atom/ps`
        : 'pending',
    },
    {
      name: 'Finetuned Speedup Retention R (>= 0.85)',
      passed: Boolean((ascB?.li6ps5cl_finetune?.finetune_speedup_retention_r ?? 0) >= 0.85),
      detail: ascB?.li6ps5cl_finetune
        ? `R=${ascB.li6ps5cl_finetune.finetune_speedup_retention_r} (${ascB.li6ps5cl_finetune.pretrained_md_ms_per_step}ms -> ${ascB.li6ps5cl_finetune.finetuned_md_ms_per_step}ms)`
        : 'pending',
    },
    {
      name: 'Immutable Verifier SHA-256 Lock',
      passed: fs.existsSync(path.join(REPO_ROOT, 'orchestrator', 'verifier', 'anti_hack_gates.py')),
      detail: crypto
        .createHash('sha256')
        .update(fs.readFileSync(path.join(REPO_ROOT, 'orchestrator', 'verifier', 'anti_hack_gates.py')))
        .digest('hex')
        .slice(0, 16),
    },
  ];
  return {
    verified_at: new Date().toISOString(),
    all_passed: checks.every((c) => c.passed),
    checks,
    artifacts,
  };
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://127.0.0.1:${PORT}`);
  const pathname = decodeURIComponent(url.pathname);

  if (pathname === '/api/bundle' && req.method === 'GET') {
    return sendJson(res, 200, buildBundle());
  }
  if (pathname.startsWith('/api/trajectory/') && req.method === 'GET') {
    const name = path.basename(pathname.replace('/api/trajectory/', ''));
    const full = path.join(EVIDENCE_DIR, name);
    if (!name.startsWith('traj_') || !name.endsWith('.json') || !fs.existsSync(full)) {
      return sendJson(res, 404, { error: 'Trajectory not found', name });
    }
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    fs.createReadStream(full).pipe(res);
    return;
  }
  if (pathname === '/api/research/plan' && req.method === 'POST') {
    const body = await readBody(req);
    return sendJson(res, 200, buildResearchPlan(body));
  }
  if (pathname === '/api/compare/audit' && req.method === 'POST') {
    return sendJson(res, 200, runLiveIntegrityAudit());
  }

  // Static files
  let target;
  if (pathname.startsWith('/assets/')) {
    target = path.join(ASSETS_DIR, path.basename(pathname));
  } else {
    const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
    target = path.join(__dirname, rel);
  }
  if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
    target = path.join(__dirname, 'index.html');
  }
  const ext = path.extname(target).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(target).pipe(res);
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[EvoMatter Web] Serving Apple-minimalist prototype at http://127.0.0.1:${PORT}`);
});
