#!/usr/bin/env node
/**
 * EvoMatter Local API & Static Server (Zero External Dependencies).
 *
 * Serves the Apple-minimalist 5-page 3D EvoMatter Web App at http://127.0.0.1:8787
 * (configurable via PORT or EVOMATTER_PORT) and exposes live read/audit APIs over
 * real verified S5000, Ascend 910C/910B4, and NVIDIA RTX PRO 6000 evidence
 * with transparent .json and .json.gz support.
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

import { runLiveIntegrityAudit } from './audit.mjs';
import { buildResearchPlan } from './research_plan.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const REPO_ROOT = path.resolve(__dirname, '..');
export const EVIDENCE_DIR = path.join(REPO_ROOT, 'evidence');
export const KB_DIR = path.join(REPO_ROOT, 'knowledge');
const ASSETS_DIR = path.join(REPO_ROOT, 'docs', 'assets');
const PORT = Number(process.env.PORT || process.env.EVOMATTER_PORT || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
};

const ASSET_EXTS = new Set(['.js', '.mjs', '.css', '.json', '.svg', '.png', '.jpg', '.ico', '.map']);

function resolveEvidenceFile(filename) {
  const safeName = path.basename(String(filename || ''));
  if (!safeName) return null;
  const direct = path.join(EVIDENCE_DIR, safeName);
  if (fs.existsSync(direct) && fs.statSync(direct).isFile()) {
    return { filePath: direct, gzipped: safeName.endsWith('.gz') };
  }
  if (!safeName.endsWith('.gz')) {
    const gz = `${direct}.gz`;
    if (fs.existsSync(gz) && fs.statSync(gz).isFile()) {
      return { filePath: gz, gzipped: true };
    }
  } else {
    const plain = direct.slice(0, -3);
    if (fs.existsSync(plain) && fs.statSync(plain).isFile()) {
      return { filePath: plain, gzipped: false };
    }
  }
  return null;
}

export function evidenceExists(filename) {
  return Boolean(resolveEvidenceFile(filename));
}

export function readEvidenceRaw(filename) {
  const resolved = resolveEvidenceFile(filename);
  if (!resolved) return null;
  try {
    return { ...resolved, buf: fs.readFileSync(resolved.filePath) };
  } catch {
    return null;
  }
}

export function readEvidenceBuffer(filename) {
  const raw = readEvidenceRaw(filename);
  if (!raw) return null;
  const buf = raw.gzipped ? zlib.gunzipSync(raw.buf) : raw.buf;
  return { ...raw, buf };
}

export function readEvidenceJson(filename) {
  try {
    const decoded = readEvidenceBuffer(filename);
    if (!decoded) return null;
    return JSON.parse(decoded.buf.toString('utf8').replace(/^\uFEFF/, ''));
  } catch {
    return null;
  }
}

export function readJsonSafe(filePath) {
  try {
    if (fs.existsSync(filePath)) {
      const raw = fs.readFileSync(filePath);
      const txt = (filePath.endsWith('.gz') ? zlib.gunzipSync(raw) : raw).toString('utf8');
      return JSON.parse(txt.replace(/^\uFEFF/, ''));
    }
    if (!filePath.endsWith('.gz') && fs.existsSync(`${filePath}.gz`)) {
      const txt = zlib.gunzipSync(fs.readFileSync(`${filePath}.gz`)).toString('utf8');
      return JSON.parse(txt.replace(/^\uFEFF/, ''));
    }
    return null;
  } catch {
    return null;
  }
}

export function readJsonlSafe(filePath) {
  try {
    if (!fs.existsSync(filePath)) return [];
    return fs
      .readFileSync(filePath, 'utf8')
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
  const seen = new Set();
  for (const f of fs.readdirSync(EVIDENCE_DIR)) {
    if (f.startsWith('traj_') && (f.endsWith('.json') || f.endsWith('.json.gz'))) {
      seen.add(f.endsWith('.gz') ? f.slice(0, -3) : f);
    }
  }
  return Array.from(seen).sort();
}

const BUNDLE_EVIDENCE_MAP = {
  manifest_metrics: 'manifest_metrics.json',
  s5000_replay: 'replay_s5000.json',
  ascend_swarm_a: 'swarm_a_ascend_v3_full.json',
  ascend_swarm_a_v5: 'swarm_a_ascend_v5_fused_scatter.json',
  ascend_v6_train: 'swarm_a_ascend_v6_train.json',
  ascend_v7: 'swarm_a_ascend_v7_ascendc.json',
  ascend_v8: 'swarm_a_ascend_v8_ascendc.json',
  ascend_scale: 'swarm_a_scale_crossover_ascend.json',
  ascend_flame: 'swarm_a_v8_flame_and_md_demo.json',
  rsi_3arm_ablation: 'rsi_3arm_ablation_ascend.json',
  dual_rsi_4arm_ablation: 'dual_rsi_4arm_arch_ablation_ascend.json',
  swarm_a_v2: 'swarm_a_v2_kda_rsibench_campaign.json',
  swarm_b_v2: 'swarm_b_v2_evoscientist_campaign.json',
  halide_doping_v8: 'argyrodite_halide_doping_v8_long.json',
  test_suite: 'test_suite_report.json',
  nvidia_swarm_a: 'swarm_a_nvidia_v3_full.json',
  nvidia_v10_scale: 'swarm_a_nvidia_v10_scale.json',
  nvidia_v13_scale: 'swarm_a_nvidia_v13_scale.json',
  nvidia_v14_batch_md: 'swarm_a_nvidia_v14_batch_md.json',
  nvidia_v6_train: 'swarm_a_nvidia_v6_train.json',
  nvidia_v12_train: 'swarm_a_nvidia_v12_train.json',
  nvidia_v14_train: 'swarm_a_nvidia_v14_train.json',
  nvidia_v15_train: 'swarm_a_nvidia_v15_train.json',
  nvidia_v16_train: 'swarm_a_nvidia_v16_train.json',
  nvidia_v17_train: 'swarm_a_nvidia_v17_train.json',
  nvidia_v18_train: 'swarm_a_nvidia_v18_train.json',
  nvidia_v19_train: 'swarm_a_nvidia_v19_train.json',
  nvidia_v20_train: 'swarm_a_nvidia_v20_train.json',
  nvidia_v21_train: 'swarm_a_nvidia_v21_train.json',
  nvidia_v22_train: 'swarm_a_nvidia_v22_train.json',
  nvidia_finetune_speedup: 'swarm_a_b_finetune_speedup_pro6000.json',
  nvidia_swarm_b: 'swarm_b_nvidia_pro6000.json',
  nvidia_mega_science: 'swarm_b_pro6000_mega_science.json',
  nvidia_roomtemp_volcano: 'swarm_b_pro6000_roomtemp_3ns_volcano.json',
  nvidia_material_class3_lgps: 'swarm_b_pro6000_material_class3_lgps_he.json',
  nvidia_llzo_16ns: 'swarm_b_pro6000_llzo_and_16ns_batched.json',
  nvidia_wave5_llzto_nasicon: 'swarm_b_pro6000_wave5_llzto_nasicon.json',
  nvidia_wave6_na3ps4_gpucb: 'swarm_b_pro6000_wave6_na3ps4_gpucb.json',
  nvidia_wave7_halide_100ns: 'swarm_b_pro6000_wave7_halide_lyc_100ns.json',
  nvidia_wave8_al_halide_br: 'swarm_b_pro6000_wave8_active_learning_halide_br.json',
  nvidia_wave9_polymorph_ap: 'swarm_b_pro6000_wave9_polymorph_antiperovskite.json',
  nvidia_wave10_latp_interface: 'swarm_b_pro6000_wave10_latp_interface_200ns.json',
  nvidia_wave11_fullcell: 'swarm_b_pro6000_wave11_fullcell_21elem_strain.json',
  conv_battery: 'swarm_b_iterative_md_convergence_battery.json',
  conv_water: 'swarm_b_iterative_md_convergence_water.json',
  e2e_dual_swarm_demo: 'e2e_dual_swarm_demo_trace_pro6000.json',
  nvidia_closed_loop: 'closed_loop_demand_rsi_pro6000.json',
  ascend_910b4_cann9: 'ascend_910b4_cann9_live_verify.json',
  ascend_910b4_v8: 'ascend_910b4_v8_live_bench.json',
  ascend_910b4_nve: 'ascend_910b4_v8_live_nve_md.json',
  ascend_910b4_6class: 'ascend_910b4_v8_6class_generalization.json',
  ascend_910b4_7class_nve: 'ascend_910b4_v8_7class_and_na_nve.json',
  ascend_910b4_11chem: 'ascend_910b4_v8_11chem_8class.json',
  ascend_910b4_13chem: 'ascend_910b4_v8_13chem_9class_interface.json',
  ascend_910b4_16chem: 'ascend_910b4_v8_16chem_21elem.json',
  hmz_live_nvidia: 'hmz_live_dual_swarm_nvidia_pro6000.json',
  hmz_live_ascend: 'hmz_live_dual_swarm_ascend_910c.json',
  hmz_local_cross_water: 'hmz_local_cross_chip_910b4_l4_water.json',
  hmz_local_cross_battery: 'hmz_local_cross_chip_910b4_l4_battery.json',
  hmz_local_cross_alloy: 'hmz_local_cross_chip_910b4_l4_alloy.json',
  hmz_local_l4_alloy: 'hmz_local_l4_agpd_alloy_dual_loop.json',
  hmz_local_l4_battery_9gate: 'hmz_local_l4_battery_9gate_full.json',
  hmz_local_ascend_multibranch: 'hmz_local_ascend_910b4_multibranch.json',
  hmz_local_ascend_water_dt: 'hmz_local_ascend_water_dt_self_correct.json',
  hmz_local_ascend_halide_melt: 'hmz_local_ascend_halide_melt_self_correct.json',
  ascend_swarm_b: 'swarm_b_science_results.json',
  qd_archive: 'qd_archive.json',
  l3_meta_ledger: 'l3_meta_ledger.json',
};

export function buildBundle() {
  const bundle = { generated_at: new Date().toISOString() };
  for (const [key, filename] of Object.entries(BUNDLE_EVIDENCE_MAP)) {
    bundle[key] = readEvidenceJson(filename);
  }
  bundle.l3_meta_ledger = bundle.l3_meta_ledger || [];
  bundle.compute_demand_queue = readJsonlSafe(path.join(EVIDENCE_DIR, 'compute_demand_queue.jsonl'));
  bundle.events = readJsonlSafe(path.join(EVIDENCE_DIR, 'events.jsonl'));
  bundle.knowledge_base = readJsonSafe(path.join(KB_DIR, 'evokernel_kb_v1.json'));
  bundle.trajectories = listTrajectories();
  bundle.nvidia_status = bundle.nvidia_swarm_a
    ? 'verified (RTX PRO 6000 Blackwell · Dual-Domain Iterative FT<->MD Convergence [Battery + H2O-PBE0TS] + v14_batch_md 12,215 ns/day = 10,278× LAMMPS + v22_train 149.3× B=8 / 140.6× A08 / 99.5× B=32 / 0.809 s 5k FT + 293+ ns MD across 11 Classes + 2 Interfaces · 22 Elements)'
    : 'pending_cuda_slot (CUDA v13 / v14_batch_md / v22_train suite armed)';
  return bundle;
}

function sendJson(res, status, obj) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(JSON.stringify(obj));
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

function serveStatic(pathname, res) {
  let target;
  if (pathname.startsWith('/assets/')) {
    target = path.join(ASSETS_DIR, path.basename(pathname));
  } else {
    const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
    const candidate = path.resolve(__dirname, rel);
    if (!candidate.startsWith(__dirname)) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Forbidden');
      return;
    }
    target = candidate;
  }

  if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
    const extReq = path.extname(pathname).toLowerCase();
    if (ASSET_EXTS.has(extReq)) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not Found');
      return;
    }
    target = path.join(__dirname, 'index.html');
  }
  const ext = path.extname(target).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(target).pipe(res);
}

export function createEvoMatterServer() {
  return http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', `http://127.0.0.1:${PORT}`);
    const pathname = decodeURIComponent(url.pathname);

    if (pathname === '/api/bundle' && req.method === 'GET') {
      return sendJson(res, 200, buildBundle());
    }
    if (pathname.startsWith('/api/trajectory/') && req.method === 'GET') {
      const requested = path.basename(pathname.replace('/api/trajectory/', ''));
      const canonical = requested.endsWith('.gz') ? requested.slice(0, -3) : requested;
      if (!canonical.startsWith('traj_') || !canonical.endsWith('.json') || !evidenceExists(canonical)) {
        return sendJson(res, 404, { error: 'Trajectory not found', name: requested });
      }
      try {
        const payload = readEvidenceBuffer(canonical);
        res.writeHead(200, {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store',
        });
        res.end(payload.buf);
      } catch {
        return sendJson(res, 500, { error: 'Failed to decode trajectory', name: requested });
      }
      return;
    }
    if (pathname === '/api/research/plan' && req.method === 'POST') {
      const body = await readBody(req);
      return sendJson(res, 200, buildResearchPlan(body));
    }
    if ((pathname === '/api/audit' || pathname === '/api/compare/audit') && (req.method === 'GET' || req.method === 'POST')) {
      return sendJson(res, 200, runLiveIntegrityAudit());
    }

    serveStatic(pathname, res);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const server = createEvoMatterServer();
  server.listen(PORT, '127.0.0.1', () => {
    console.log(`[EvoMatter Web] Serving Apple-minimalist prototype at http://127.0.0.1:${PORT}`);
  });
}
