#!/usr/bin/env node
/**
 * Isolated Ephemeral Google Colab PRO 6000 / H100 / A100 Dual-Swarm Runner for EvoMatter.
 *
 * Packages the self-contained EvoMatter repo (`src/evomatter`, `launcher`, `workflows`, `tasks`,
 * `skills`, `knowledge`, `engines`, `science`, `scripts`) plus local DPA4C model/data files,
 * and runs BOTH Swarm A (KDA x RSIBench-Infra on Humanize2: CUDA Triton + Hermite Spline + 6-Gate)
 * and Swarm B (Decoupled Weight-Agnostic MD + Physics Rubric + Observation Graph) live on GPU.
 *
 * Safety Contract:
 *   - Uses ONLY session names `evomatter-*` (NEVER touches external sessions).
 *   - Always runs `colab stop -s <session>` in `finally` to guarantee zero idle CU burn.
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const COLAB = process.env.COLAB_BIN || path.join(process.env.USERPROFILE || process.env.HOME || '', '.local', 'bin', process.platform === 'win32' ? 'colab.exe' : 'colab');
const ALLOW_CONCURRENT = process.argv.includes('--allow-concurrent');
const POS_ARGS = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const REQUESTED_GPUS = POS_ARGS[0] ? [POS_ARGS[0]] : ['G4', 'A100', 'H100', 'L4'];
const DPA_DATA_DIR = process.env.EVOMATTER_DPA_DATA_DIR || path.resolve(ROOT, '..', '..', 'DPA', 'dpa-data');
const STAGE = path.join(ROOT, 'data', 'colab_stage');
const BUNDLE = path.join(ROOT, 'data', 'evomatter_colab_bundle.tar.gz');

function run(cmd, args, opts = {}) {
  console.log(`[run] ${cmd} ${args.join(' ')}`);
  const r = spawnSync(cmd, args, {
    stdio: opts.capture ? 'pipe' : 'inherit',
    encoding: 'utf8',
    timeout: opts.timeout || 1800_000,
    ...opts,
  });
  if (r.error) throw r.error;
  return r;
}

function copyTree(src, dst) {
  if (!fs.existsSync(src)) return;
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === '__pycache__' || entry.name === '.git' || entry.name === 'archive') continue;
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) copyTree(s, d);
    else fs.copyFileSync(s, d);
  }
}

function buildBundle() {
  fs.rmSync(STAGE, { recursive: true, force: true });
  fs.mkdirSync(path.join(STAGE, 'models'), { recursive: true });
  fs.mkdirSync(path.join(STAGE, 'data', 'li6ps5cl', 'deepmd_pbesol'), { recursive: true });

  // Copy real self-contained EvoMatter repo layers (ZERO flat-dir hack!)
  for (const rel of ['pyproject.toml', 'src', 'launcher', 'workflows', 'tasks', 'skills', 'knowledge', 'engines', 'science', 'scripts']) {
    const src = path.join(ROOT, rel);
    const dst = path.join(STAGE, rel);
    if (fs.existsSync(src)) {
      if (fs.statSync(src).isDirectory()) copyTree(src, dst);
      else fs.copyFileSync(src, dst);
    }
  }

  // Copy pretrained weights & evaluation geometries
  const modelFiles = [
    [path.join(DPA_DATA_DIR, 'models', 'pretrained-dev.pt'), path.join(STAGE, 'models', 'pretrained-dev.pt')],
    [path.join(DPA_DATA_DIR, 'training', 'dev', 'A08.tar.gz'), path.join(STAGE, 'models', 'A08.tar.gz')],
    [path.join(DPA_DATA_DIR, 'inference', 'dev', 'A08-S.extxyz'), path.join(STAGE, 'models', 'A08-S.extxyz')],
  ];
  for (const [s, d] of modelFiles) {
    if (!fs.existsSync(s)) throw new Error(`Missing model/data asset: ${s} (set EVOMATTER_DPA_DATA_DIR)`);
    fs.copyFileSync(s, d);
  }
  const liSeed = path.join(ROOT, 'data', 'h100_stage', 'li6ps5cl_sys00_n52_seed_2x2x2.npz');
  if (fs.existsSync(liSeed)) {
    fs.copyFileSync(liSeed, path.join(STAGE, 'data', 'li6ps5cl', 'deepmd_pbesol', 'li6ps5cl_sys00_n52_seed_2x2x2.npz'));
  }

  const tarRes = run('tar', ['-czf', BUNDLE, '-C', STAGE, '.']);
  if (tarRes.status !== 0) throw new Error('tar bundle failed');
  const szMb = (fs.statSync(BUNDLE).size / (1024 * 1024)).toFixed(2);
  console.log(`[bundle] Created ${BUNDLE} (${szMb} MB)`);
}

function main() {
  buildBundle();
  const sessCheck = run(COLAB, ['sessions'], { capture: true, timeout: 60_000 });
  const sessOut = (sessCheck.stdout || '') + (sessCheck.stderr || '');
  console.log(sessOut.trim());
  if (!ALLOW_CONCURRENT && sessOut.includes('Variant: GPU') && !sessOut.includes('evomatter-')) {
    console.log('[guard] External Colab GPU session is active. Pass --allow-concurrent to allocate a separate isolated evomatter-* session.');
    process.exit(2);
  }

  let session = null;
  let allocatedGpu = null;
  for (const gpu of REQUESTED_GPUS) {
    const candidateSession = `evomatter-${gpu.toLowerCase()}`;
    const cr = run(COLAB, ['new', '-s', candidateSession, '--gpu', gpu], { timeout: 240_000 });
    if (cr.status === 0) {
      session = candidateSession;
      allocatedGpu = gpu;
      break;
    }
    console.log(`[warn] GPU ${gpu} unavailable right now, trying next...`);
  }
  if (!session || !allocatedGpu) {
    throw new Error(`Could not allocate any Colab GPU from [${REQUESTED_GPUS.join(', ')}]`);
  }

  try {
    const up = run(COLAB, ['upload', '-s', session, BUNDLE, '/content/evomatter_bundle.tar.gz'], { timeout: 240_000 });
    if (up.status !== 0) throw new Error('colab upload failed');

    const remoteScript = `
import os, subprocess, sys
os.makedirs("/content/evomatter", exist_ok=True)
subprocess.check_call(["tar", "-xzf", "/content/evomatter_bundle.tar.gz", "-C", "/content/evomatter"])
subprocess.check_call(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
env = os.environ.copy()
env["EVOMATTER_ROOT"] = "/content/evomatter"
env["PYTHONPATH"] = "/content/evomatter/src:/content/evomatter"
# Run live Humanize2 Dual-Swarm (Swarm A + Swarm B) via unified evomatter CLI!
sa_cmd = f"{sys.executable} -u /content/evomatter/engines/nvidia_cuda/swarm_a_nvidia_triton_bench.py --root /content/evomatter --out /content/evomatter/runs/swarm_a_cuda_v3_full.json"
sb_cmd = f"{sys.executable} -u /content/evomatter/scripts/run_swarm_b_cuda_live.py --root /content/evomatter --out /content/evomatter/runs/swarm_b_nvidia_pro6000.json"
subprocess.check_call([
    sys.executable, "-m", "evomatter.cli", "run-swarms",
    "--repo", "/content/evomatter",
    "--data-root", "/content/evomatter",
    "--chip", "nvidia_cuda",
    "--device", "cuda:0",
    "--swarm-a-cmd", sa_cmd,
    "--swarm-a-out", "/content/evomatter/runs/swarm_a_cuda_v3_full.json",
    "--swarm-b-cmd", sb_cmd,
    "--swarm-b-out", "/content/evomatter/runs/swarm_b_nvidia_pro6000.json",
    "--out", "/content/evomatter/runs/hmz_live_dual_swarm_nvidia_pro6000.json",
], env=env)
print("COLAB_DUAL_SWARM_DONE")
`;
    const tmpPy = path.join(STAGE, '_colab_exec_driver.py');
    fs.writeFileSync(tmpPy, remoteScript, 'utf8');

    const ex = run(COLAB, ['exec', '-s', session, '-f', tmpPy, '--timeout', '900'], { timeout: 1200_000 });
    if (ex.status !== 0) throw new Error(`colab exec failed (exit ${ex.status})`);

    const downloads = [
      ['/content/evomatter/runs/swarm_a_cuda_v3_full.json', path.join(ROOT, 'evidence', 'swarm_a_nvidia_v3_full.json')],
      ['/content/evomatter/runs/swarm_b_nvidia_pro6000.json', path.join(ROOT, 'evidence', 'swarm_b_nvidia_pro6000.json')],
      ['/content/evomatter/runs/hmz_live_dual_swarm_nvidia_pro6000.json', path.join(ROOT, 'evidence', 'hmz_live_dual_swarm_nvidia_pro6000.json')],
    ];
    for (const [remoteP, localP] of downloads) {
      fs.mkdirSync(path.dirname(localP), { recursive: true });
      const dl = run(COLAB, ['download', '-s', session, remoteP, localP], { timeout: 120_000 });
      if (dl.status === 0) console.log(`[SUCCESS] Saved ${localP}`);
      else console.log(`[WARN] Optional artifact missing: ${remoteP}`);
    }
  } finally {
    console.log(`[cleanup] Stopping isolated session ${session}...`);
    run(COLAB, ['stop', '-s', session], { timeout: 90_000 });
  }
}

main();
