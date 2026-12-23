#!/usr/bin/env node
/**
 * Isolated Ephemeral Google Colab H100 Runner for EvoMatter Swarm A.
 *
 * Safety Contract:
 *   - Uses ONLY session name `evomatter-h100` (NEVER touches external sessions like `infini-g4`).
 *   - Always runs `colab stop -s evomatter-h100` in `finally` to guarantee zero idle CU burn.
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const COLAB = path.join(process.env.USERPROFILE || '', '.local', 'bin', 'colab.exe');
const REQUESTED_GPUS = (process.argv[2] ? [process.argv[2]] : ['A100', 'G4', 'H100', 'L4']);
const ROOT = path.resolve('C:/Users/dakara/Desktop/neXus-2027/evomatter');
const STAGE = path.join(ROOT, 'data', 'h100_stage');
const BUNDLE = path.join(ROOT, 'data', 'evomatter_h100_bundle.tar.gz');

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

function buildBundle() {
  fs.mkdirSync(path.join(STAGE, 'models'), { recursive: true });
  fs.mkdirSync(path.join(STAGE, 'src'), { recursive: true });
  fs.mkdirSync(path.join(STAGE, 'data', 'li6ps5cl', 'deepmd_pbesol'), { recursive: true });

  fs.copyFileSync('C:/Users/dakara/Desktop/DPA/dpa-data/models/pretrained-dev.pt', path.join(STAGE, 'models', 'pretrained-dev.pt'));
  fs.copyFileSync('C:/Users/dakara/Desktop/DPA/dpa-data/training/dev/A08.tar.gz', path.join(STAGE, 'models', 'A08.tar.gz'));
  fs.copyFileSync('C:/Users/dakara/Desktop/DPA/dpa-data/inference/dev/A08-S.extxyz', path.join(STAGE, 'models', 'A08-S.extxyz'));

  for (const f of ['model.py', 'dataset.py']) {
    fs.copyFileSync(path.join(STAGE, f), path.join(STAGE, 'src', f));
  }
  fs.copyFileSync(path.join(ROOT, 'engines', 'common', 'dpa4c_analytic_engine.py'), path.join(STAGE, 'src', 'dpa4c_analytic_engine.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'common', 'dpa4c_v6_half_edge.py'), path.join(STAGE, 'src', 'dpa4c_v6_half_edge.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'common', 'device_md.py'), path.join(STAGE, 'src', 'device_md.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'ascend_cann', 'swarm_a_bench.py'), path.join(STAGE, 'src', 'swarm_a_bench.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'ascend_cann', 'swarm_a_v5_fused_scatter.py'), path.join(STAGE, 'src', 'swarm_a_v5_fused_scatter.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'nvidia_cuda', 'triton_dpa4c_kernel.py'), path.join(STAGE, 'src', 'triton_dpa4c_kernel.py'));
  fs.copyFileSync(path.join(ROOT, 'engines', 'nvidia_cuda', 'swarm_a_nvidia_triton_bench.py'), path.join(STAGE, 'src', 'swarm_a_nvidia_triton_bench.py'));

  const liSeed = path.join(STAGE, 'li6ps5cl_sys00_n52_seed_2x2x2.npz');
  if (fs.existsSync(liSeed)) {
    fs.copyFileSync(liSeed, path.join(STAGE, 'data', 'li6ps5cl', 'deepmd_pbesol', 'li6ps5cl_sys00_n52_seed_2x2x2.npz'));
  }

  const tarRes = run('tar', ['-czf', BUNDLE, '-C', STAGE, 'models', 'src', 'data']);
  if (tarRes.status !== 0) throw new Error('tar bundle failed');
  const szKb = (fs.statSync(BUNDLE).size / 1024).toFixed(1);
  console.log(`[bundle] Created ${BUNDLE} (${szKb} KB)`);
}

function main() {
  buildBundle();
  const sessCheck = run(COLAB, ['sessions'], { capture: true, timeout: 60_000 });
  const sessOut = (sessCheck.stdout || '') + (sessCheck.stderr || '');
  console.log(sessOut.trim());
  if (sessOut.includes('Variant: GPU') && !sessOut.includes('evomatter-')) {
    console.log('[guard] External Colab GPU session is currently active (e.g. infini-g4). Deferring cleanly to avoid collision.');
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

  const outLocal = path.join(ROOT, 'evidence', `swarm_a_nvidia_${allocatedGpu.toLowerCase()}_v3_full.json`);
  try {
    const up = run(COLAB, ['upload', '-s', session, BUNDLE, '/content/evomatter_bundle.tar.gz'], { timeout: 180_000 });
    if (up.status !== 0) throw new Error('colab upload failed');

    const remoteScript = `
import subprocess, sys, os
os.makedirs("/content/evomatter", exist_ok=True)
subprocess.check_call(["tar", "-xzf", "/content/evomatter_bundle.tar.gz", "-C", "/content/evomatter"])
subprocess.check_call(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
env = os.environ.copy()
env["PYTHONPATH"] = "/content/evomatter/src"
subprocess.check_call([
    sys.executable, "-u", "/content/evomatter/src/swarm_a_nvidia_triton_bench.py",
    "--root", "/content/evomatter",
    "--out", "/content/evomatter/runs/swarm_a_cuda_v3_full.json",
], env=env)
subprocess.check_call([
    sys.executable, "-u", "/content/evomatter/src/swarm_a_bench.py",
    "--device", "cuda:0",
    "--root", "/content/evomatter",
    "--out", "/content/evomatter/runs/swarm_a_cuda_train_full.json",
], env=env)
print("COLAB_CUDA_DONE")
`;
    const tmpPy = path.join(STAGE, '_colab_exec_driver.py');
    fs.writeFileSync(tmpPy, remoteScript, 'utf8');

    const ex = run(COLAB, ['exec', '-s', session, '-f', tmpPy], { timeout: 900_000 });
    if (ex.status !== 0) throw new Error(`colab exec failed (exit ${ex.status})`);

    fs.mkdirSync(path.dirname(outLocal), { recursive: true });
    const dl = run(COLAB, ['download', '-s', session, '/content/evomatter/runs/swarm_a_cuda_v3_full.json', outLocal], { timeout: 120_000 });
    if (dl.status !== 0) throw new Error('colab download failed');
    // Also copy to canonical latest NVIDIA evidence file
    fs.copyFileSync(outLocal, path.join(ROOT, 'evidence', 'swarm_a_nvidia_v3_full.json'));
    console.log(`[SUCCESS] Saved ${outLocal}`);
  } finally {
    console.log(`[cleanup] Stopping isolated session ${session}...`);
    run(COLAB, ['stop', '-s', session], { timeout: 90_000 });
  }
}

main();
