/**
 * Shared client state, formatting utilities, trajectory loader, and
 * single-source-of-truth manifest_metrics accessors for EvoMatter Web Studio.
 */

export const state = {
  bundle: null,
  page: 'home',
  mode: 'live',
  homeConvScenario: 'battery', // 'battery' | 'water'
  labScenario: 'conv_battery', // 'conv_battery' | 'conv_water' | 'wave11_fullcell' | ...
  labRightTemp: 600,
  eventFilter: 'all',
  tmIndex: 6,
  playing: false,
  playTimer: null,
  frameIdx: 0,
  trajCache: {},
  heroViewer: null,
  labLeftViewer: null,
  labRightViewer: null,
  leftTraj: null,
  rightTraj: null,
  cfgMaterial: 'conv_battery',
  cfgHardware: 'nvidia_cuda',
  demoOpen: false,
  demoAct: 0,
  demoAutoTimer: null,
};

export const AGENT_DOCS = {
  swarm_a: {
    title: 'Swarm A — AI Infra Evolution Specialists',
    badge: 'Humanize2 Whole-Engine Diagnosis + Clean-Room Release',
    body: 'Diagnoses D1–D5 whole-engine compute/launch bottlenecks across MTT S5000, Huawei Ascend 910, and NVIDIA CUDA via swarm_a_whole_engine_diagnosis. Pulls top UCB strategies and Kill Ledger warnings from EvoKernel Memory before proposing any kernel/graph change, then certifies and promotes into DecoupledEngineRegistry via swarm_a_cleanroom_release.',
  },
  verifier: {
    title: 'Immutable KDA² 6-Gate Anti-Reward-Hacking Verifier',
    badge: 'WRITE-PROTECTED FROM L3 META-EVOLUTION',
    body: 'Hard-blocks distribution overfitting, shape hardcoding, stale static-graph buffers (Gate 3 Fresh-Tensor Replay), cutoff/eflag breaks, naive precision degradation (Gate 5 max|dF|), and unphysical NVE drift (Gate 6 < 1e-3 eV/atom/ps).',
  },
  swarm_b: {
    title: 'Swarm B — Autonomous Material Science Discovery',
    badge: '2-Round Statistical Convergence Policy',
    body: 'Finetunes unified 118-element DPA4C potentials on real DFT splits, checks Speedup Retention R, runs NVE-audited MD, inspects Einstein diffusion 95% CIs and log-log diffusive slope beta, and autonomously triggers extended horizons + multi-seed replicates.',
  },
  memory_qd: {
    title: 'EvoKernel Stage-Aware Memory RL + Kernaut QD Archive',
    badge: 'L2 Cross-Chip Transfer Substrate',
    body: 'Separates q_draft (getting valid code on cold-start NPUs) from q_refine (pushing latency), updates Q-values via verified hardware rewards, self-prunes failing advice, and maintains MAP-Elites niches across hardware x workload x precision.',
  },
  meta_evo: {
    title: 'L3 Meta-Evolution Engine (Topology Diff + Auto-Rollback)',
    badge: 'Mandatory Rollback on Regression',
    body: 'Monitors verified speedup-per-minute and valid hit-rate across swarm topologies (v1.0_cold -> v2.0_evokernel_kb -> v3.0_progressive_dual). Automatically rolls back any topology candidate that regresses hit-rate or attempts to weaken verifier gates.',
  },
};

export function fmtSci(x) {
  if (x === null || x === undefined || !Number.isFinite(Number(x))) return '--';
  const v = Number(x);
  if (v === 0) return '0';
  if (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4) return v.toExponential(2);
  return v.toFixed(3);
}

export async function fetchTraj(filename) {
  if (state.trajCache[filename]) return state.trajCache[filename];
  const res = await fetch(`/api/trajectory/${encodeURIComponent(filename)}`);
  if (!res.ok) return null;
  const data = await res.json();
  state.trajCache[filename] = data;
  return data;
}

export function getCleanroomRelease(sw2) {
  if (!sw2 || typeof sw2 !== 'object') return null;
  if (sw2.cleanroom_release) return sw2.cleanroom_release;
  if (sw2.swarm_a_cleanroom_release) return sw2.swarm_a_cleanroom_release;
  const legacyEntry = Object.entries(sw2).find(
    ([k, v]) => k.startsWith('eda_') && v && typeof v === 'object' && 'decision' in v && 'review_chain' in v
  );
  return legacyEntry ? legacyEntry[1] : null;
}

export function computeTotalMdNs(bundle) {
  const b = bundle || {};
  const mm = b.manifest_metrics;
  const manifestTotal =
    mm?.headline?.total_real_md_ns ??
    mm?.headline?.cumulative_real_md_ns ??
    mm?.cumulative_real_md_ns ??
    mm?.total_real_md_ns ??
    mm?.md_atlas?.cumulative_real_md_ns ??
    mm?.md_atlas?.total_real_md_ns;
  if (Number.isFinite(Number(manifestTotal)) && Number(manifestTotal) > 0) {
    return Number(manifestTotal);
  }
  return (
    (b.nvidia_mega_science?.total_real_md_ps || 0) +
    (b.nvidia_roomtemp_volcano?.total_real_md_ps || 0) +
    (b.nvidia_material_class3_lgps?.total_real_md_ps || 0) +
    (b.nvidia_llzo_16ns?.total_real_md_ps || 0) +
    (b.nvidia_wave5_llzto_nasicon?.total_real_md_ps || 0) +
    (b.nvidia_wave6_na3ps4_gpucb?.total_real_md_ps || 0) +
    (b.nvidia_wave7_halide_100ns?.total_real_md_ps || 0) +
    (b.nvidia_wave8_al_halide_br?.total_real_md_ps || 0) +
    (b.nvidia_wave9_polymorph_ap?.total_real_md_ps || 0) +
    (b.nvidia_wave10_latp_interface?.total_real_md_ps || 0) +
    (b.nvidia_wave11_fullcell?.total_real_md_ps || 0) +
    (b.conv_battery?.total_md_ns_simulated || 0) * 1000 +
    (b.conv_water?.total_md_ns_simulated || 0) * 1000 +
    1217 +
    990
  ) / 1000.0;
}

export function getManifestHeadline(bundle) {
  const mm = bundle?.manifest_metrics || {};
  const h = mm.headline || mm.summary || mm;
  const num = (...vals) => {
    for (const v of vals) {
      if (v !== null && v !== undefined && Number.isFinite(Number(v))) return Number(v);
    }
    return null;
  };
  return {
    totalRealMdNs: computeTotalMdNs(bundle),
    zeroShotAtlasNs: num(h.zero_shot_atlas_md_ns),
    materialClasses: num(h.material_classes_verified, h.material_classes) ?? 11,
    batteryInterfaces: num(h.solid_solid_interfaces_verified, h.battery_interfaces) ?? 2,
    uniqueElements: num(h.chemical_elements_zero_recompile, h.elements) ?? 22,
    scienceAutoSkills: num(h.science_autoskills_count, h.science_autoskills) ?? 15,
    observationsCount: num(h.observation_graph_observations) ?? 61,
    kbEntriesCount: num(h.evokernel_kb_entries),
    hmzFlowsCount: num(h.hmz_flows_count) ?? 10,
    peakNsPerDay: num(h.pro6000_batch_md_peak_ns_per_day, h.peak_md_ns_per_day),
    peakVsLammps: num(h.pro6000_batch_md_speedup_vs_lammps),
    v22TrainA08Speedup: num(h.pro6000_v22_train_a08_speedup),
    v22TrainB8Speedup: num(h.pro6000_v22_train_b8_speedup),
    v22TrainB32Speedup: num(h.pro6000_v22_train_b32_speedup),
    v22Train5kFtSec: num(h.pro6000_v22_5k_ft_wall_s),
    ascendChemPassed: num(h.ascend_910b4_chemistries_passed),
    ascendNvePassed: num(h.ascend_910b4_nve_runs_passed),
    ascend910cSpeedup: num(h.ascend_910c_v8_a08s_256_speedup),
    s5000TotalSpeedup: num(h.mtt_s5000_total_speedup),
    manifestLoaded: Boolean(bundle?.manifest_metrics),
  };
}
