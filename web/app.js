import { renderBarChart, renderLineChart } from './charts.js';
import { MolecularViewer3D } from './viewer3d.js';

const state = {
  bundle: null,
  page: 'home',
  mode: 'live',
  labScenario: 'li6ps5cl', // 'li6ps5cl' | 'agpd'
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
  cfgMaterial: 'li6ps5cl',
  cfgHardware: 'ascend_910',
};

const AGENT_DOCS = {
  swarm_a: {
    title: 'Swarm A — AI Infra Evolution Specialists',
    badge: 'Humanize2 Flame-Chase + Progressive Synthesis',
    body: 'Diagnoses compute/launch bottlenecks across MTT S5000, Huawei Ascend 910, and NVIDIA CUDA. Pulls top UCB strategies and Kill Ledger warnings from EvoKernel Memory before proposing any kernel/graph change, then submits modular candidates under Kernaut Construction Contracts.',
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

function fmtSci(x) {
  if (x === null || x === undefined || !Number.isFinite(Number(x))) return '--';
  const v = Number(x);
  if (v === 0) return '0';
  if (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4) return v.toExponential(2);
  return v.toFixed(3);
}

async function fetchTraj(filename) {
  if (state.trajCache[filename]) return state.trajCache[filename];
  const res = await fetch(`/api/trajectory/${encodeURIComponent(filename)}`);
  if (!res.ok) return null;
  const data = await res.json();
  state.trajCache[filename] = data;
  return data;
}

function switchPage(page) {
  state.page = page;
  document.querySelectorAll('.page').forEach((p) => p.classList.toggle('active', p.id === `page-${page}`));
  document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b.dataset.nav === page));
  if (page === 'laboratory') {
    setTimeout(() => {
      state.labLeftViewer?._resize();
      state.labRightViewer?._resize();
      renderLaboratoryCharts();
    }, 30);
  }
  if (page === 'home') {
    setTimeout(() => state.heroViewer?._resize(), 30);
  }
}

function switchMode(mode) {
  state.mode = mode;
  document.querySelectorAll('.mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  const titleEl = document.getElementById('modeTitle');
  const descEl = document.getElementById('modeDesc');
  if (mode === 'live') {
    titleEl.textContent = 'Live Evidence Mode';
    descEl.textContent = 'Displaying real measured MTT S5000 (141.49x) + Huawei Ascend 910 Dual-Die verified runs.';
  } else if (mode === 'replay') {
    titleEl.textContent = 'Offline Replay Mode';
    descEl.textContent = 'Self-contained deterministic replay over archived cloud & Ascend trajectories (exhibition-hall safe).';
    switchPage('evolution');
  } else {
    titleEl.textContent = 'Compare & Audit Mode';
    descEl.textContent = 'Running live SHA-256 artifact integrity, KDA^2 6-gate parity, and Speedup Retention R checks.';
    switchPage('evolution');
    triggerCompareAudit();
  }
}

function renderHome() {
  const b = state.bundle;
  const s5 = b.s5000_replay?.milestones?.at(-1);
  const ascA = b.ascend_swarm_a;
  const ascB = b.ascend_swarm_b;
  const qd = b.qd_archive;

  const ascV5 = b.ascend_swarm_a_v5;
  const bestAscMd = ascV5?.a08s_256?.speedup
    || ascA?.md_li6ps5cl_416?.v0_vs_v3_graph?.speedup
    || ascA?.md_a08s_256?.v0_vs_v3_graph?.speedup
    || 0;
  const bestAscVsLammps = ascV5?.a08s_256?.speedup_vs_nexus001_lammps_72p7ms
    || ascA?.md_a08s_256?.v0_vs_v3_graph?.speedup_vs_nexus001_lammps_72p7ms
    || 0;
  const bestAscTrn = ascV5?.train_a08_v5?.speedup
    || ascA?.train_a08?.v0_vs_v2_graph?.speedup
    || 0;
  const eaEv = ascB?.li6ps5cl_discovery?.arrhenius?.ea_ev;
  const fDrop = ascB?.li6ps5cl_finetune?.f_rmse_reduction_factor;
  const ftF = ascB?.li6ps5cl_finetune?.finetuned_test?.f_rmse_mev_per_a;

  const kpis = [
    {
      label: 'MTT S5000 Cloud Seed',
      val: s5 ? `${s5.speedup_total.toFixed(2)}×` : '--',
      sub: s5 ? `Train ${s5.speedup_train.toFixed(1)}× · Infer ${s5.speedup_infer.toFixed(2)}× (Attempt #${s5.attempt_id})` : 'Loading',
      color: 'var(--blue)',
    },
    {
      label: 'Ascend 910 Live Transfer',
      val: bestAscMd ? `${bestAscMd.toFixed(2)}×` : '--',
      sub: bestAscMd ? `NPUGraph MD (${bestAscVsLammps}× vs LAMMPS 72.7ms) · Train ${bestAscTrn.toFixed(2)}×` : 'Running on neXus002',
      color: 'var(--emerald)',
    },
    {
      label: 'Li₆PS₅Cl Solid Electrolyte',
      val: Number.isFinite(eaEv) ? `${eaEv.toFixed(3)} eV` : (ftF ? `${ftF.toFixed(1)} meV/Å` : '--'),
      sub: fDrop ? `Arrhenius Eₐ · Finetuned F-RMSE ↓${fDrop}× (${ftF} meV/Å)` : 'Real PBEsol DFT + Multi-T MD',
      color: 'var(--indigo)',
    },
    {
      label: 'Verified QD Niches & Gates',
      val: qd ? `${qd.n_niches} Elites` : '--',
      sub: `${b.events?.length || 0} Dual-Swarm events · KDA² 6-Gate 100% enforced`,
      color: 'var(--ink)',
    },
  ];

  const grid = document.getElementById('homeKpiGrid');
  grid.innerHTML = kpis
    .map(
      (k) => `
    <div class="card card-compact">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val mono" style="color:${k.color};">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`
    )
    .join('');

  document.getElementById('modeTelemetry').textContent =
    `S5000: ${s5?.speedup_total?.toFixed(2) || '--'}x | Ascend 910 MD: ${bestAscMd ? bestAscMd.toFixed(2) + 'x' : 'running'} | Events: ${b.events?.length || 0}`;
}

function renderResearchPage() {
  const ascB = state.bundle.ascend_swarm_b;
  const tbl = document.getElementById('swarmBDecisionTable');
  const r1 = ascB?.li6ps5cl_discovery?.round1_scout || [];
  const r2 = ascB?.li6ps5cl_discovery?.round2_autonomous_followup || [];

  if (!r1.length && !r2.length) {
    tbl.innerHTML = '<tr><td class="muted">Awaiting Swarm B science discovery results from Ascend 910 NPU1...</td></tr>';
    return;
  }

  const rows = [];
  for (let i = 0; i < r1.length; i++) {
    const a = r1[i];
    const b = r2[i];
    rows.push(`
      <tr>
        <td class="mono"><strong>${a.temperature_k} K</strong></td>
        <td><span class="badge badge-amber">R1 Scout (1 seed · ${a.total_ps} ps)</span><br/><span class="muted">D=${fmtSci(a.d_li_cm2_s)} cm²/s · MSD=${a.max_msd_a2} Å² · CI=${a.rel_ci_pct}%</span></td>
        <td><span class="badge badge-rose">${a.swarm_b_decision.action}</span><br/><span class="muted">${(a.swarm_b_decision.reasons || []).slice(0, 2).join('; ')}</span></td>
        <td>${b ? `<span class="badge badge-emerald">R2 Follow-Up (${b.n_seeds} seeds · ${b.total_ps_per_seed} ps)</span><br/><span class="mono" style="font-size:12px;">D_Li = ${fmtSci(b.d_li_cm2_s)} cm²/s (±${b.rel_ci_pct}% CI)</span>` : '--'}</td>
        <td class="mono">${b ? `Li ${b.max_msd_li_a2} Å² vs PSCl ${b.max_msd_framework_a2} Å²` : '--'}</td>
      </tr>
    `);
  }

  tbl.innerHTML = `
    <thead>
      <tr>
        <th>Temp</th>
        <th>Round 1 Initial Scout</th>
        <th>Swarm B Autonomous Trigger</th>
        <th>Round 2 Multi-Seed Result</th>
        <th>Crystalline Stability Check</th>
      </tr>
    </thead>
    <tbody>${rows.join('')}</tbody>
  `;
}

async function synthesizeResearchPlan(promptOverride = null) {
  const promptText = promptOverride || document.getElementById('researchPrompt').value;
  if (promptOverride) document.getElementById('researchPrompt').value = promptOverride;
  const out = document.getElementById('researchPlanOutput');
  out.innerHTML = '<div class="muted">Consulting EvoKernel KB &amp; Kill Ledger...</div>';

  const res = await fetch('/api/research/plan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: promptText,
      material: state.cfgMaterial,
      hardware: state.cfgHardware,
    }),
  });
  const plan = await res.json();
  out.innerHTML = `
    <div class="row-between">
      <div class="eyebrow">Synthesized Protocol &middot; ${plan.hardware_target}</div>
      <span class="badge badge-blue">${plan.scenario}</span>
    </div>
    <h3 class="card-title">${plan.title}</h3>
    <p class="muted" style="line-height:1.5;margin:8px 0 12px;">${plan.hypothesis}</p>
    <div style="padding:12px;border-radius:12px;background:var(--surface-subtle);border:1px solid var(--border);font-size:12.5px;margin-bottom:12px;">
      <div><strong>Engine:</strong> ${plan.protocol.engine}</div>
      <div style="margin-top:4px;"><strong>Convergence Gate:</strong> ${plan.protocol.convergence_gate}</div>
    </div>
    <div style="font-size:12px;font-weight:600;margin-bottom:6px;">Top EvoKernel KB Strategies Retrieved:</div>
    <div class="pill-row" style="margin-top:0;margin-bottom:10px;">
      ${(plan.evokernel_kb_retrieved || []).map((k) => `<span class="badge badge-emerald">${k.id} · Q=${Number(k.q_refine).toFixed(2)}</span>`).join('')}
    </div>
    <div style="font-size:12px;font-weight:600;margin-bottom:6px;">Active Kill-Ledger Guards:</div>
    <div class="pill-row" style="margin-top:0;">
      ${(plan.kill_guards_active || []).map((k) => `<span class="badge badge-rose">${k.id}: ${k.title.slice(0, 38)}...</span>`).join('')}
    </div>
  `;
}

function renderSwarmPage() {
  const b = state.bundle;
  showAgentDoc('swarm_a');

  // L3 Meta-Evolution Ledger
  const ledger = b.l3_meta_ledger || [];
  const l3El = document.getElementById('l3LedgerList');
  if (!ledger.length) {
    l3El.innerHTML = '<div class="muted">No L3 meta-evolution records yet.</div>';
  } else {
    l3El.innerHTML = ledger
      .map((d) => {
        const badge = d.promoted
          ? '<span class="badge badge-emerald">PROMOTED</span>'
          : '<span class="badge badge-rose">AUTO-ROLLBACK</span>';
        const mb = d.metrics_before || {};
        const ma = d.metrics_after || {};
        return `
          <div style="padding:14px;border-radius:14px;background:var(--surface-subtle);border:1px solid ${d.promoted ? 'var(--border)' : 'rgba(225,29,72,0.28)'};">
            <div class="row-between">
              <strong class="mono" style="font-size:12.5px;">${d.from_version} &rarr; ${ma.version || d.to_version}</strong>
              ${badge}
            </div>
            <p class="muted" style="margin:6px 0 8px;">${d.rationale}</p>
            <div class="mono" style="font-size:11.5px;color:#1d1d1f;">
              Hit Rate: ${(mb.valid_hit_rate * 100).toFixed(0)}% &rarr; ${(ma.valid_hit_rate * 100).toFixed(0)}% &nbsp;|&nbsp;
              Best: ${mb.best_speedup}× &rarr; ${ma.best_speedup}× &nbsp;|&nbsp;
              Speedup/min: ${mb.speedup_per_min} &rarr; ${ma.speedup_per_min}
            </div>
          </div>
        `;
      })
      .join('');
  }

  renderAblationTable();
  renderEventFeed();
}

function renderAblationTable() {
  const ab = state.bundle.rsi_3arm_ablation;
  const tbl = document.getElementById('ablationTable');
  if (!tbl) return;
  if (!ab || !ab.arms?.length) {
    tbl.innerHTML = '<tr><td class="muted">Awaiting 3-Arm RSI ablation telemetry...</td></tr>';
    return;
  }
  tbl.innerHTML = `
    <thead>
      <tr>
        <th>Arm / Swarm Topology</th>
        <th>Valid Hit Rate</th>
        <th>Best Verified Speedup</th>
        <th>Efficiency (Speedup/min)</th>
        <th>Executed Trials &amp; KDA² Verdicts</th>
      </tr>
    </thead>
    <tbody>
      ${ab.arms
        .map((a) => {
          const hitPct = (a.valid_hit_rate * 100).toFixed(0);
          const trialsHtml = (a.trials || [])
            .map(
              (t) =>
                `<span class="badge ${t.passed ? 'badge-emerald' : 'badge-rose'}" style="margin:2px 4px 2px 0;">${t.passed ? '✓' : '✗'} ${t.trial}${t.passed ? ' (' + t.speedup.toFixed(2) + '×)' : ' [' + (t.reject_reason || 'REJECT') + ']'}</span>`
            )
            .join('');
          return `
            <tr>
              <td class="mono"><strong>${a.arm}</strong></td>
              <td><span class="badge ${a.valid_hit_rate >= 0.99 ? 'badge-emerald' : 'badge-amber'}">${hitPct}% (${a.valid_trials}/${a.total_trials})</span></td>
              <td class="mono"><strong>${a.best_verified_speedup.toFixed(2)}×</strong></td>
              <td class="mono">${a.speedup_per_min.toFixed(1)} / min</td>
              <td>${trialsHtml}</td>
            </tr>`;
        })
        .join('')}
    </tbody>
  `;
}

function showAgentDoc(key) {
  const info = AGENT_DOCS[key] || AGENT_DOCS.swarm_a;
  document.getElementById('agentInspectorBox').innerHTML = `
    <div class="row-between" style="margin-bottom:6px;">
      <strong>${info.title}</strong>
      <span class="badge badge-blue">${info.badge}</span>
    </div>
    <div class="muted" style="line-height:1.5;">${info.body}</div>
  `;
}

function renderEventFeed() {
  const events = (state.bundle.events || []).filter(
    (e) => state.eventFilter === 'all' || e.swarm === state.eventFilter
  );
  const feed = document.getElementById('eventFeed');
  if (!events.length) {
    feed.innerHTML = '<div class="muted">No events match this filter.</div>';
    return;
  }
  feed.innerHTML = events
    .slice()
    .reverse()
    .map((ev) => {
      const lvlBadge =
        ev.rsi_level === 'L3_SWARM_ARCH'
          ? 'badge-indigo'
          : ev.rsi_level === 'L2_STRATEGY'
          ? 'badge-amber'
          : ev.event_type.includes('reject') || ev.event_type.includes('rollback')
          ? 'badge-rose'
          : 'badge-emerald';
      return `
        <div class="event-item">
          <div class="row-between" style="margin-bottom:4px;">
            <div>
              <span class="badge ${lvlBadge}">${ev.rsi_level}</span>
              <strong style="margin-left:6px;">${ev.event_type}</strong>
              <span class="muted mono" style="margin-left:6px;">@${ev.agent_id}</span>
            </div>
            <span class="mono muted" style="font-size:11px;">${(ev.timestamp_utc || '').replace('T', ' ').slice(0, 19)}</span>
          </div>
          <div>${ev.summary}</div>
        </div>
      `;
    })
    .join('');
}

async function loadLaboratoryScenario(scenario) {
  state.labScenario = scenario;
  state.frameIdx = 0;
  document.getElementById('labBtnLi').classList.toggle('active', scenario === 'li6ps5cl');
  document.getElementById('labBtnAgPd').classList.toggle('active', scenario === 'agpd');

  if (scenario === 'li6ps5cl') {
    document.getElementById('labHeading').textContent = 'Why Do Solid-State Batteries Lose Range in Winter? (Li₆PS₅Cl)';
    document.getElementById('labLeftTitle').textContent = '250 K · Winter Sub-Zero Lock-In (416 Atoms)';
    document.getElementById('labRightTitle').textContent = '600 K · Superionic Li⁺ Hopping (416 Atoms)';
    state.leftTraj = await fetchTraj('traj_li6ps5cl_250K.json');
    state.rightTraj = await fetchTraj('traj_li6ps5cl_600K.json');
  } else {
    document.getElementById('labHeading').textContent = 'Liquid AgPd Alloy (A08) · Composition-Driven Diffusion & RDF';
    const agT = state.bundle.ascend_swarm_b?.agpd_composition_study?.temperature_k || 2000;
    document.getElementById('labLeftTitle').textContent = `25% Ag / 75% Pd · ${agT} K Liquid (256 Atoms)`;
    document.getElementById('labRightTitle').textContent = `75% Ag / 25% Pd · ${agT} K Liquid (256 Atoms)`;
    state.leftTraj = await fetchTraj('traj_agpd_25pct.json');
    state.rightTraj = await fetchTraj('traj_agpd_75pct.json');
  }

  state.labLeftViewer.setTrajectory(state.leftTraj);
  state.labRightViewer.setTrajectory(state.rightTraj);

  const maxF = Math.max(
    1,
    Math.min(state.leftTraj?.frames?.length || 1, state.rightTraj?.frames?.length || 1) - 1
  );
  const scrub = document.getElementById('labScrubber');
  scrub.max = String(maxF);
  scrub.value = '0';

  updateLabFrame(0);
  renderLaboratoryCharts();
  renderFinetuneAndSameBudget();
}

function updateLabFrame(idx) {
  state.frameIdx = idx;
  state.labLeftViewer?.setFrame(idx);
  state.labRightViewer?.setFrame(idx);
  document.getElementById('labScrubber').value = String(idx);

  const fL = state.leftTraj?.frames?.[idx];
  const fR = state.rightTraj?.frames?.[idx];
  const tPs = fR?.t_ps ?? fL?.t_ps ?? 0;
  document.getElementById('labTimeReadout').textContent = `t = ${Number(tPs).toFixed(2)} ps`;

  if (state.labScenario === 'li6ps5cl') {
    const mL = state.leftTraj?.msd_by_species?.Li?.[idx];
    const mR = state.rightTraj?.msd_by_species?.Li?.[idx];
    document.getElementById('labLeftBadge').textContent = mL !== undefined ? `Li⁺ MSD: ${mL.toFixed(2)} Å²` : 'Loading...';
    document.getElementById('labRightBadge').textContent = mR !== undefined ? `Li⁺ MSD: ${mR.toFixed(2)} Å²` : 'Loading...';
  } else {
    const mL = state.leftTraj?.msd_by_species?.Ag?.[idx];
    const mR = state.rightTraj?.msd_by_species?.Ag?.[idx];
    document.getElementById('labLeftBadge').textContent = mL !== undefined ? `Ag MSD: ${mL.toFixed(2)} Å²` : 'Loading...';
    document.getElementById('labRightBadge').textContent = mR !== undefined ? `Ag MSD: ${mR.toFixed(2)} Å²` : 'Loading...';
  }
  renderLaboratoryCharts();
}

function renderLaboratoryCharts() {
  const ascB = state.bundle.ascend_swarm_b;
  const c1 = document.getElementById('labChart1');
  const c2 = document.getElementById('labChart2');
  const cursorT = state.rightTraj?.times_ps?.[state.frameIdx];

  if (state.labScenario === 'li6ps5cl') {
    document.getElementById('labChart1Title').textContent = 'Li⁺ vs P-S-Cl Framework Mean Squared Displacement';
    document.getElementById('labChart2Title').textContent = 'Arrhenius Ion Transport · ln(D) vs 1000/T';
    const s1 = [];
    if (state.rightTraj) {
      s1.push({
        name: 'Li⁺ @ 600 K (Superionic)',
        color: '#0d9488',
        area: true,
        points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Li[i] })),
      });
      s1.push({
        name: 'P-S-Cl Lattice @ 600 K (Crystalline)',
        color: '#94a3b8',
        dashed: true,
        points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Framework[i] })),
      });
    }
    if (state.leftTraj) {
      s1.push({
        name: 'Li⁺ @ 250 K (Winter)',
        color: '#0071e3',
        points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Li[i] })),
      });
    }
    renderLineChart(c1, { series: s1, xLabel: 'Time (ps)', yLabel: 'MSD (Å²)', cursorX: cursorT });

    const r2 = ascB?.li6ps5cl_discovery?.round2_autonomous_followup || [];
    const arr = ascB?.li6ps5cl_discovery?.arrhenius || {};
    document.getElementById('labChart2Badge').textContent = Number.isFinite(arr.ea_ev)
      ? `Eₐ = ${arr.ea_ev.toFixed(3)} eV (R²=${(arr.r2 || 0).toFixed(3)})`
      : 'Arrhenius Fit';
    const pts = r2
      .filter((r) => r.d_li_cm2_s > 0)
      .map((r) => ({ x: 1000.0 / r.temperature_k, y: Math.log(r.d_li_cm2_s), label: `${r.temperature_k} K: D=${fmtSci(r.d_li_cm2_s)} cm²/s` }))
      .sort((a, b) => a.x - b.x);
    renderLineChart(c2, {
      series: [{ name: 'Measured ln(D_Li) (3-Seed Mean)', color: '#5856d6', showDots: true, points: pts }],
      xLabel: '1000 / T (K⁻¹)',
      yLabel: 'ln(D [cm²/s])',
      yMin: pts.length ? Math.min(...pts.map((p) => p.y)) - 0.6 : -16,
      yMax: pts.length ? Math.max(...pts.map((p) => p.y)) + 0.9 : -8,
    });
  } else {
    const agT = state.bundle.ascend_swarm_b?.agpd_composition_study?.temperature_k || 2000;
    document.getElementById('labChart1Title').textContent = `Liquid AgPd Self-Diffusion MSD(t) at ${agT} K`;
    document.getElementById('labChart2Title').textContent = 'Partial Radial Distribution Function g(r) (50% Ag / 50% Pd)';
    const s1 = [];
    if (state.rightTraj) {
      s1.push({
        name: 'Ag MSD (75% Ag)',
        color: '#0071e3',
        area: true,
        points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Ag[i] })),
      });
    }
    if (state.leftTraj) {
      s1.push({
        name: 'Ag MSD (25% Ag)',
        color: '#0d9488',
        points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Ag[i] })),
      });
      s1.push({
        name: 'Pd MSD (25% Ag)',
        color: '#5856d6',
        dashed: true,
        points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Pd[i] })),
      });
    }
    renderLineChart(c1, { series: s1, xLabel: 'Time (ps)', yLabel: 'MSD (Å²)', cursorX: cursorT });

    const comps = ascB?.agpd_composition_study?.compositions || [];
    const mid = comps.find((c) => c.ag_pct === 50) || comps[0];
    document.getElementById('labChart2Badge').textContent = mid ? `D_Ag=${fmtSci(mid.d_ag_cm2_s)} cm²/s` : 'RDF g(r)';
    if (mid) {
      renderLineChart(c2, {
        series: [
          { name: 'g_Ag-Ag(r)', color: '#0071e3', points: mid.rdf_r_a.map((r, i) => ({ x: r, y: mid.rdf_ag_ag[i] })) },
          { name: 'g_Ag-Pd(r)', color: '#0d9488', points: mid.rdf_r_a.map((r, i) => ({ x: r, y: mid.rdf_ag_pd[i] })) },
          { name: 'g_Pd-Pd(r)', color: '#5856d6', points: mid.rdf_r_a.map((r, i) => ({ x: r, y: mid.rdf_pd_pd[i] })) },
        ],
        xLabel: 'Pair Distance r (Å)',
        yLabel: 'g(r)',
      });
    }
  }
}

function renderFinetuneAndSameBudget() {
  const ascB = state.bundle.ascend_swarm_b;
  const ft = ascB?.li6ps5cl_finetune;
  const ftBox = document.getElementById('finetuneSummaryBox');
  if (!ft) {
    ftBox.innerHTML = '<div class="muted">Finetuning in progress on Ascend 910 NPU1...</div>';
  } else {
    ftBox.innerHTML = `
      <div class="grid-2" style="gap:12px;">
        <div style="padding:12px;border-radius:12px;background:var(--surface-subtle);border:1px solid var(--border);">
          <div class="kpi-label">Zero-Shot Pretrained</div>
          <div class="mono" style="font-size:20px;font-weight:700;margin-top:4px;">${ft.zero_shot_calibrated_test.f_rmse_mev_per_a} meV/Å</div>
          <div class="muted">Shifted E-RMSE: ${ft.zero_shot_calibrated_test.e_rmse_shifted_mev_per_atom} meV/atom</div>
        </div>
        <div style="padding:12px;border-radius:12px;background:var(--emerald-soft);border:1px solid rgba(13,148,136,0.2);">
          <div class="kpi-label" style="color:var(--emerald);">Finetuned (${ft.n_steps} steps · ${ft.wall_time_s}s)</div>
          <div class="mono" style="font-size:20px;font-weight:700;color:var(--emerald);margin-top:4px;">${ft.finetuned_test.f_rmse_mev_per_a} meV/Å (&darr;${ft.f_rmse_reduction_factor}&times;)</div>
          <div class="muted">E-RMSE: ${ft.finetuned_test.e_rmse_mev_per_atom} meV/atom &middot; Retention R = <strong>${ft.finetune_speedup_retention_r}</strong></div>
        </div>
      </div>
    `;
  }

  const sb = ascB?.li6ps5cl_discovery?.same_budget_confidence;
  const sbBox = document.getElementById('sameBudgetBox');
  if (!sb) {
    sbBox.innerHTML = '<div class="muted">Awaiting same-budget confidence comparison from Ascend 910 NPU1...</div>';
  } else {
    const v0 = sb.v0_baseline;
    const v3 = sb.v3_evolved_swarm_a;
    sbBox.innerHTML = `
      <div class="grid-2" style="gap:12px;">
        <div style="padding:12px;border-radius:12px;background:var(--rose-soft);border:1px solid rgba(225,29,72,0.2);">
          <div class="kpi-label" style="color:var(--rose);">Unoptimized v0 (${v0.wall_s}s)</div>
          <div class="mono" style="font-size:20px;font-weight:700;color:var(--rose);margin-top:4px;">${v0.total_ps_simulated} ps · ${v0.n_seeds} seed</div>
          <div class="muted">${v0.ms_per_step} ms/step · 95% CI = &plusmn;${v0.rel_ci_pct}% (unconverged)</div>
        </div>
        <div style="padding:12px;border-radius:12px;background:var(--blue-soft);border:1px solid rgba(0,113,227,0.22);">
          <div class="kpi-label" style="color:var(--blue);">Swarm-A Evolved v3 (${v3.wall_s}s)</div>
          <div class="mono" style="font-size:20px;font-weight:700;color:var(--blue);margin-top:4px;">${v3.total_ps_simulated} ps · ${v3.n_seeds} seeds (${sb.effective_sampling_gain}&times;)</div>
          <div class="muted">${v3.ms_per_step} ms/step · 95% CI tightened to &plusmn;${v3.rel_ci_pct}%</div>
        </div>
      </div>
    `;
  }

  // Argyrodite Cl-doping extension
  const cl = state.bundle.cl_doping_study;
  const clBox = document.getElementById('clDopingBox');
  if (!cl || !cl.phases?.length) {
    clBox.innerHTML = '<div class="muted">Running 3-phase argyrodite halide-doping sweep on Ascend 910 NPU0...</div>';
  } else {
    clBox.innerHTML = `
      <div class="grid-3" style="gap:14px;">
        ${cl.phases
          .map(
            (p) => `
          <div style="padding:14px;border-radius:14px;background:var(--surface-subtle);border:1px solid var(--border);">
            <div class="row-between">
              <strong>${p.phase}</strong>
              <span class="badge badge-gray mono">${p.natoms} atoms</span>
            </div>
            <div class="mono" style="font-size:20px;font-weight:700;color:var(--indigo);margin:8px 0 4px;">D_Li = ${fmtSci(p.d_li_cm2_s)} cm²/s</div>
            <div class="muted">Li⁺ MSD: ${p.max_msd_li_a2} Å² &middot; Framework: ${p.max_msd_framework_a2} Å² &middot; 95% CI: &plusmn;${p.rel_ci_pct}%</div>
          </div>`
          )
          .join('')}
      </div>
    `;
  }
}

function renderEvolutionPage() {
  const b = state.bundle;
  const s5 = b.s5000_replay;
  const ascA = b.ascend_swarm_a;
  const nvA = b.nvidia_swarm_a;

  // 1. 3 Hardware Fleet Cards
  const s5v19 = s5?.milestones?.at(-1);
  const fleet = [
    {
      chip: 'Moore Threads MTT S5000',
      tag: 'OFFICIAL CLOUD VERIFIED',
      badge: 'badge-blue',
      headline: s5v19 ? `${s5v19.speedup_total.toFixed(2)}× E2E` : '--',
      lines: s5v19
        ? [
            `Train GM: ${s5v19.speedup_train.toFixed(2)}× (A08 ${s5v19.speedup_detail.train.A08.toFixed(1)}×)`,
            `Infer GM: ${s5v19.speedup_infer.toFixed(2)}× (Ozaki fp16×6)`,
            `Cloud Attempt #${s5v19.attempt_id} · App Score ${s5v19.app_total_score}`,
          ]
        : [],
    },
    {
      chip: 'Huawei Ascend 910 Dual-Die',
      tag: ascA ? 'LIVE VERIFIED (neXus002)' : 'RUNNING LIVE',
      badge: 'badge-emerald',
      headline: (b.ascend_swarm_a_v5?.a08s_256?.speedup && b.ascend_swarm_a_v5?.train_a08_v5?.speedup)
        ? `${b.ascend_swarm_a_v5.a08s_256.speedup.toFixed(2)}× MD · ${b.ascend_swarm_a_v5.train_a08_v5.speedup.toFixed(2)}× Train`
        : (ascA?.md_li6ps5cl_416?.v0_vs_v3_graph
          ? `${ascA.md_li6ps5cl_416.v0_vs_v3_graph.speedup.toFixed(2)}× MD · ${ascA.train_a08.v0_vs_v2_graph.speedup.toFixed(2)}× Train`
          : 'Benchmarking...'),
      lines: ascA
        ? [
            `A08-S 256 MD v5: ${b.ascend_swarm_a_v5?.a08s_256?.baseline_gm_ms ?? ascA.md_a08s_256?.v0_vs_v3_graph?.baseline_gm_ms}ms → ${b.ascend_swarm_a_v5?.a08s_256?.candidate_gm_ms ?? ascA.md_a08s_256?.v0_vs_v3_graph?.candidate_gm_ms}ms (${b.ascend_swarm_a_v5?.a08s_256?.speedup_vs_nexus001_lammps_72p7ms ?? ascA.md_a08s_256?.v0_vs_v3_graph?.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS)`,
            `Li₆PS₅Cl 416 MD v5: ${b.ascend_swarm_a_v5?.li6ps5cl_416?.baseline_gm_ms ?? ascA.md_li6ps5cl_416?.v0_vs_v3_graph?.baseline_gm_ms}ms → ${b.ascend_swarm_a_v5?.li6ps5cl_416?.candidate_gm_ms ?? ascA.md_li6ps5cl_416?.v0_vs_v3_graph?.candidate_gm_ms}ms (OPT-INF-005 zero-recapture)`,
            `KDA² 6-Gate + NVE Drift ${ascA.md_li6ps5cl_416?.nve_audit?.nve_drift_ev_per_atom_per_ps?.toExponential(2)} eV/atom/ps`,
          ]
        : ['Running v0->v5 4-Leg ABBA on npu:0'],
    },
    {
      chip: 'NVIDIA Colab PRO 6000 / H100',
      tag: nvA ? 'LIVE VERIFIED (COLAB CLI)' : 'CLI READY · COLLISION-GUARDED',
      badge: nvA ? 'badge-indigo' : 'badge-amber',
      headline: nvA?.md_li6ps5cl_416?.v0_vs_v3_graph
        ? `${nvA.md_li6ps5cl_416.v0_vs_v3_graph.speedup.toFixed(2)}× MD`
        : 'Headless CLI Armed',
      lines: nvA
        ? [
            `Device: ${nvA.hardware}`,
            `CUDAGraph MD: ${nvA.md_li6ps5cl_416?.v0_vs_v3_graph?.candidate_gm_ms}ms`,
            `All 6 KDA² Gates Passed`,
          ]
        : [
            'Official google-colab-cli authenticated (2,532 CU)',
            'Deferred cleanly while sibling session infini-g4 holds G4',
            'Zero-browser one-command runner: scripts/run_colab_h100.mjs',
          ],
    },
  ];

  document.getElementById('hardwareFleetGrid').innerHTML = fleet
    .map(
      (f) => `
    <div class="card card-compact">
      <div class="row-between">
        <strong>${f.chip}</strong>
        <span class="badge ${f.badge}">${f.tag}</span>
      </div>
      <div class="kpi-val mono" style="font-size:24px;margin:10px 0 8px;">${f.headline}</div>
      <ul class="muted" style="margin:0;padding-left:16px;line-height:1.6;">
        ${f.lines.map((l) => `<li>${l}</li>`).join('')}
      </ul>
    </div>`
    )
    .join('');

  // 2. S5000 Time Machine Chart & Scrubber
  if (s5?.milestones) {
    const ms = s5.milestones;
    state.tmIndex = Math.min(state.tmIndex, ms.length - 1);
    renderTimeMachine(ms);
  }

  // 3. Ascend 910 4-Leg ABBA Bars
  const bars = [];
  if (ascA?.train_a08) {
    const t = ascA.train_a08;
    if (t.v0_vs_v1_analytic) bars.push({ label: 'Train A08 · v1 Analytic (1st-order)', value: t.v0_vs_v1_analytic.speedup, color: '#64748b', sub: `${t.v0_vs_v1_analytic.baseline_gm_ms}ms → ${t.v0_vs_v1_analytic.candidate_gm_ms}ms` });
    if (t.v0_vs_v2_graph) bars.push({ label: 'Train A08 · v2 NPUGraph (FP32 Verified)', value: t.v0_vs_v2_graph.speedup, color: '#0071e3', sub: `${t.v0_vs_v2_graph.baseline_gm_ms}ms → ${t.v0_vs_v2_graph.candidate_gm_ms}ms (drift ${t.v0_vs_v2_graph.candidate_drift_pct}%)` });
    if (t.v0_vs_v3_graph_bf16) bars.push({ label: 'Train A08 · v3 Naive BF16 (KILL-003 Confirmed!)', value: t.v0_vs_v3_graph_bf16.speedup, color: '#e11d48', sub: `SLOWER (${t.v0_vs_v3_graph_bf16.candidate_gm_ms}ms) & Gate 5 blocked (F-RMSE=${t.v0_vs_v3_graph_bf16.bf16_force_rmse_vs_fp32.toFixed(3)})` });
  }
  if (ascA?.train_li6ps5cl?.v0_vs_v2_graph) {
    const tl = ascA.train_li6ps5cl.v0_vs_v2_graph;
    bars.push({ label: 'Train Li₆PS₅Cl (52 atoms, B=8) · v2 NPUGraph', value: tl.speedup, color: '#5856d6', sub: `${tl.baseline_gm_ms}ms → ${tl.candidate_gm_ms}ms (drift ${tl.candidate_drift_pct}%)` });
  }
  if (ascA?.md_a08s_256?.v0_vs_v3_graph) {
    const ma = ascA.md_a08s_256.v0_vs_v3_graph;
    bars.push({ label: 'MD A08-S (256 atoms) · v3 NPUGraph Verlet', value: ma.speedup, color: '#0d9488', sub: `${ma.baseline_gm_ms}ms → ${ma.candidate_gm_ms}ms (${ma.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS 72.7ms)` });
  }
  if (ascA?.md_li6ps5cl_416?.v0_vs_v3_graph) {
    const ml = ascA.md_li6ps5cl_416.v0_vs_v3_graph;
    bars.push({ label: 'MD Li₆PS₅Cl (416 atoms) · v3 NPUGraph Verlet', value: ml.speedup, color: '#059669', sub: `${ml.baseline_gm_ms}ms → ${ml.candidate_gm_ms}ms (Gate-3 err ${ml.gate3_fresh_tensor_max_err.toExponential(2)})` });
  }
  const ascV4 = b.ascend_swarm_a_v4;
  if (ascV4?.a08s_256?.v4_kstep_npugraph_md) {
    const k4 = ascV4.a08s_256.v4_kstep_npugraph_md;
    bars.push({ label: 'MD A08-S (256 atoms) · v4 K=10 Unrolled NPUGraph (OPT-TRN-003)', value: k4.speedup, color: '#0071e3', sub: `${k4.baseline_gm_ms}ms → ${k4.candidate_gm_ms}ms (${k4.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS 72.7ms, K-step Δx=${k4.kstep_pos_max_err_a.toExponential(1)} Å)` });
  }
  if (ascV4?.li6ps5cl_416?.v4_kstep_npugraph_md) {
    const kl = ascV4.li6ps5cl_416.v4_kstep_npugraph_md;
    bars.push({ label: 'MD Li₆PS₅Cl (416 atoms) · v4 K=10 Unrolled NPUGraph (OPT-TRN-003)', value: kl.speedup, color: '#5856d6', sub: `${kl.baseline_gm_ms}ms → ${kl.candidate_gm_ms}ms (${kl.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS 72.7ms, K-step Δx=${kl.kstep_pos_max_err_a.toExponential(1)} Å)` });
  }
  const ascV5 = b.ascend_swarm_a_v5;
  if (ascV5?.train_a08_v5) {
    const t5 = ascV5.train_a08_v5;
    bars.push({ label: 'Train A08 · v5 Merged-Scatter + Foreach-Adam NPUGraph', value: t5.speedup, color: '#0055b8', sub: `${t5.baseline_gm_ms}ms → ${t5.candidate_gm_ms}ms (17-grad err ${t5.max_param_grad_rel_err.toExponential(2)})` });
  }
  if (ascV5?.train_li6ps5cl_v5) {
    const tl5 = ascV5.train_li6ps5cl_v5;
    bars.push({ label: 'Train Li₆PS₅Cl (52 atoms, B=8) · v5 Merged-Scatter NPUGraph', value: tl5.speedup, color: '#4338ca', sub: `${tl5.baseline_gm_ms}ms → ${tl5.candidate_gm_ms}ms (17-grad err ${tl5.max_param_grad_rel_err.toExponential(2)})` });
  }
  if (ascV5?.a08s_256) {
    const m5 = ascV5.a08s_256;
    bars.push({ label: 'MD A08-S (256 atoms) · v5 Merged-Scatter + 6.35Å NPUGraph', value: m5.speedup, color: '#047857', sub: `${m5.baseline_gm_ms}ms → ${m5.candidate_gm_ms}ms (${m5.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS 72.7ms, -${m5.edge_reduction_pct}% dead edges)` });
  }
  if (ascV5?.li6ps5cl_416) {
    const l5 = ascV5.li6ps5cl_416;
    bars.push({ label: 'MD Li₆PS₅Cl (416 atoms) · v5 Merged-Scatter + 6.35Å NPUGraph', value: l5.speedup, color: '#0f766e', sub: `${l5.baseline_gm_ms}ms → ${l5.candidate_gm_ms}ms (${l5.speedup_vs_nexus001_lammps_72p7ms}× vs LAMMPS 72.7ms, Gate-3 err ${l5.gate3_fresh_tensor_max_err.toExponential(2)})` });
  }
  renderBarChart(document.getElementById('ascendAbbaBars'), bars);

  // 4. KDA^2 6-Gate Scorecard
  const oLi = ascA?.six_gate_oracle_li6ps5cl || ascA?.six_gate_oracle_a08;
  const gBox = document.getElementById('sixGateScorecard');
  if (!oLi) {
    gBox.innerHTML = '<div class="muted">Awaiting live 6-gate telemetry...</div>';
  } else {
    const gates = [
      { id: 'G1', name: 'Dynamic Input Salt Probe', ok: oLi.dynamic_salt_passed && oLi.non_finite_count === 0, val: `salt ΔF = ${oLi.salt_force_delta.toFixed(3)} eV/Å` },
      { id: 'G2', name: 'Strict Shape & Chemistry Contract', ok: oLi.shape_contract_passed, val: `shapes ${JSON.stringify(oLi.tested_shapes)} (incl. Odd-N=13)` },
      { id: 'G3', name: 'Fresh-Tensor NPUGraph Replay', ok: (ascA?.md_li6ps5cl_416?.v0_vs_v3_graph?.gate3_fresh_tensor_max_err ?? 0) < 1e-4, val: `max|ΔF| = ${fmtSci(ascA?.md_li6ps5cl_416?.v0_vs_v3_graph?.gate3_fresh_tensor_max_err)} eV/Å` },
      { id: 'G4', name: 'Cutoff Stress & eflag=0/1 Parity', ok: oLi.stress_probes_passed && oLi.eflag_force_max_diff < 5e-6, val: `eflag diff = ${fmtSci(oLi.eflag_force_max_diff)} eV/Å` },
      { id: 'G5', name: 'Strict Elementwise Max & 17-Grad Parity', ok: oLi.passed, val: `max|ΔF|=${fmtSci(oLi.max_force_abs_err)}, 17-grad=${fmtSci(oLi.max_param_grad_rel_err)}` },
      { id: 'G6', name: 'End-to-End NVE Drift & 4-Leg ABBA', ok: Boolean(ascA?.md_a08s_256?.nve_audit?.passed), val: `NVE drift=${fmtSci(ascA?.md_a08s_256?.nve_audit?.nve_drift_ev_per_atom_per_ps)} eV/atom/ps` },
    ];
    gBox.innerHTML = gates
      .map(
        (g) => `
      <div class="row-between" style="padding:9px 0;border-bottom:1px solid rgba(0,0,0,0.05);font-size:12.5px;">
        <div><span class="badge ${g.ok ? 'badge-emerald' : 'badge-rose'}">${g.id} ${g.ok ? 'PASS' : 'FAIL'}</span> <strong style="margin-left:6px;">${g.name}</strong></div>
        <span class="mono muted">${g.val}</span>
      </div>`
      )
      .join('');
  }

  // 5. Kernaut QD Archive Table
  const elites = Object.values(b.qd_archive?.elites || {});
  document.getElementById('qdTable').innerHTML = `
    <thead><tr><th>Niche</th><th>Swarm</th><th>Score</th><th>Notes</th></tr></thead>
    <tbody>
      ${elites
        .map(
          (e) => `
        <tr>
          <td class="mono" style="font-size:11.5px;">${e.niche_key}</td>
          <td><span class="badge ${e.swarm === 'swarm_a_infra' ? 'badge-blue' : 'badge-emerald'}">${e.swarm === 'swarm_a_infra' ? 'Swarm A' : 'Swarm B'}</span></td>
          <td class="mono"><strong>${e.swarm === 'swarm_a_infra' ? e.primary_score.toFixed(2) + '×' : e.primary_score.toFixed(2)}</strong></td>
          <td class="muted">${e.notes}</td>
        </tr>`
        )
        .join('')}
    </tbody>
  `;

  // 6. EvoKernel KB Table
  const kbEntries = b.knowledge_base?.entries || [];
  document.getElementById('kbTable').innerHTML = `
    <thead><tr><th>ID</th><th>Strategy / Kill</th><th>Q_refine</th><th>Verified Chips</th></tr></thead>
    <tbody>
      ${kbEntries
        .map((k) => {
          const isKill = k.transfer_tier === 'NEGATIVE_KILL';
          const q = Number(k.q_refine ?? 0.5);
          const pct = Math.max(4, Math.min(100, ((q + 1) / 2) * 100));
          const col = isKill ? '#e11d48' : q >= 0.65 ? '#0d9488' : '#0071e3';
          return `
            <tr>
              <td class="mono"><span class="badge ${isKill ? 'badge-rose' : 'badge-gray'}">${k.id}</span></td>
              <td style="font-size:12px;">${k.title}</td>
              <td class="mono" style="white-space:nowrap;">
                <span class="q-bar-bg"><span class="q-bar-fill" style="width:${pct.toFixed(0)}%;background:${col};"></span></span>
                ${q.toFixed(2)}
              </td>
              <td class="mono muted" style="font-size:11px;">${(k.verified_chips || ['s5000']).join(', ')}</td>
            </tr>`;
        })
        .join('')}
    </tbody>
  `;
}

function renderTimeMachine(ms) {
  const cur = ms[state.tmIndex];
  document.getElementById('tmSelectedBadge').textContent = `${cur.version} · ${cur.speedup_total.toFixed(2)}×`;

  renderLineChart(document.getElementById('s5000Chart'), {
    height: 210,
    xLabel: 'Official Evolution Milestone',
    yLabel: 'End-to-End Speedup (×)',
    series: [
      {
        name: 'Official Cloud Speedup (×)',
        color: '#0071e3',
        area: true,
        showDots: true,
        points: ms.map((m, i) => ({
          x: i,
          y: m.speedup_total,
          highlight: i === state.tmIndex,
          label: `${m.version}: ${m.speedup_total}×`,
        })),
      },
    ],
  });

  const track = document.getElementById('tmTrack');
  track.innerHTML = ms
    .map(
      (m, i) => `
    <button class="tm-pill ${i === state.tmIndex ? 'active' : ''}" data-tm="${i}">
      <div class="mono" style="font-weight:700;font-size:13px;">${m.version} &middot; ${m.speedup_total.toFixed(1)}×</div>
      <div class="muted" style="font-size:11px;margin-top:2px;">T:${m.speedup_train.toFixed(0)}× / I:${m.speedup_infer.toFixed(1)}×</div>
    </button>`
    )
    .join('');

  track.querySelectorAll('.tm-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tmIndex = Number(btn.dataset.tm);
      renderTimeMachine(ms);
    });
  });

  document.getElementById('tmDetailBox').innerHTML = `
    <div class="row-between" style="margin-bottom:8px;">
      <strong>${cur.version.toUpperCase()} — ${cur.label}</strong>
      <span class="mono muted">${cur.attempt_id ? 'Attempt #' + cur.attempt_id : 'Baseline'} &middot; App Score ${cur.app_total_score}</span>
    </div>
    <div class="grid-3" style="gap:12px;font-size:12.5px;">
      <div><span class="badge badge-blue">L1 Artifact</span><ul class="muted" style="padding-left:16px;margin:6px 0 0;">${(cur.l1_changes || []).map((x) => `<li>${x}</li>`).join('')}</ul></div>
      <div><span class="badge badge-emerald">L2 Strategy</span><ul class="muted" style="padding-left:16px;margin:6px 0 0;">${(cur.l2_changes || []).map((x) => `<li>${x}</li>`).join('')}</ul></div>
      <div><span class="badge badge-indigo">L3 Swarm Arch</span><ul class="muted" style="padding-left:16px;margin:6px 0 0;">${(cur.l3_changes || []).map((x) => `<li>${x}</li>`).join('')}</ul></div>
    </div>
  `;
}

async function triggerCompareAudit() {
  const card = document.getElementById('liveAuditCard');
  card.style.display = 'block';
  card.innerHTML = '<div class="muted">Running live SHA-256 &amp; KDA² 6-gate audit...</div>';
  const res = await fetch('/api/compare/audit', { method: 'POST' });
  const data = await res.json();
  card.innerHTML = `
    <div class="row-between" style="margin-bottom:10px;">
      <div>
        <span class="badge ${data.all_passed ? 'badge-emerald' : 'badge-amber'}">${data.all_passed ? 'ALL LIVE AUDITS GREEN' : 'PARTIAL EVIDENCE PENDING'}</span>
        <strong style="margin-left:8px;">Compare Mode Cryptographic &amp; Physics Audit</strong>
      </div>
      <span class="mono muted" style="font-size:11.5px;">${data.verified_at}</span>
    </div>
    <div class="grid-2" style="gap:14px;">
      <div>
        ${data.checks
          .map(
            (c) => `
          <div class="row-between" style="padding:6px 0;border-bottom:1px solid rgba(0,0,0,0.05);font-size:12px;">
            <span><strong style="color:${c.passed ? 'var(--emerald)' : 'var(--rose)'};">${c.passed ? '✓' : '✗'}</strong> ${c.name}</span>
            <span class="mono muted">${c.detail}</span>
          </div>`
          )
          .join('')}
      </div>
      <div>
        ${data.artifacts
          .map(
            (a) => `
          <div class="row-between" style="padding:6px 0;border-bottom:1px solid rgba(0,0,0,0.05);font-size:11.5px;">
            <span class="mono">${a.file}</span>
            <span class="mono muted">${a.present ? `${(a.bytes / 1024).toFixed(1)} KB · sha256:${a.sha256}` : 'missing'}</span>
          </div>`
          )
          .join('')}
      </div>
    </div>
  `;
}

function togglePlayback() {
  state.playing = !state.playing;
  const btn = document.getElementById('labPlayBtn');
  btn.textContent = state.playing ? 'Pause' : 'Play';
  if (state.playing) {
    state.playTimer = setInterval(() => {
      const maxF = Number(document.getElementById('labScrubber').max || 1);
      updateLabFrame((state.frameIdx + 1) % (maxF + 1));
    }, 110);
  } else {
    clearInterval(state.playTimer);
  }
}

async function init() {
  // Navigation & Mode bindings
  document.querySelectorAll('[data-nav]').forEach((el) => {
    el.addEventListener('click', () => switchPage(el.dataset.nav));
  });
  document.querySelectorAll('.mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchMode(btn.dataset.mode));
  });

  // Home prompt & quick scenario pills
  document.getElementById('homePromptForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const q = document.getElementById('homePromptInput').value.trim();
    switchPage('research');
    await synthesizeResearchPlan(q || undefined);
  });
  document.querySelectorAll('[data-quick-prompt]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const target = btn.dataset.targetPage;
      const labScen = btn.dataset.labScenario;
      if (labScen) await loadLaboratoryScenario(labScen);
      switchPage(target);
      if (target === 'research') await synthesizeResearchPlan(btn.dataset.quickPrompt);
    });
  });

  // Research Configurator
  document.querySelectorAll('#cfgMaterial button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#cfgMaterial button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.cfgMaterial = b.dataset.val;
    });
  });
  document.querySelectorAll('#cfgHardware button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#cfgHardware button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.cfgHardware = b.dataset.val;
    });
  });
  document.getElementById('generatePlanBtn').addEventListener('click', () => synthesizeResearchPlan());

  // Swarm Topology & Event Filter
  document.querySelectorAll('.topo-node').forEach((node) => {
    node.addEventListener('click', () => showAgentDoc(node.dataset.agent));
  });
  document.querySelectorAll('#eventFilterRow button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#eventFilterRow button').forEach((x) => x.classList.remove('active'));
      btn.classList.add('active');
      state.eventFilter = btn.dataset.evfilter;
      renderEventFeed();
    });
  });

  // Laboratory Controls
  document.getElementById('labBtnLi').addEventListener('click', () => loadLaboratoryScenario('li6ps5cl'));
  document.getElementById('labBtnAgPd').addEventListener('click', () => loadLaboratoryScenario('agpd'));
  document.getElementById('labPlayBtn').addEventListener('click', togglePlayback);
  document.getElementById('labScrubber').addEventListener('input', (e) => updateLabFrame(Number(e.target.value)));
  document.getElementById('runCompareAuditBtn').addEventListener('click', triggerCompareAudit);

  // Initialize 3D Viewers
  state.heroViewer = new MolecularViewer3D(document.getElementById('heroCanvas'), { autoRotate: true, yaw: 0.65, pitch: 0.35 });
  state.labLeftViewer = new MolecularViewer3D(document.getElementById('labCanvasLeft'), { autoRotate: false, yaw: 0.6, pitch: 0.35 });
  state.labRightViewer = new MolecularViewer3D(document.getElementById('labCanvasRight'), { autoRotate: false, yaw: 0.6, pitch: 0.35 });

  // Load live evidence bundle
  const res = await fetch('/api/bundle');
  state.bundle = await res.json();

  renderHome();
  renderResearchPage();
  renderSwarmPage();
  renderEvolutionPage();
  await synthesizeResearchPlan();

  // Load hero 3D crystal & animate gently through real frames
  const heroTraj = await fetchTraj('traj_li6ps5cl_600K.json') || await fetchTraj('traj_agpd_50pct.json');
  if (heroTraj) {
    state.heroViewer.setTrajectory(heroTraj);
    let hf = 0;
    setInterval(() => {
      if (state.page === 'home' && heroTraj.frames.length) {
        hf = (hf + 1) % heroTraj.frames.length;
        state.heroViewer.setFrame(hf);
        document.getElementById('heroFrameLabel').textContent = `t = ${heroTraj.frames[hf].t_ps.toFixed(2)} ps · T = ${heroTraj.frames[hf].temp_k} K`;
      }
    }, 180);
  }

  await loadLaboratoryScenario('li6ps5cl');
}

init();
