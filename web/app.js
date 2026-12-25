/**
 * EvoMatter Web Studio — Zero-Build Native ES Module Entrypoint.
 *
 * Orchestrates top-level navigation, Live/Replay/Compare operating modes,
 * the 5-Act Guided Stage Demo storyboard, 3D viewer bootstrap, and DOM bindings.
 */

import { MolecularViewer3D } from './viewer3d.js';
import { renderEvolutionPage, triggerCompareAudit } from './js/evolution.js';
import { renderHome, renderHomeProtagonistConv } from './js/home.js';
import {
  loadLaboratoryScenario,
  renderLaboratoryCharts,
  togglePlayback,
  updateLabFrame,
} from './js/lab.js';
import { computeTotalMdNs, fetchTraj, state } from './js/state.js';
import { renderEventFeed, renderSwarmPage, showAgentDoc } from './js/swarm.js';
import { renderResearchPage, synthesizeResearchPlan } from './js/walkthrough.js';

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
    descEl.textContent = 'Displaying real measured MTT S5000 (141.49x) + Huawei Ascend 910C/910B4 + NVIDIA RTX PRO 6000 verified runs.';
  } else if (mode === 'replay') {
    titleEl.textContent = 'Offline Replay Mode';
    descEl.textContent = 'Self-contained deterministic replay over archived cloud, Ascend, and Blackwell trajectories (exhibition-hall safe).';
    switchPage('evolution');
  } else {
    titleEl.textContent = 'Compare & Audit Mode';
    descEl.textContent = 'Running live SHA-256 artifact integrity, KDA^2 6-gate parity, and Speedup Retention R checks.';
    switchPage('evolution');
    triggerCompareAudit();
  }
}

const navActions = {
  jumpToLab: async (scenario) => {
    switchPage('laboratory');
    await loadLaboratoryScenario(scenario);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  },
};

function getDemoActs() {
  const totalNs = computeTotalMdNs(state.bundle).toFixed(2);
  return [
    {
      title: 'Swarm B Protagonist — Dual-Domain Closed-Loop Iterative FT⇄MD Convergence (2/2 ALL 4/4 GREEN!)',
      caption: 'EvoMatter puts true MD-feedback iterative convergence center stage: Scenario #1 Battery (Iter 0 1/4 FAIL F=153.2 → Iter 1 96f seed exposes σ_F(MD)=19.35 & Li5=24.43 → Iter 2 QBC 366f=6.1% pool, 0.54s CUDA v22 → ALL 4/4 GREEN Auto-Early-Stop!) and Cross-Domain Scenario #2 Liquid Water H₂O-PBE0TS (Element #22 H: Iter 0 0/4 FAIL F=466.9, 81% intact → Iter 4 4/4 ALL GREEN F=42.85, 100% intact H₂O, PRL g_OO)!',
      run: async () => {
        switchPage('home');
        state.homeConvScenario = 'battery';
        renderHomeProtagonistConv(navActions);
        window.scrollTo({ top: 380, behavior: 'smooth' });
      },
    },
    {
      title: 'Side-by-Side 3D Lab: Liquid Water H₂O-PBE0TS Iter 0 (0/4 FAIL) vs Iter 4 (4/4 ALL GREEN + g_OO)!',
      caption: 'Watch 64 real H₂O molecules (from our 512-H₂O / 1,536-atom 300 K MD) transform from zero-shot dissociation (Iter 0: 81.25% intact, collapsed g_OO r₁=2.425 Å, F=466.9 meV/Å) to 100.0% intact H₂O & textbook PRL-2018 hydrogen-bond structure (Iter 4: r₁=2.725 Å, g₁=3.021, F=42.85 meV/Å, R=1.0111, 0 kernel recompiles)!',
      run: async () => {
        switchPage('laboratory');
        await loadLaboratoryScenario('conv_water');
        window.scrollTo({ top: 100, behavior: 'smooth' });
      },
    },
    {
      title: 'Live Humanize2 E2E (53.95 s, 15 AutoSkills) & 293.53 ns Universal Zero-Shot Atlas!',
      caption: `All 3 Humanize2 stages ran live on RTX PRO 6000 (including the live Iter 0→Iter 2 FT⇄MD loop & 15 Science AutoSkills!), backed by ${totalNs} ns of real MD across 11 Material Classes + 2 Battery Interfaces & 22 Elements with 4× autonomous Physics Rubric self-corrections.`,
      run: async () => {
        switchPage('research');
        window.scrollTo({ top: 380, behavior: 'smooth' });
      },
    },
    {
      title: 'Universal Atlas Wave 11 (22 Elements): ccp-Li₃(In,Sc)Cl₆, Cathode Interface & +2% Strain Volcano!',
      caption: 'Zero-shot 118-element DPA4C resolves the monotonic M³⁺ periodic law (Sc < In < Y), all-solid-state cathode interface LiCoO₂|ccp-Li₃InCl₆ (Co Z=27 = 21st elem, Self-Correction #4 ≤450 K), and a +89.8% 300 K tensile strain volcano peak at +2%!',
      run: async () => {
        switchPage('laboratory');
        await loadLaboratoryScenario('wave11_fullcell');
        window.scrollTo({ top: 100, behavior: 'smooth' });
      },
    },
    {
      title: 'Swarm A 4-Chip Foundation (v22 149.3× · 12,215 ns/d · Ascend 910B4 16/16 + 14× NVE) & 37/37 AUDITS GREEN',
      caption: 'Swarm A multiplies compute across RTX PRO 6000 (12,215 ns/d = 10,278× LAMMPS; CUDA v22 149.3× B=8 / 140.6× A08 / 99.5× B=32 / 0.809 s 5k FT), Huawei Ascend 910C/910B4 CANN 9.0.0 Pure-ACL (ALL 16/16 Chemistries + 14× NVE PASS, 0 recompiles!), and MTT S5000 (141.49×) — 37/37 LIVE AUDITS GREEN.',
      run: async () => {
        switchPage('evolution');
        await triggerCompareAudit();
        window.scrollTo({ top: 0, behavior: 'smooth' });
      },
    },
  ];
}

async function renderDemoAct(idx) {
  const acts = getDemoActs();
  state.demoAct = ((idx % acts.length) + acts.length) % acts.length;
  const act = acts[state.demoAct];
  document.getElementById('demoActBadge').textContent = `ACT ${state.demoAct + 1} / ${acts.length}`;
  document.getElementById('demoActTitle').textContent = act.title;
  document.getElementById('demoActCaption').textContent = act.caption;
  document.getElementById('demoProgressFill').style.width = `${((state.demoAct + 1) / acts.length) * 100}%`;
  await act.run();
}

function stopDemoAuto() {
  if (state.demoAutoTimer) {
    clearInterval(state.demoAutoTimer);
    state.demoAutoTimer = null;
    const ab = document.getElementById('demoAutoBtn');
    if (ab) ab.textContent = 'Auto-Play (10s)';
  }
}

function toggleGuidedDemo(forceOpen = null) {
  state.demoOpen = forceOpen !== null ? forceOpen : !state.demoOpen;
  document.getElementById('guidedDemoDock')?.classList.toggle('open', state.demoOpen);
  if (state.demoOpen) {
    renderDemoAct(0);
  } else {
    stopDemoAuto();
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

  // Home Protagonist Iterative Convergence Scenario Tabs
  document.querySelectorAll('#homeConvScenarioTabs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#homeConvScenarioTabs button').forEach((x) => x.classList.remove('active'));
      btn.classList.add('active');
      state.homeConvScenario = btn.dataset.convScen;
      renderHomeProtagonistConv(navActions);
    });
  });

  // Laboratory Scenario Controls
  const labBindings = [
    ['labBtnConvBatt', 'conv_battery'],
    ['labBtnConvWater', 'conv_water'],
    ['labBtnWave11', 'wave11_fullcell'],
    ['labBtnLi', 'li6ps5cl'],
    ['labBtnWave10', 'wave10_latp_interface'],
    ['labBtnWave89', 'wave89_qbc_poly_ap'],
    ['labBtnWave7', 'wave7_halide_100ns'],
    ['labBtnWave6', 'wave6_na3ps4_gpucb'],
    ['labBtnPro6000', 'pro6000_ns'],
    ['labBtnNasicon', 'nasicon_na'],
    ['labBtnLLZO', 'llzo_garnet'],
    ['labBtnLGPS', 'lgps_he'],
    ['labBtnAgPd', 'agpd'],
  ];
  for (const [id, scen] of labBindings) {
    document.getElementById(id)?.addEventListener('click', () => loadLaboratoryScenario(scen));
  }
  document.querySelectorAll('#labTempPills button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#labTempPills button').forEach((x) => x.classList.remove('active'));
      btn.classList.add('active');
      state.labRightTemp = Number(btn.dataset.temp);
      loadLaboratoryScenario('li6ps5cl');
    });
  });
  document.getElementById('labPlayBtn').addEventListener('click', togglePlayback);
  document.getElementById('labScrubber').addEventListener('input', (e) => updateLabFrame(Number(e.target.value)));
  document.getElementById('runCompareAuditBtn').addEventListener('click', triggerCompareAudit);

  // Guided 5-Act Stage Demo Storyboard controls
  document.getElementById('guidedDemoBtn')?.addEventListener('click', () => toggleGuidedDemo());
  document.getElementById('demoCloseBtn')?.addEventListener('click', () => toggleGuidedDemo(false));
  document.getElementById('demoPrevBtn')?.addEventListener('click', () => { stopDemoAuto(); renderDemoAct(state.demoAct - 1); });
  document.getElementById('demoNextBtn')?.addEventListener('click', () => { stopDemoAuto(); renderDemoAct(state.demoAct + 1); });
  document.getElementById('demoAutoBtn')?.addEventListener('click', () => {
    if (state.demoAutoTimer) {
      stopDemoAuto();
    } else {
      document.getElementById('demoAutoBtn').textContent = 'Pause Auto';
      state.demoAutoTimer = setInterval(() => renderDemoAct(state.demoAct + 1), 10000);
    }
  });

  // Initialize 3D Viewers
  state.heroViewer = new MolecularViewer3D(document.getElementById('heroCanvas'), { autoRotate: true, yaw: 0.65, pitch: 0.35 });
  state.labLeftViewer = new MolecularViewer3D(document.getElementById('labCanvasLeft'), { autoRotate: false, yaw: 0.6, pitch: 0.35 });
  state.labRightViewer = new MolecularViewer3D(document.getElementById('labCanvasRight'), { autoRotate: false, yaw: 0.6, pitch: 0.35 });

  // Load live evidence bundle
  const res = await fetch('/api/bundle');
  state.bundle = await res.json();

  renderHome(navActions);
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

  await loadLaboratoryScenario('conv_battery');
}

init();
