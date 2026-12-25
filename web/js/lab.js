/**
 * Page 04 (Laboratory) — Dual-Viewport 3D Molecular Comparison, Scrubber/Playback,
 * Synchronized MSD / Arrhenius / g_OO / Van Hove / Active-Learning SVG Charts.
 */

import { renderLineChart } from '../charts.js';
import { renderFinetuneAndSameBudget } from './finetune.js';
import { fetchTraj, fmtSci, state } from './state.js';

export async function loadLaboratoryScenario(scenario) {
  state.labScenario = scenario;
  state.frameIdx = 0;

  const btnMap = {
    labBtnConvBatt: 'conv_battery',
    labBtnConvWater: 'conv_water',
    labBtnWave11: 'wave11_fullcell',
    labBtnLi: 'li6ps5cl',
    labBtnWave10: 'wave10_latp_interface',
    labBtnWave89: 'wave89_qbc_poly_ap',
    labBtnWave7: 'wave7_halide_100ns',
    labBtnWave6: 'wave6_na3ps4_gpucb',
    labBtnPro6000: 'pro6000_ns',
    labBtnNasicon: 'nasicon_na',
    labBtnLLZO: 'llzo_garnet',
    labBtnLGPS: 'lgps_he',
    labBtnAgPd: 'agpd',
  };
  for (const [id, key] of Object.entries(btnMap)) {
    document.getElementById(id)?.classList.toggle('active', scenario === key);
  }

  const tempBar = document.getElementById('labTempBar');
  const vhSec = document.getElementById('vanHoveSection');
  if (tempBar) tempBar.style.display = scenario === 'li6ps5cl' ? 'flex' : 'none';
  if (vhSec) vhSec.style.display = scenario === 'li6ps5cl' ? 'grid' : 'none';

  if (scenario === 'conv_battery') {
    document.getElementById('labHeading').textContent = 'Protagonist #1 — Battery Iterative FT⇄MD Convergence: Iter 0 (Zero-Shot FAIL) vs Iter 2 (4/4 ALL GREEN!)';
    document.getElementById('labLeftTitle').textContent = 'Iter 0 · Zero-Shot Li₅PS₄Cl₂ @ 600 K (1/4 FAIL · F=153.2 meV/Å · Inverted Halide Physics!)';
    document.getElementById('labRightTitle').textContent = 'Iter 2 · Converged Li₅PS₄Cl₂ @ 600 K (4/4 ALL GREEN · F=65.5 · σ_F=12.1 · 6.1% Pool · R=0.9992!)';
    state.leftTraj = await fetchTraj('traj_conv_battery_iter0_li5ps4cl2_600K.json') || await fetchTraj('traj_li6ps5cl_600K.json');
    state.rightTraj = await fetchTraj('traj_conv_battery_iterfinal_li5ps4cl2_600K.json') || await fetchTraj('traj_li6ps5cl_600K.json');
  } else if (scenario === 'conv_water') {
    document.getElementById('labHeading').textContent = 'Protagonist #2 — Cross-Domain H₂O-PBE0TS-MD Liquid Water (Elem #22 H): Iter 0 (0/4 FAIL) vs Iter 4 (4/4 ALL GREEN!)';
    document.getElementById('labLeftTitle').textContent = 'Iter 0 · Zero-Shot H₂O @ 300 K (0/4 FAIL · F=466.9 · 81.3% Intact · Collapsed g_OO r₁=2.425 Å!)';
    document.getElementById('labRightTitle').textContent = 'Iter 4 · Converged H₂O @ 300 K (4/4 ALL GREEN · F=42.85 · 100.0% Intact · PRL g_OO r₁=2.725 Å!)';
    state.leftTraj = await fetchTraj('traj_conv_water_iter0_300K.json') || await fetchTraj('traj_li6ps5cl_300K.json');
    state.rightTraj = await fetchTraj('traj_conv_water_iterfinal_300K.json') || await fetchTraj('traj_li6ps5cl_600K.json');
  } else if (scenario === 'wave11_fullcell') {
    document.getElementById('labHeading').textContent = 'Wave 11 Full-Cell 21-Element Atlas (273.38 ns): Class #10 ccp-Li₃(In,Sc)Cl₆, Cathode Interface & +2% Strain Volcano!';
    document.getElementById('labLeftTitle').textContent = '600 K · Class #10 Commercial ccp-Li₃InCl₆ (In Z=49 · 320 Atoms · E_a=0.296 eV · 6/6 PASS!)';
    document.getElementById('labRightTitle').textContent = 'Cathode Interface · Edge-Plane LiCoO₂ | ccp-Li₃InCl₆ (Co Z=27 = 21st Elem · Self-Correction #4!)';
    state.leftTraj = await fetchTraj('traj_pro6000_li3incl6_600K.json') || await fetchTraj('traj_pro6000_ccp_li3ybr6_600K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_interface_lco_lic_550K.json') || await fetchTraj('traj_pro6000_interface_lgps_lyb_450K.json');
  } else if (scenario === 'li6ps5cl') {
    const tR = state.labRightTemp || 600;
    document.getElementById('labHeading').textContent = 'Why Do Solid-State Batteries Lose Range in Winter? (Li₆PS₅Cl · 540 ps 6-T Study)';
    document.getElementById('labLeftTitle').textContent = '250 K · Winter Sub-Zero Caged Lock-In (416 Atoms · 30 ps)';
    document.getElementById('labRightTitle').textContent = `${tR} K · ${tR >= 500 ? 'Superionic Li⁺ Hopping' : 'Thermal Activation'} (416 Atoms · 30 ps)`;
    state.leftTraj = await fetchTraj('traj_li6ps5cl_250K.json');
    state.rightTraj = await fetchTraj(`traj_li6ps5cl_${tR}K.json`) || await fetchTraj('traj_li6ps5cl_600K.json');
  } else if (scenario === 'wave10_latp_interface') {
    document.getElementById('labHeading').textContent = 'Wave 10 (>219 ns & >10,000× LAMMPS!): Class #9 LATP (Ti/Al), 6-Elem LGPS|Li₃YBr₆ Interface & 300 K Na⁺';
    document.getElementById('labLeftTitle').textContent = '800 K · Class #9 Commercial LATP Li₁.₅Al₀.₅Ti₁.₅(PO₄)₃ (R-3c · 444 Atoms · 10.1× Boost!)';
    document.getElementById('labRightTitle').textContent = '450 K · First 6-Elem Solid-Solid Interface LGPS | ccp-Li₃YBr₆ (380 Atoms · 40.4–51.1% Li⁺ Crossed!)';
    state.leftTraj = await fetchTraj('traj_pro6000_latp_800K.json') || await fetchTraj('traj_pro6000_llzo_700K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_interface_lgps_lyb_450K.json') || await fetchTraj('traj_pro6000_interface_lgps_lyb_600K.json');
  } else if (scenario === 'wave89_qbc_poly_ap') {
    document.getElementById('labHeading').textContent = 'Wave 8–9 (147.10 ns!): Sub-Second QBC Active Learning (2× DFT Savings), 2×2 Halide Polymorphs & Class #8 Antiperovskite Li₃OCl';
    document.getElementById('labLeftTitle').textContent = '600 K · ccp Rocksalt Halide Li₃YBr₆ (C2/m · 360 Atoms · 3D Isotropic D_z/D_xy=0.86×!)';
    document.getElementById('labRightTitle').textContent = '780 K · Class #8 Antiperovskite Li₂.₈₇₅OCl₀.₈₇₅ (Pm-3m · 971× Schottky + R2→R3 Melting Fix!)';
    state.leftTraj = await fetchTraj('traj_pro6000_ccp_li3ybr6_600K.json') || await fetchTraj('traj_pro6000_li3ybr6_600K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_li3ocl_800K.json') || await fetchTraj('traj_pro6000_li3ycl6_600K.json');
  } else if (scenario === 'wave7_halide_100ns') {
    document.getElementById('labHeading').textContent = 'Wave 7 (>100 ns Milestone: 109.16 ns!): Class #7 Halide Li₃YCl₆ (1D→3D) & 32.64 ns Winter Crossover (275 K Onset!)';
    document.getElementById('labLeftTitle').textContent = '600 K · Class #7 Trigonal Halide Li₃YCl₆ (P-3m1 · 360 Atoms · Zero-Shot Y Z=39!)';
    document.getElementById('labRightTitle').textContent = '275 K (+1.9 °C) · Exact Winter Diffusive Onset of Li₆PS₅Cl (1.0 ns · β=0.764 · 11,511 ns/d!)';
    state.leftTraj = await fetchTraj('traj_pro6000_li3ycl6_600K.json') || await fetchTraj('traj_li6ps5cl_600K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_li6ps5cl_275K_1ns.json') || await fetchTraj('traj_pro6000_li6ps5cl_300K_1ns.json');
  } else if (scenario === 'wave6_na3ps4_gpucb') {
    document.getElementById('labHeading').textContent = 'Wave 6 Frontier: Class #6 Sulfide Na₂.₅PS₃.₅Cl₀.₅ (>3,620× Boost) & 3-Round GP-UCB Champion Li₅PS₄Cl₂ (+62.3%)';
    document.getElementById('labLeftTitle').textContent = '600 K · Class #6 Cubic Sulfide Na₂.₅PS₃.₅Cl₀.₅ (I-43m · 405 Atoms · Zero-Shot Na⁺!)';
    document.getElementById('labRightTitle').textContent = '600 K · 3-Round GP-UCB Champion Li₅PS₄Cl₂ (1,874.5 mS/cm · +62.3% vs Li₆PS₅Cl!)';
    state.leftTraj = await fetchTraj('traj_pro6000_na3ps4_600K.json') || await fetchTraj('traj_pro6000_nasicon_na_800K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_gpucb_winner_600K.json') || await fetchTraj('traj_pro6000_li55ps45cl15_600K.json');
  } else if (scenario === 'pro6000_ns') {
    document.getElementById('labHeading').textContent = '16.32 ns Batched Marathon (9,491 ns/day): 1.0 ns Winter 250 K (-23 °C) vs 1.0 ns Room-Temp 300 K';
    document.getElementById('labLeftTitle').textContent = '250 K (-23 °C) · 1.0 ns Winter Cage-Correlated (β=0.588, σ=23.8 mS/cm · v14_batch_md)';
    document.getElementById('labRightTitle').textContent = '300 K (27 °C) · 1.0 ns Room-Temp Diffusive (β=0.777, σ=60.4 mS/cm · SCI-KILL-001 Resolved!)';
    state.leftTraj = await fetchTraj('traj_pro6000_li6ps5cl_250K_1ns.json') || await fetchTraj('traj_li6ps5cl_250K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_li6ps5cl_300K_1ns.json') || await fetchTraj('traj_pro6000_li6ps5cl_300K.json');
  } else if (scenario === 'nasicon_na') {
    document.getElementById('labHeading').textContent = 'Beyond Lithium! Class #5 Sodium-Ion NASICON (Na₃Zr₂Si₂PO₁₂) & Autonomous Ta-Doped LLZTO';
    document.getElementById('labLeftTitle').textContent = '800 K · Sodium-Ion NASICON Na₃Zr₂Si₂PO₁₂ (480 Atoms · R-3c · Zero-Shot Na⁺/Si!)';
    document.getElementById('labRightTitle').textContent = '800 K · Autonomous Winner Ta-LLZTO (Aliovalent Ta⁵⁺ + V_Li · Zero-Shot Ta Z=73!)';
    state.leftTraj = await fetchTraj('traj_pro6000_nasicon_na_800K.json') || await fetchTraj('traj_pro6000_llzo_700K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_llzto_800K.json') || await fetchTraj('traj_pro6000_llzo_700K.json');
  } else if (scenario === 'llzo_garnet') {
    document.getElementById('labHeading').textContent = 'Material Class #4: Cubic Oxide Garnet LLZO Li₇La₃Zr₂O₁₂ (Zero-Shot La/Zr/O · 5.40 ns R2 · 6/6 Rubric PASS)';
    document.getElementById('labLeftTitle').textContent = '800 K · Cubic Garnet LLZO (Ia-3d · 384 Atoms · 3D Isotropic · FW_MSD=0.14 Å²)';
    document.getElementById('labRightTitle').textContent = '600 K · Mixed-Halide Argyrodite Li₆PS₅Cl₀.₅Br₀.₅ (1,025 mS/cm · Sulfide Contrast)';
    state.leftTraj = await fetchTraj('traj_pro6000_llzo_700K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_li6ps5cl05br05_600K.json') || await fetchTraj('traj_pro6000_li6ps5cl_600K.json');
  } else if (scenario === 'lgps_he') {
    document.getElementById('labHeading').textContent = 'Material Class #3 (Tetragonal LGPS 1D c-Axis Channels) & Halogen-Rich Vacancy Doping (Li₅.₅PS₄.₅Cl₁.₅)';
    document.getElementById('labLeftTitle').textContent = '600 K · Tetragonal LGPS Li₁₀GeP₂S₁₂ (P4₂/nmc · D_z/D_xy = 2.84× · Zero-Shot Ge)';
    document.getElementById('labRightTitle').textContent = '600 K · Vacancy-Doped Li₅.₅PS₄.₅Cl₁.₅ (1,106 mS/cm · +28.6% Superionic Boost)';
    state.leftTraj = await fetchTraj('traj_pro6000_lgps_600K.json');
    state.rightTraj = await fetchTraj('traj_pro6000_li55ps45cl15_600K.json');
  } else {
    document.getElementById('labHeading').textContent = 'Melt-Quench Liquid AgPd Alloy (A08 @ 2000 K) · Composition-Driven Diffusion & RDF';
    const agT = state.bundle.ascend_swarm_b?.agpd_composition_study?.temperature_k || 2000;
    document.getElementById('labLeftTitle').textContent = `25% Ag / 75% Pd · ${agT} K Melt-Quench (256 Atoms · 16 ps)`;
    document.getElementById('labRightTitle').textContent = `75% Ag / 25% Pd · ${agT} K Melt-Quench (256 Atoms · 16 ps)`;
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

export function updateLabFrame(idx) {
  state.frameIdx = idx;
  state.labLeftViewer?.setFrame(idx);
  state.labRightViewer?.setFrame(idx);
  document.getElementById('labScrubber').value = String(idx);

  const fL = state.leftTraj?.frames?.[idx];
  const fR = state.rightTraj?.frames?.[idx];
  const tPs = fR?.t_ps ?? fL?.t_ps ?? 0;
  document.getElementById('labTimeReadout').textContent = `t = ${Number(tPs).toFixed(2)} ps`;

  if (state.labScenario === 'conv_water') {
    const mL = state.leftTraj?.msd_by_species?.O?.[idx];
    const mR = state.rightTraj?.msd_by_species?.O?.[idx];
    document.getElementById('labLeftBadge').textContent = mL !== undefined ? `Iter 0 O-MSD: ${mL.toFixed(2)} Å²` : 'Loading...';
    document.getElementById('labRightBadge').textContent = mR !== undefined ? `Iter 4 O-MSD: ${mR.toFixed(2)} Å²` : 'Loading...';
  } else if (state.labScenario === 'nasicon_na' || state.labScenario === 'wave6_na3ps4_gpucb') {
    const mL = state.leftTraj?.msd_by_species?.Na?.[idx] ?? state.leftTraj?.msd_by_species?.Li?.[idx];
    const mR = state.rightTraj?.msd_by_species?.Li?.[idx];
    document.getElementById('labLeftBadge').textContent = mL !== undefined ? `Na⁺ MSD: ${mL.toFixed(2)} Å²` : 'Loading...';
    document.getElementById('labRightBadge').textContent = mR !== undefined ? `Li⁺ MSD: ${mR.toFixed(2)} Å²` : 'Loading...';
  } else if (state.labScenario !== 'agpd') {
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

export function togglePlayback() {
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

export function renderLaboratoryCharts() {
  const ascB = state.bundle.ascend_swarm_b;
  const c1 = document.getElementById('labChart1');
  const c2 = document.getElementById('labChart2');
  const cursorT = state.rightTraj?.times_ps?.[state.frameIdx];

  if (state.labScenario === 'conv_battery') {
    const cb = state.bundle.conv_battery;
    const iters = cb?.iterations || [];
    document.getElementById('labChart1Title').textContent = 'Iter 0 (Zero-Shot) vs Iter 2 (Converged) Live Li₅PS₄Cl₂ MSD(t) @ 600 K';
    document.getElementById('labChart2Title').textContent = 'Autonomous Convergence: F-RMSE & On-Trajectory σ_F(MD) (Iter 0 → Iter 2 ALL 4/4 GREEN)';
    document.getElementById('labChart2Badge').textContent = 'AUTO-EARLY-STOP @ Iter 2 · 4/4 GREEN!';
    const s1 = [];
    if (state.rightTraj) {
      s1.push({ name: 'Iter 2 Converged Li⁺ MSD (4/4 GREEN · σ=702 mS/cm)', color: '#0d9488', area: true, points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Li[i] })) });
    }
    if (state.leftTraj) {
      s1.push({ name: 'Iter 0 Zero-Shot Li⁺ MSD (1/4 FAIL · σ=550 mS/cm)', color: '#e11d48', dashed: true, points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Li[i] })) });
    }
    renderLineChart(c1, { series: s1, xLabel: 'Time (ps)', yLabel: 'Li⁺ MSD (Å²)', cursorX: cursorT });
    if (iters.length) {
      renderLineChart(c2, {
        series: [
          { name: '3-Stoich Test F-RMSE (meV/Å)', color: '#0071e3', area: true, showDots: true, points: iters.map((r) => ({ x: r.iter, y: r.chemical_accuracy.combined_f_rmse_mev_a })) },
          { name: 'Live MD σ_F(MD) Committee (meV/Å)', color: '#0d9488', showDots: true, points: iters.filter((r) => r.on_trajectory_sigma_f_md?.available).map((r) => ({ x: r.iter, y: r.on_trajectory_sigma_f_md.mean_mev_a })) },
          { name: 'Rubric Gate (< 72 meV/Å)', color: '#e11d48', dashed: true, points: [{ x: 0, y: 72 }, { x: iters.at(-1).iter, y: 72 }] },
        ],
        xLabel: 'Iteration (0=Zero-Shot · 1=96f Seed · 2=366f QBC Early-Stop)',
        yLabel: 'meV / Å',
      });
    }
  } else if (state.labScenario === 'conv_water') {
    const cw = state.bundle.conv_water;
    const iters = cw?.iterations || [];
    document.getElementById('labChart1Title').textContent = 'Liquid Water H₂O-PBE0TS g_OO(r): Iter 0 (Collapsed 2.425 Å) vs Iter 4 (PRL-2018 2.725 Å!)';
    document.getElementById('labChart2Title').textContent = 'Autonomous Water Convergence: F-RMSE (466.9 → 42.85) & σ_F(MD) (42.7 → 15.9 meV/Å)';
    document.getElementById('labChart2Badge').textContent = 'AUTO-EARLY-STOP @ Iter 4 · 100% H₂O!';
    if (iters.length >= 2) {
      const g0 = iters[0].liquid_water_physics?.goo_curve;
      const gF = iters.at(-1).liquid_water_physics?.goo_curve;
      if (g0 && gF) {
        renderLineChart(c1, {
          xLabel: 'O–O Distance r (Å) · Published PRL 2018 PBE0+TS Peak r₁ = 2.74 Å, g₁ = 3.02',
          yLabel: 'g_OO(r)',
          cursorX: 2.74,
          series: [
            { name: `Iter 0 Zero-Shot (Collapsed r₁=${iters[0].liquid_water_physics.goo_r1_a} Å)`, color: '#e11d48', dashed: true, points: g0.r_a.map((r, i) => ({ x: r, y: g0.g_oo[i] })).filter((p) => p.x >= 2.0 && p.x <= 5.8) },
            { name: `Iter ${iters.at(-1).iter} Converged (r₁=${iters.at(-1).liquid_water_physics.goo_r1_a} Å, g₁=${iters.at(-1).liquid_water_physics.goo_g1})`, color: '#0d9488', area: true, points: gF.r_a.map((r, i) => ({ x: r, y: gF.g_oo[i] })).filter((p) => p.x >= 2.0 && p.x <= 5.8) },
          ],
        });
      }
      renderLineChart(c2, {
        series: [
          { name: 'Held-Out H₂O F-RMSE (meV/Å)', color: '#0071e3', area: true, showDots: true, points: iters.map((r) => ({ x: r.iter, y: r.chemical_accuracy.f_rmse_mev_a })) },
          { name: 'On-Trajectory σ_F(MD) (meV/Å)', color: '#0d9488', showDots: true, points: iters.filter((r) => r.on_trajectory_sigma_f_md?.available).map((r) => ({ x: r.iter, y: r.on_trajectory_sigma_f_md.mean_mev_a })) },
          { name: 'Rubric Gate (< 56 meV/Å)', color: '#e11d48', dashed: true, points: [{ x: 0, y: 56 }, { x: iters.at(-1).iter, y: 56 }] },
        ],
        xLabel: 'Iteration (0=Zero-Shot → 4=240f ALL 4/4 GREEN)',
        yLabel: 'meV / Å',
      });
    }
  } else if (state.labScenario === 'wave11_fullcell') {
    const w11 = state.bundle.nvidia_wave11_fullcell;
    const strains = w11?.study_aa_300K_stack_pressure_strain_activation_volume?.strains || [];
    const inT = w11?.study_y_halide_m3_periodic_table?.ccp_li3incl6_class10_in_z49?.temperatures || [];
    const scT = w11?.study_y_halide_m3_periodic_table?.ccp_li3sccl6_sc_z21?.temperatures || [];
    document.getElementById('labChart1Title').textContent = 'Study AA · 300 K Room-Temp Mechanical Strain Volcano (+2% Peak = +89.8%, +4% Collapse!)';
    document.getElementById('labChart2Title').textContent = 'Study Y · Class #10 M³⁺ Periodic Law: ccp-Li₃InCl₆ (In Z=49) vs ccp-Li₃ScCl₆ (Sc Z=21)';
    document.getElementById('labChart2Badge').textContent = 'E_a(Sc 0.469) > In (0.296) > Y (0.210 eV)';
    if (strains.length) {
      renderLineChart(c1, {
        series: [{ name: '300 K σ_Li (mS/cm · 8 Seeds × 1 ns)', color: '#0d9488', area: true, showDots: true, points: strains.map((s) => ({ x: s.linear_strain_pct, y: s.sigma_ne_ms_per_cm, label: `${s.linear_strain_pct > 0 ? '+' : ''}${s.linear_strain_pct}%: ${s.sigma_ne_ms_per_cm} mS/cm (β=${s.beta_diffusive})` })) }],
        xLabel: 'Isotropic Lattice Strain (%) · Optimal Peak at +2% Tensile Strain!',
        yLabel: '300 K σ_Li (mS/cm)',
      });
    }
    if (inT.length && scT.length) {
      const s2 = [
        { name: 'ccp-Li₃InCl₆ (In³⁺ 0.80 Å · Eₐ=0.296 eV)', color: '#0d9488', showDots: true, points: inT.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(Math.max(1e-9, t.d_li_cm2_s)) })).sort((a, b) => a.x - b.x) },
        { name: 'ccp-Li₃ScCl₆ (Sc³⁺ 0.745 Å · Eₐ=0.469 eV)', color: '#5856d6', dashed: true, showDots: true, points: scT.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(Math.max(1e-9, t.d_li_cm2_s)) })).sort((a, b) => a.x - b.x) },
      ];
      const allY = s2.flatMap((s) => s.points.map((p) => p.y));
      renderLineChart(c2, { series: s2, xLabel: '1000 / T (K⁻¹)', yLabel: 'ln(D_Li [cm²/s])', yMin: Math.min(...allY) - 0.5, yMax: Math.max(...allY) + 0.5 });
    }
  } else if (state.labScenario === 'li6ps5cl') {
    document.getElementById('labChart1Title').textContent = 'Li⁺ vs P-S-Cl Framework Mean Squared Displacement';
    document.getElementById('labChart2Title').textContent = 'Arrhenius Ion Transport · ln(D) vs 1000/T';
    const tR = state.labRightTemp || 600;
    const s1 = [];
    if (state.rightTraj) {
      s1.push({ name: `Li⁺ @ ${tR} K (${tR >= 500 ? 'Superionic' : 'Activated'})`, color: '#0d9488', area: true, points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Li[i] })) });
      s1.push({ name: `P-S-Cl Lattice @ ${tR} K (Crystalline)`, color: '#94a3b8', dashed: true, points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Framework[i] })) });
    }
    if (state.leftTraj) {
      s1.push({ name: 'Li⁺ @ 250 K (Winter)', color: '#0071e3', points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Li[i] })) });
    }
    renderLineChart(c1, { series: s1, xLabel: 'Time (ps)', yLabel: 'MSD (Å²)', cursorX: cursorT });

    const r2 = ascB?.li6ps5cl_discovery?.round2_autonomous_followup || [];
    const arr = ascB?.li6ps5cl_discovery?.arrhenius_300_700K || ascB?.li6ps5cl_discovery?.arrhenius || {};
    document.getElementById('labChart2Badge').textContent = Number.isFinite(arr.ea_ev)
      ? `300–700 K: Eₐ = ${arr.ea_ev.toFixed(3)} eV (R²=${(arr.r2 || 0).toFixed(3)})`
      : 'Arrhenius Fit';
    const pts = r2
      .filter((r) => r.d_li_cm2_s > 0)
      .map((r) => ({ x: 1000.0 / r.temperature_k, y: Math.log(r.d_li_cm2_s), label: `${r.temperature_k} K: D=${fmtSci(r.d_li_cm2_s)} cm²/s` }))
      .sort((a, b) => a.x - b.x);
    renderLineChart(c2, {
      series: [{ name: 'Measured ln(D_Li) (30 ps × 3 Seeds)', color: '#5856d6', showDots: true, points: pts }],
      xLabel: '1000 / T (K⁻¹)',
      yLabel: 'ln(D [cm²/s])',
      yMin: pts.length ? Math.min(...pts.map((p) => p.y)) - 0.6 : -16,
      yMax: pts.length ? Math.max(...pts.map((p) => p.y)) + 0.9 : -8,
    });

    const vhMap = ascB?.li6ps5cl_discovery?.van_hove_10ps || {};
    const vhEl = document.getElementById('vanHoveChart');
    if (vhEl && Object.keys(vhMap).length) {
      const vhSeries = [
        { key: '250K', name: '250 K (2.8% > 2.5Å)', color: '#0071e3' },
        { key: '500K', name: '500 K (16.1% > 2.5Å)', color: '#d97706' },
        { key: '600K', name: '600 K (34.3% > 2.5Å)', color: '#0d9488' },
        { key: '700K', name: '700 K (48.7% > 2.5Å)', color: '#e11d48' },
      ]
        .filter((s) => vhMap[s.key])
        .map((s) => ({ name: s.name, color: s.color, points: vhMap[s.key].r_a.map((r, i) => ({ x: r, y: vhMap[s.key].p_r[i] })) }));
      renderLineChart(vhEl, { series: vhSeries, xLabel: 'Li⁺ Displacement r (Å) over Δt = 10 ps', yLabel: 'P(r) (Å⁻¹)', cursorX: 2.5 });
    }
    const sixTbl = document.getElementById('sixTempTable');
    if (sixTbl && r2.length) {
      sixTbl.innerHTML = `
        <thead><tr><th style="padding:7px 6px;">T</th><th style="padding:7px 6px;">D_Li (cm²/s)</th><th style="padding:7px 6px;">Li MSD</th><th style="padding:7px 6px;">PSCl</th><th style="padding:7px 6px;">β</th><th style="padding:7px 6px;">Hops&gt;2.5Å</th></tr></thead>
        <tbody>
          ${r2.map((r) => `
            <tr style="font-size:11.5px;">
              <td class="mono" style="white-space:nowrap;padding:7px 6px;"><strong>${r.temperature_k} K</strong></td>
              <td class="mono" style="white-space:nowrap;padding:7px 6px;">${fmtSci(r.d_li_cm2_s)}</td>
              <td class="mono" style="white-space:nowrap;padding:7px 6px;color:var(--emerald);">${r.max_msd_li_a2} Å²</td>
              <td class="mono muted" style="white-space:nowrap;padding:7px 6px;">${r.max_msd_framework_a2} Å²</td>
              <td class="mono" style="white-space:nowrap;padding:7px 6px;">${r.beta ?? '--'}</td>
              <td class="mono" style="white-space:nowrap;padding:7px 6px;"><strong>${Number.isFinite(r.van_hove_frac_gt_2p5a) ? (r.van_hove_frac_gt_2p5a * 100).toFixed(1) + '%' : '--'}</strong></td>
            </tr>`).join('')}
        </tbody>
      `;
    }
  } else if (state.labScenario === 'wave10_latp_interface') {
    const w10 = state.bundle.nvidia_wave10_latp_interface;
    const sv = w10?.study_v_material_class9_latp;
    const sw = w10?.study_w_lgps_lyb_heterojunction_interface;
    document.getElementById('labChart1Title').textContent = 'Study V · Class #9 Commercial LATP Al³⁺ Interstitial Activation (+908.6% @ 800 K!)';
    document.getElementById('labChart2Title').textContent = 'Study W · 6-Elem LGPS|ccp-Li₃YBr₆ Interface: Cross-Boundary Li⁺ Percolation vs Interfacial Ceiling (≤480 K)';
    const scr = sv?.round1_al_doping_screen_800K || [];
    if (scr.length) {
      renderLineChart(c1, {
        series: [{ name: 'σ_Li @ 800 K (mS/cm · 10.1× Boost!)', color: '#0ea5e9', area: true, showDots: true, points: scr.map((r) => ({ x: r.x_al, y: r.sigma_ne_ms_per_cm, label: `${r.formula}: ${r.sigma_ne_ms_per_cm} mS/cm (FW=${r.max_fw_msd_a2} Å²)` })) }],
        xLabel: 'Al³⁺ Interstitial Doping Fraction x (Li₁₊ₓAlₓTi₂₋ₓ(PO₄)₃)',
        yLabel: 'σ_Li (mS/cm)',
      });
    }
    const r3T = sw?.round2_subdegradation_self_correction?.temperatures || [];
    if (r3T.length) {
      document.getElementById('labChart2Badge').textContent = 'Self-Corr #3 ≤480 K: 51.1% Li⁺ Crossed!';
      renderLineChart(c2, {
        series: [{ name: '% Mobile Li⁺ Crossed Solid-Solid Interface', color: '#5856d6', area: true, showDots: true, points: r3T.map((t) => ({ x: t.temperature_k, y: t.pct_li_crossed_interface, label: `${t.temperature_k} K: ${t.pct_li_crossed_interface}% crossed, σ=${t.sigma_ne_ms_per_cm} mS/cm` })) }],
        xLabel: 'Temperature (K · Certified Solid-State Ceiling ≤ 480 K / 207 °C)',
        yLabel: '% Li⁺ Crossed Interface',
      });
    }
  } else if (state.labScenario === 'wave89_qbc_poly_ap') {
    const w8 = state.bundle.nvidia_wave8_al_halide_br;
    const w9 = state.bundle.nvidia_wave9_polymorph_ap;
    const w7 = state.bundle.nvidia_wave7_halide_100ns;
    document.getElementById('labChart1Title').textContent = 'Study R · Sub-Second Closed-Loop QBC Active Learning vs Equal-Budget Random (0.43 s/gen!)';
    document.getElementById('labChart2Title').textContent = 'Study T · 2×2 Halide Polymorph Law: hcp (1D) vs ccp (3D Isotropic) Across Li₃YCl₆ & Li₃YBr₆';
    const gens = (w8?.study_r_subsecond_qbc_active_learning?.generations || []).filter((g) => g.data_fraction > 0);
    if (gens.length) {
      renderLineChart(c1, {
        series: [
          { name: 'QBC Active Learning Test F-RMSE (meV/Å)', color: '#0d9488', area: true, showDots: true, points: gens.map((g) => ({ x: Math.round(g.data_fraction * 100), y: g.qbc_test?.f_rmse_mev_per_a, label: `${Math.round(g.data_fraction * 100)}%: QBC ${g.qbc_test?.f_rmse_mev_per_a} meV/Å (${g.qbc_v19_train_wall_s}s)` })) },
          { name: 'Equal-Budget Random DFT Baseline (meV/Å)', color: '#e11d48', dashed: true, showDots: true, points: gens.map((g) => ({ x: Math.round(g.data_fraction * 100), y: g.random_test?.f_rmse_mev_per_a, label: `${Math.round(g.data_fraction * 100)}%: Rand ${g.random_test?.f_rmse_mev_per_a} meV/Å` })) },
        ],
        xLabel: 'Labeled DFT Pool Budget (%) · 50% QBC (79.93) Beats 100% Rand (82.69)!',
        yLabel: 'Held-Out Test F-RMSE (meV/Å)',
        yMin: 78,
        yMax: 85,
      });
    }
    const hcpCl = w7?.study_p_material_class7_halide_li3ycl6?.round2_winner_arrhenius?.temperatures || [];
    const hcpBr = w8?.study_s_halide_cl_br_anion_engineering?.round2_certified_arrhenius?.temperatures || [];
    const ccpCl = w9?.study_t_halide_polymorph_selection_2x2?.ccp_li3ycl6_arrhenius?.temperatures || [];
    const ccpBr = w9?.study_t_halide_polymorph_selection_2x2?.ccp_li3ybr6_arrhenius?.temperatures || [];
    const s2 = [];
    if (hcpCl.length) s2.push({ name: 'hcp-Li₃YCl₆ (1D 3.25× · Eₐ=0.210 eV)', color: '#e11d48', showDots: true, points: hcpCl.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (ccpCl.length) s2.push({ name: 'ccp-Li₃YCl₆ (3D 1.04× · Eₐ=0.249 eV)', color: '#0d9488', showDots: true, points: ccpCl.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (hcpBr.length) s2.push({ name: 'hcp-Li₃YBr₆ (1.74× · Eₐ=0.240 eV)', color: '#d97706', dashed: true, showDots: true, points: hcpBr.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (ccpBr.length) s2.push({ name: 'ccp-Li₃YBr₆ (3D 0.86× · Eₐ=0.298 eV)', color: '#5856d6', dashed: true, showDots: true, points: ccpBr.map((t) => ({ x: 1000 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (s2.length) {
      const allY = s2.flatMap((s) => s.points.map((p) => p.y));
      document.getElementById('labChart2Badge').textContent = 'hcp 1D → ccp 3D Isotropic!';
      renderLineChart(c2, { series: s2, xLabel: '1000 / T (K⁻¹)', yLabel: 'ln(D_Li [cm²/s])', yMin: Math.min(...allY) - 0.5, yMax: Math.max(...allY) + 0.5 });
    }
  } else if (state.labScenario === 'wave7_halide_100ns') {
    const w7 = state.bundle.nvidia_wave7_halide_100ns;
    const p = w7?.study_p_material_class7_halide_li3ycl6;
    const q = w7?.study_q_32p64ns_r32_winter_crossover_marathon;
    document.getElementById('labChart1Title').textContent = 'Class #7 Halide Li₃YCl₆: 1D→3D Anisotropy Collapse & Y³⁺ Anti-Site Disorder';
    document.getElementById('labChart2Title').textContent = '32.64 ns Single-Shot R=32 Winter Diffusive Onset: β(T) Crosses 0.75 at 275 K!';
    const r2T = p?.round2_winner_arrhenius?.temperatures || [];
    if (r2T.length) {
      renderLineChart(c1, {
        series: [
          { name: '1D c-Axis D_z (×10⁻⁶ cm²/s)', color: '#e11d48', showDots: true, points: r2T.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_z_cm2_s || 0) * 1e6 })) },
          { name: '3D Bulk D_Li (×10⁻⁶ cm²/s)', color: '#5856d6', showDots: true, points: r2T.map((t) => ({ x: t.temperature_k, y: (t.d_li_cm2_s || 0) * 1e6 })) },
          { name: 'ab-Plane D_xy (×10⁻⁶ cm²/s)', color: '#94a3b8', dashed: true, showDots: true, points: r2T.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_xy_cm2_s || 0) * 1e6 })) },
        ],
        xLabel: 'Temperature (K) · D_z/D_xy = 6.04× @ 400 K → 1.95× @ 800 K',
        yLabel: 'Diffusivity (×10⁻⁶ cm²/s)',
      });
    }
    const qT = q?.temperatures || [];
    if (qT.length) {
      document.getElementById('labChart2Badge').textContent = '275 K (+1.9 °C): β=0.764 ≥ 0.75!';
      renderLineChart(c2, {
        series: [
          { name: '1.0 ns Log-Log Slope β(T) (8 Seeds/T)', color: '#0d9488', area: true, showDots: true, points: qT.map((t) => ({ x: t.temperature_k, y: t.final_1ns_8seed?.beta_diffusive || 0, label: `${t.temperature_k} K: β=${t.final_1ns_8seed?.beta_diffusive}, σ=${t.final_1ns_8seed?.sigma_ne_ms_per_cm} mS/cm` })) },
          { name: 'Diffusive Threshold β = 0.75', color: '#e11d48', dashed: true, points: [{ x: 250, y: 0.75 }, { x: 350, y: 0.75 }] },
        ],
        xLabel: 'Temperature (K · 250 K = -23 °C → 350 K = +77 °C)',
        yLabel: 'Diffusive Exponent β',
        yMin: 0.55,
        yMax: 0.96,
      });
    }
  } else if (state.labScenario === 'wave6_na3ps4_gpucb') {
    const w6 = state.bundle.nvidia_wave6_na3ps4_gpucb;
    const w5 = state.bundle.nvidia_wave5_llzto_nasicon;
    document.getElementById('labChart1Title').textContent = 'Class #6 Cubic Na₃PS₄ Cl-Vacancy Activation (>3,620× Surge @ 600 K)';
    document.getElementById('labChart2Title').textContent = '2×2 Universal Ion×Anion Arrhenius: Sulfide Beats Oxide for BOTH Li⁺ & Na⁺!';
    const scr = w6?.study_n_material_class6_na3ps4_sulfide_sodium?.round1_cl_vacancy_screen_600K || [];
    if (scr.length) {
      renderLineChart(c1, {
        series: [{ name: 'σ_Na @ 600 K (mS/cm)', color: '#0d9488', area: true, showDots: true, points: scr.map((r) => ({ x: r.x_cl_actual, y: r.sigma_ne_ms_per_cm, label: `${r.formula}: ${r.sigma_ne_ms_per_cm} mS/cm` })) }],
        xLabel: 'Cl⁻ / Na-Vacancy Fraction x (Na₃₋ₓPS₄₋ₓClₓ)',
        yLabel: 'σ_Na (mS/cm)',
      });
    }
    const naS = w6?.study_n_material_class6_na3ps4_sulfide_sodium?.round2_winner_arrhenius?.temperatures || [];
    const liS = w6?.study_o_closed_loop_gp_ucb_2d_codoping?.champion_arrhenius_certification?.temperatures || [];
    const naO = w5?.study_m_material_class5_nasicon_sodium?.temperatures || [];
    const liO = w5?.study_l_autonomous_llzto_ta_doping?.round2_winner_arrhenius?.temperatures || [];
    const s2 = [];
    if (liS.length) s2.push({ name: 'Li₅PS₄Cl₂ Sulfide (Eₐ=0.130 eV)', color: '#0d9488', showDots: true, points: liS.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (naS.length) s2.push({ name: 'Na₂.₅PS₃.₅Cl₀.₅ Sulfide (Eₐ=0.145 eV)', color: '#0071e3', showDots: true, points: naS.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_na_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (naO.length) s2.push({ name: 'NASICON Na⁺ Oxide (Eₐ=0.181 eV)', color: '#9333ea', dashed: true, showDots: true, points: naO.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_na_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (liO.length) s2.push({ name: 'Ta-LLZTO Li⁺ Oxide (Eₐ=0.234 eV)', color: '#d97706', dashed: true, showDots: true, points: liO.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (s2.length) {
      const allY = s2.flatMap((s) => s.points.map((p) => p.y));
      document.getElementById('labChart2Badge').textContent = '2×2 Law: S²⁻ < O²⁻ for Li⁺ & Na⁺!';
      renderLineChart(c2, { series: s2, xLabel: '1000 / T (K⁻¹)', yLabel: 'ln(D [cm²/s])', yMin: Math.min(...allY) - 0.5, yMax: Math.max(...allY) + 0.5 });
    }
  } else if (state.labScenario === 'pro6000_ns') {
    const volc = state.bundle.nvidia_roomtemp_volcano;
    document.getElementById('labChart1Title').textContent = '1.0 ns Room-Temp 300 K (Diffusive) vs 1.0 ns Winter 250 K (Caged) Li⁺ MSD(t)';
    document.getElementById('labChart2Title').textContent = '7-Phase Cl / Br / I Halide Ionic-Radius Volcano Curve @ 600 K';
    const s1 = [];
    if (state.rightTraj?.msd_by_species?.Li) {
      s1.push({ name: 'Li⁺ @ 300 K (1.0 ns · Diffusive β=0.777)', color: '#0d9488', area: true, points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Li[i] })) });
    }
    if (state.leftTraj?.msd_by_species?.Li) {
      s1.push({ name: 'Li⁺ @ 250 K Winter (1.0 ns · Caged β=0.588)', color: '#0071e3', points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Li[i] })) });
      if (state.leftTraj.msd_by_species.Framework) {
        s1.push({ name: 'P-S-Cl Lattice (Zero-COM FW_MSD=0.32 Å²)', color: '#94a3b8', dashed: true, points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Framework[i] })) });
      }
    }
    renderLineChart(c1, { series: s1, xLabel: 'Time (ps)', yLabel: 'MSD (Å²)', cursorX: state.rightTraj?.times_ps?.[state.frameIdx] });

    const phases = (volc?.study_f_7phase_cl_br_i_volcano || []).filter((p) => p.halide_per_fu === 1.0);
    if (phases.length) {
      const pts600 = phases.map((p) => ({ x: p.mean_anion_radius_a, y: p.temperatures?.['600K']?.sigma_ne_ms_per_cm || 0, label: `${p.phase}: ${p.temperatures?.['600K']?.sigma_ne_ms_per_cm} mS/cm` })).sort((a, b) => a.x - b.x);
      const pts500 = phases.map((p) => ({ x: p.mean_anion_radius_a, y: p.temperatures?.['500K']?.sigma_ne_ms_per_cm || 0, label: `${p.phase}: ${p.temperatures?.['500K']?.sigma_ne_ms_per_cm} mS/cm` })).sort((a, b) => a.x - b.x);
      document.getElementById('labChart2Badge').textContent = 'Cl → Cl₀.₅Br₀.₅ → Br → Cl₀.₅I₀.₅ → I';
      renderLineChart(c2, { series: [{ name: '600 K σ (mS/cm)', color: '#0d9488', showDots: true, points: pts600 }, { name: '500 K σ (mS/cm)', color: '#5856d6', dashed: true, showDots: true, points: pts500 }], xLabel: 'Mean Anion Ionic Radius r (Å)', yLabel: 'σ_NE (mS/cm)' });
    } else {
      c2.innerHTML = '<div class="muted" style="padding:24px;">7-phase Cl/Br/I volcano sweep running on PRO 6000...</div>';
    }
  } else if (state.labScenario === 'nasicon_na') {
    const w5 = state.bundle.nvidia_wave5_llzto_nasicon;
    const llzo = state.bundle.nvidia_llzo_16ns?.study_i_material_class4_llzo_garnet;
    document.getElementById('labChart1Title').textContent = 'Autonomous Aliovalent Ta⁵⁺-Doping Volcano: Li₇₋ₓLa₃Zr₂₋ₓTaₓO₁₂ @ 800 K';
    document.getElementById('labChart2Title').textContent = 'Beyond-Lithium Arrhenius: NASICON Na⁺ vs Ta-LLZTO Li⁺ vs Undoped LLZO';
    const scr = w5?.study_l_autonomous_llzto_ta_doping?.round1_dopant_screen_800K || [];
    if (scr.length) {
      renderLineChart(c1, { series: [{ name: 'σ_NE @ 800 K (mS/cm)', color: '#4f46e5', area: true, showDots: true, points: scr.map((r) => ({ x: r.x_ta, y: r.sigma_ne_ms_per_cm, label: `${r.formula}: ${r.sigma_ne_ms_per_cm} mS/cm` })) }], xLabel: 'Ta⁵⁺ Dopant Fraction x (Li₇₋ₓLa₃Zr₂₋ₓTaₓO₁₂)', yLabel: 'σ_NE (mS/cm)' });
    } else {
      c1.innerHTML = '<div class="muted" style="padding:24px;">Wave 5 LLZTO Ta-doping volcano running on RTX PRO 6000...</div>';
    }
    const naRows = w5?.study_m_material_class5_nasicon_sodium?.temperatures || [];
    const lzRows = w5?.study_l_autonomous_llzto_ta_doping?.round2_winner_arrhenius?.temperatures || [];
    const uRows = llzo?.temperatures || [];
    const series2 = [];
    if (lzRows.length) series2.push({ name: `Ta-LLZTO Li⁺ (Eₐ=${w5.study_l_autonomous_llzto_ta_doping.round2_winner_arrhenius.arrhenius_3d?.ea_ev} eV)`, color: '#4f46e5', showDots: true, points: lzRows.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (naRows.length) series2.push({ name: `NASICON Na⁺ (Eₐ=${w5.study_m_material_class5_nasicon_sodium.arrhenius_3d?.ea_ev} eV)`, color: '#9333ea', showDots: true, points: naRows.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_na_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (uRows.length) series2.push({ name: `Undoped LLZO Li⁺ (Eₐ=${llzo.arrhenius_3d?.ea_ev} eV)`, color: '#94a3b8', dashed: true, showDots: true, points: uRows.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_li_cm2_s) })).sort((a, b) => a.x - b.x) });
    if (series2.length) {
      const allY = series2.flatMap((s) => s.points.map((p) => p.y));
      document.getElementById('labChart2Badge').textContent = 'Na⁺ NASICON + Ta-LLZTO (0 Recompile!)';
      renderLineChart(c2, { series: series2, xLabel: '1000 / T (K⁻¹)', yLabel: 'ln(D [cm²/s])', yMin: Math.min(...allY) - 0.5, yMax: Math.max(...allY) + 0.5 });
    }
  } else if (state.labScenario === 'llzo_garnet') {
    const llzo = state.bundle.nvidia_llzo_16ns?.study_i_material_class4_llzo_garnet;
    document.getElementById('labChart1Title').textContent = 'Cubic Garnet LLZO Li₇La₃Zr₂O₁₂: 3D Isotropic D_z ≈ D_xy (600–1,000 K · 5.40 ns R2)';
    document.getElementById('labChart2Title').textContent = 'LLZO R2 Arrhenius Fit · ln(D_Li) vs 1000/T (Zero-Shot Oxide Garnet)';
    const temps = llzo?.temperatures || [];
    if (temps.length) {
      renderLineChart(c1, {
        series: [
          { name: 'c-Axis D_z (×10⁻⁶ cm²/s)', color: '#0891b2', showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_z_cm2_s || 0) * 1e6 })) },
          { name: '3D Bulk D_Li (×10⁻⁶ cm²/s)', color: '#059669', showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.d_li_cm2_s || 0) * 1e6 })) },
          { name: 'ab-Plane D_xy (×10⁻⁶ cm²/s)', color: '#94a3b8', dashed: true, showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_xy_cm2_s || 0) * 1e6 })) },
        ],
        xLabel: 'Temperature (K)',
        yLabel: 'Diffusivity (×10⁻⁶ cm²/s)',
      });
      const pts = temps.map((t) => ({ x: 1000.0 / t.temperature_k, y: Math.log(t.d_li_cm2_s), label: `${t.temperature_k} K: σ=${t.sigma_ne_ms_per_cm} mS/cm` })).sort((a, b) => a.x - b.x);
      document.getElementById('labChart2Badge').textContent = `R2: Eₐ = ${llzo.arrhenius_3d?.ea_ev?.toFixed(3)} eV (R²=${llzo.arrhenius_3d?.r2?.toFixed(4)})`;
      renderLineChart(c2, { series: [{ name: 'LLZO R2 (250 ps × 4 Seeds · 6/6 Rubric PASS)', color: '#059669', showDots: true, points: pts }], xLabel: '1000 / T (K⁻¹)', yLabel: 'ln(D [cm²/s])', yMin: Math.min(...pts.map((p) => p.y)) - 0.5, yMax: Math.max(...pts.map((p) => p.y)) + 0.5 });
    }
  } else if (state.labScenario === 'lgps_he') {
    const lg = state.bundle.nvidia_material_class3_lgps;
    document.getElementById('labChart1Title').textContent = 'Tetragonal LGPS Li₁₀GeP₂S₁₂: 1D c-Axis D_z vs 2D ab-Plane D_xy (400–700 K)';
    document.getElementById('labChart2Title').textContent = 'Aliovalent Vacancy Doping Li₆₋ₓPS₅₋ₓCl₁₊ₓ Conductivity @ 600 K';
    const temps = lg?.study_g_material_class3_lgps?.temperatures || [];
    if (temps.length) {
      renderLineChart(c1, {
        series: [
          { name: '1D c-Axis D_z (×10⁻⁵ cm²/s)', color: '#0284c7', showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_z_cm2_s || 0) * 1e5 })) },
          { name: '3D Bulk D_Li (×10⁻⁵ cm²/s)', color: '#7c3aed', showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.d_li_3d_cm2_s || 0) * 1e5 })) },
          { name: '2D ab-Plane D_xy (×10⁻⁵ cm²/s)', color: '#94a3b8', dashed: true, showDots: true, points: temps.map((t) => ({ x: t.temperature_k, y: (t.anisotropy?.d_xy_cm2_s || 0) * 1e5 })) },
        ],
        xLabel: 'Temperature (K)',
        yLabel: 'Diffusivity (×10⁻⁵ cm²/s)',
      });
    }
    const vac = (lg?.study_h_vacancy_doping_and_high_entropy_600K || []).filter((p) => p.family === 'vacancy_doped_argyrodite');
    if (vac.length) {
      document.getElementById('labChart2Badge').textContent = 'x=0 → 1.0 (+57.8% σ, 0 recompile)';
      renderLineChart(c2, { series: [{ name: 'σ_NE @ 600 K (mS/cm)', color: '#0d9488', area: true, showDots: true, points: vac.map((p) => ({ x: p.x_extra_cl, y: p.sigma_ne_ms_per_cm })) }], xLabel: 'Extra Cl / Li-Vacancy Fraction x (Li₆₋ₓPS₅₋ₓCl₁₊ₓ)', yLabel: 'σ_NE (mS/cm)' });
    }
  } else {
    const agT = state.bundle.ascend_swarm_b?.agpd_composition_study?.temperature_k || 2000;
    document.getElementById('labChart1Title').textContent = `Liquid AgPd Self-Diffusion MSD(t) at ${agT} K`;
    document.getElementById('labChart2Title').textContent = 'Partial Radial Distribution Function g(r) (50% Ag / 50% Pd)';
    const s1 = [];
    if (state.rightTraj) {
      s1.push({ name: 'Ag MSD (75% Ag)', color: '#0071e3', area: true, points: state.rightTraj.times_ps.map((t, i) => ({ x: t, y: state.rightTraj.msd_by_species.Ag[i] })) });
    }
    if (state.leftTraj) {
      s1.push({ name: 'Ag MSD (25% Ag)', color: '#0d9488', points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Ag[i] })) });
      s1.push({ name: 'Pd MSD (25% Ag)', color: '#5856d6', dashed: true, points: state.leftTraj.times_ps.map((t, i) => ({ x: t, y: state.leftTraj.msd_by_species.Pd[i] })) });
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
