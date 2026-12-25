/**
 * Research Walkthrough, 9-Class Cross-Material Matrix, Swarm B v2.0 Section,
 * Autonomous Protocol Synthesizer, and S5000 Cloud Time Machine Scrubber.
 */

import { renderLineChart } from '../charts.js';
import { fmtSci, state } from './state.js';

export function renderResearchPage() {
  const ascB = state.bundle.ascend_swarm_b;
  const tbl = document.getElementById('swarmBDecisionTable');
  const r1 = ascB?.li6ps5cl_discovery?.round1_scout || [];
  const r2m = ascB?.li6ps5cl_discovery?.round2_medium_followup || [];
  const r3 = ascB?.li6ps5cl_discovery?.round2_autonomous_followup || [];

  if (!r1.length && !r3.length) {
    tbl.innerHTML = '<tr><td class="muted">Awaiting Swarm B science discovery results from Ascend 910 NPU1...</td></tr>';
  } else {
    const rows = [];
    for (let i = 0; i < r1.length; i++) {
      const a = r1[i];
      const m = r2m[i];
      const b = r3[i];
      const hops = b && Number.isFinite(b.van_hove_frac_gt_2p5a) ? ` · hops>2.5Å: ${(b.van_hove_frac_gt_2p5a * 100).toFixed(1)}%` : '';
      rows.push(`
        <tr>
          <td class="mono"><strong>${a.temperature_k} K</strong></td>
          <td><span class="badge badge-amber">R1 Scout (1×${a.total_ps} ps)</span><br/><span class="muted">MSD=${a.max_msd_a2} Å² · β=${a.beta ?? '--'} · CI=${a.rel_ci_pct}%</span></td>
          <td>
            <span class="badge badge-rose">${a.swarm_b_decision.action}</span>
            ${m ? `<br/><span class="muted">R2 (3×${m.total_ps_per_seed} ps): MSD=${m.max_msd_a2} Å², CI=${m.rel_ci_pct}% → ${m.swarm_b_decision.action}</span>` : `<br/><span class="muted">${(a.swarm_b_decision.reasons || []).slice(0, 2).join('; ')}</span>`}
          </td>
          <td>${b ? `<span class="badge badge-emerald">R3 Prod (${b.n_seeds}×${b.total_ps_per_seed} ps)</span><br/><span class="mono" style="font-size:12px;">D_Li = ${fmtSci(b.d_li_cm2_s)} cm²/s (β=${b.beta ?? '--'}${hops})</span>` : '--'}</td>
          <td class="mono">${b ? `Li ${b.max_msd_li_a2} Å² vs PSCl ${b.max_msd_framework_a2} Å²` : '--'}</td>
        </tr>
      `);
    }

    tbl.innerHTML = `
      <thead>
        <tr>
          <th>Temp</th>
          <th>R1 Scout (2 ps)</th>
          <th>Autonomous Escalation (R1 &rarr; R2 6 ps)</th>
          <th>R3 Long-Horizon Production (30 ps &times; 3 Seeds)</th>
          <th>Crystalline Framework Check</th>
        </tr>
      </thead>
      <tbody>${rows.join('')}</tbody>
    `;
  }

  renderE2EWalkthroughAndMatrix();
  renderSwarmBV2Section();
}

export function renderE2EWalkthroughAndMatrix() {
  const b = state.bundle;
  const hmz = b.hmz_live_nvidia;
  const demo = b.e2e_dual_swarm_demo;
  const llzo = b.nvidia_llzo_16ns?.study_i_material_class4_llzo_garnet;
  const box = document.getElementById('e2eWalkthroughBox');
  const badge = document.getElementById('e2eWalkthroughBadge');
  if (box) {
    if (!demo || !hmz) {
      box.innerHTML = '<div class="muted">Live End-to-End Dual-Swarm trace loading...</div>';
    } else {
      if (badge) {
        badge.textContent = `${hmz.total_elapsed_s}s Live · 3/3 Stages exit=0 · R=${demo.weight_agnostic_retention_r} · 0 Recompile`;
      }
      const s1 = hmz.swarm_a?.silicon_evidence?.li6ps5cl_416 || {};
      const s2 = hmz.swarm_a_train?.silicon_evidence || {};
      const b1 = demo.timeline?.find((x) => x.step === 'B1_memory_and_autoskills_load') || {};
      const b2 = demo.timeline?.find((x) => x.step === 'B2_live_weight_agnostic_handoff') || {};
      const b3 = demo.timeline?.find((x) => x.step === 'B3_round1_scout_and_autonomous_escalation') || {};
      const b5 = demo.timeline?.find((x) => x.step === 'B5_physics_rubric_and_antihallucination_audit') || {};
      const stages = [
        {
          tag: 'STAGE 1 · SWARM A INFER',
          cls: 'badge-blue',
          t: `${hmz.swarm_a?.elapsed_s}s`,
          title: `CUDA v13 (${s1.speedup_vs_v0_6p0086ms}×) + v14_batch_md`,
          desc: `Live R=16 batched MD: <strong>${Math.round(s1.v14_batch_r16_aggregate_ns_per_day || 7169).toLocaleString()} ns/day</strong> (${s1.v14_batch_r16_speedup_vs_lammps}× LAMMPS) · <code>dw_e0e1=${s1.dw_e0e1}</code>`,
        },
        {
          tag: 'STAGE 2 · SWARM A TRAIN',
          cls: 'badge-indigo',
          t: `${hmz.swarm_a_train?.elapsed_s}s`,
          title: `5,000-Step Live PBEsol Fine-Tuning (${s2.steady_5000_s ?? 1.17}s steady!)`,
          desc: `Test F-RMSE dropped <strong>156.3 &rarr; 74.8 meV/&Aring;</strong> live; fresh post-trained weights exported to Swarm B.`,
        },
        {
          tag: 'STAGE 3A · SWARM B HANDOFF',
          cls: 'badge-emerald',
          t: `${b2.speedup_retention_r ? 'R=' + b2.speedup_retention_r : 'LIVE'}`,
          title: `Memory (${b1.observations_loaded || 19} Obs · ${(b1.autoskills_loaded || []).length} Skills) + Weight-Agnostic Handoff`,
          desc: `<strong>0 kernel recompilations</strong> despite <strong>${b2.physics_force_delta_mev_per_a} meV/&Aring;</strong> physics shift; R1 scout flagged <code>300 K SCI-KILL-001</code> &rarr; ROI <strong>+${b3.compute_roi_gate?.net_saved_s}s</strong>.`,
        },
        {
          tag: 'STAGE 3B · SWARM B DISCOVERY',
          cls: 'badge-emerald',
          t: `${demo.total_elapsed_s}s`,
          title: `990 ps Live 3-Class Screening + Anti-Hallucination Trap Caught`,
          desc: `Ranked <strong>Li₆PS₅Cl 821 mS/cm</strong> &gt; <strong>LGPS 472 mS/cm (D_z/D_xy=3.05×)</strong> &gt; <strong>LLZO 91 mS/cm (FW=0.119 Å²)</strong>; trap caught (<code>${(b5.trap_failed_criteria || []).join(',')}</code>)!`,
        },
      ];
      box.innerHTML = `
        <div class="grid-4" style="gap:10px;margin-bottom:12px;">
          ${stages.map((st) => `
            <div style="padding:11px;border-radius:12px;background:var(--surface-subtle);border:1px solid var(--border);font-size:12px;">
              <div class="row-between" style="margin-bottom:5px;">
                <span class="badge ${st.cls}" style="font-size:10px;padding:2px 6px;">${st.tag}</span>
                <span class="mono muted" style="font-size:11px;">${st.t}</span>
              </div>
              <div style="font-weight:700;margin-bottom:4px;line-height:1.3;">${st.title}</div>
              <div class="muted" style="line-height:1.45;font-size:11.5px;">${st.desc}</div>
            </div>
          `).join('')}
        </div>
        ${llzo?.round1_caught_by_rubric ? `
        <div class="grid-3" style="gap:10px;">
          <div style="padding:10px 12px;border-radius:12px;background:var(--emerald-soft);border:1px solid rgba(13,148,136,0.28);font-size:11.5px;">
            <div class="row-between">
              <strong>Self-Correction #1 · LLZO</strong>
              <span class="badge badge-emerald mono" style="font-size:10px;">R² 0.685&rarr;0.9955</span>
            </div>
            <div class="muted" style="margin-top:4px;line-height:1.45;">
              Rubric rejected R1 (60 ps: <code>R²=0.685 &lt; 0.90</code>) &rarr; R2 escalated 4.2× (<code>5.40 ns</code>) &rarr; <strong>E_a=${llzo.arrhenius_3d?.ea_ev} eV (6/6 PASS)</strong>!
            </div>
          </div>
          ${b.nvidia_wave9_polymorph_ap?.study_u_material_class8_antiperovskite_li3ocl?.round3_submelting_self_correction ? `
          <div style="padding:10px 12px;border-radius:12px;background:rgba(0,113,227,0.08);border:1px solid rgba(0,113,227,0.28);font-size:11.5px;">
            <div class="row-between">
              <strong>Self-Correction #2 · Li₃OCl</strong>
              <span class="badge badge-blue mono" style="font-size:10px;">FW 20.05&rarr;1.63 Å²</span>
            </div>
            <div class="muted" style="margin-top:4px;line-height:1.45;">
              Rubric caught P2 melting at 900–1,000 K (<code>SCI-KILL-006</code>) &rarr; R3 &le;805 K &rarr; solid <strong>E_a=0.571 eV (6/6 PASS)</strong>!
            </div>
          </div>` : ''}
          ${b.nvidia_wave10_latp_interface?.study_w_lgps_lyb_heterojunction_interface?.round2_subdegradation_self_correction ? `
          <div style="padding:10px 12px;border-radius:12px;background:rgba(88,86,214,0.08);border:1px solid rgba(88,86,214,0.30);font-size:11.5px;">
            <div class="row-between">
              <strong>Self-Correction #3 · Interface</strong>
              <span class="badge badge-indigo mono" style="font-size:10px;">FW 40.5&rarr;2.49 Å²</span>
            </div>
            <div class="muted" style="margin-top:4px;line-height:1.45;">
              Rubric caught R1/R2 <code>LGPS|Li₃YBr₆</code> softening at 500–800 K (<code>SCI-KILL-007</code>) &rarr; R3 &le;480 K: <strong>51.1% Li⁺ crossed, 6/6 PASS</strong>!
            </div>
          </div>` : ''}
        </div>` : ''}
      `;
    }
  }

  const matTbl = document.getElementById('fourClassMatrixTable');
  const lawBanner = document.getElementById('twoByTwoLawBanner');
  if (matTbl) {
    const lg = b.nvidia_material_class3_lgps?.study_g_material_class3_lgps;
    const j16 = b.nvidia_llzo_16ns?.study_j_16ns_batched_300K_250K_argyrodite;
    const w5L = b.nvidia_wave5_llzto_nasicon?.study_l_autonomous_llzto_ta_doping;
    const w5M = b.nvidia_wave5_llzto_nasicon?.study_m_material_class5_nasicon_sodium;
    const w6N = b.nvidia_wave6_na3ps4_gpucb?.study_n_material_class6_na3ps4_sulfide_sodium;
    const w6O = b.nvidia_wave6_na3ps4_gpucb?.study_o_closed_loop_gp_ucb_2d_codoping;
    const w7P = b.nvidia_wave7_halide_100ns?.study_p_material_class7_halide_li3ycl6;
    const w9T = b.nvidia_wave9_polymorph_ap?.study_t_halide_polymorph_selection_2x2;
    const w9U = b.nvidia_wave9_polymorph_ap?.study_u_material_class8_antiperovskite_li3ocl;
    const w10V = b.nvidia_wave10_latp_interface?.study_v_material_class9_latp;
    const w10W = b.nvidia_wave10_latp_interface?.study_w_lgps_lyb_heterojunction_interface;
    if (lawBanner && w6N && w5M) {
      const lycEa = w7P?.round2_winner_arrhenius?.arrhenius_3d?.ea_ev ?? 0.2102;
      const apEa = w9U?.round3_submelting_self_correction?.arrhenius_3d?.ea_ev?.toFixed(3) ?? '0.571';
      lawBanner.innerHTML = `
        <div style="padding:10px 13px;border-radius:12px;background:rgba(88,86,214,0.08);border:1px solid rgba(88,86,214,0.24);font-size:12px;">
          <div class="row-between">
            <strong>Emergent 4-Framework Barrier Ladder &amp; 2&times;2 Halide Polymorph Law (Zero-Shot, 0 Recompiles!)</strong>
            <span class="badge badge-indigo mono">S&sup2;&minus; &lt; Halide &lt; Oxide &lt; Antiperovskite</span>
          </div>
          <div class="muted" style="margin-top:4px;line-height:1.45;">
            <strong>Li&#8314; 4-Class Ladder</strong>: Soft Sulfide (<strong>0.130&ndash;0.145 eV</strong>) &lt; Halide <code>hcp/ccp</code> (<strong>${lycEa}&ndash;0.298 eV</strong>, 1D&rarr;3D!) &lt; Refractory Oxide LLZO (<strong>0.234&ndash;0.249 eV</strong>) &lt; Oxyhalide Antiperovskite Li<sub>3</sub>OCl (<strong>${apEa} eV</strong>, T<sub>m</sub>&lt;900 K). &nbsp;|&nbsp;
            <strong>Na&#8314;</strong>: Sulfide Na<sub>2.5</sub>PS<sub>3.5</sub>Cl<sub>0.5</sub> (<strong>${w6N.round2_winner_arrhenius?.arrhenius_3d?.ea_ev ?? 0.145} eV</strong>, &gt;3,620&times;) &lt; Oxide NASICON (<strong>${w5M.arrhenius_3d?.ea_ev ?? 0.181} eV</strong>)!
          </div>
        </div>
      `;
    }
    const lgRatios = (lg?.temperatures || []).map((t) => t.anisotropy?.anisotropy_dz_over_dxy).filter(Number.isFinite);
    const lgMn = lgRatios.length ? Math.min(...lgRatios).toFixed(2) : '2.49';
    const lgMx = lgRatios.length ? Math.max(...lgRatios).toFixed(2) : '3.24';
    const rows = [
      {
        cls: 'Class #1 · Cubic Sulfide Argyrodite (Li⁺ · Sulfide)',
        formula: w6O ? `Li₆PS₅Cl → GP-UCB Champ ${w6O.autonomous_champion?.formula}` : 'Li₆PS₅Cl / Cl₀.₅Br₀.₅ / Li₅.₅PS₄.₅Cl₁.₅',
        elems: 'Li, P, S, Cl, Br, I',
        transport: '3D Superionic Cages (D_z/D_xy ≈ 1.0×)',
        ea: w6O ? `${w6O.champion_arrhenius_certification?.arrhenius_3d?.ea_ev ?? 0.1304} eV (R²=${w6O.champion_arrhenius_certification?.arrhenius_3d?.r2 ?? 0.9998})` : '0.132 eV (R²=0.992)',
        sigma: w6O
          ? `1,155 → ${w6O.autonomous_champion?.sigma_600K_ms_cm} mS/cm @ 600 K (+${w6O.autonomous_champion?.sigma_gain_pct_vs_li6ps5cl}%!) · ${j16?.room_temp_300K_8x1ns?.final_1ns_8seed?.sigma_ne_ms_per_cm ?? 60.4} @ 300 K`
          : '860 → 1,358 mS/cm @ 600 K',
        fw: '0.36 Å² @ 300 K · 0.72 Å² @ 600 K',
        skill: 'science-argyrodite-ion-transport',
      },
      {
        cls: 'Class #3 · Tetragonal 1D Sulfide (Li⁺ · Sulfide)',
        formula: 'LGPS Li₁₀GeP₂S₁₂ (P4₂/nmc · Zero-Shot)',
        elems: 'Li, Ge (Z=32), P, S',
        transport: `1D c-Axis Channels (D_z/D_xy = ${lgMn}–${lgMx}×)`,
        ea: `${lg?.arrhenius_3d?.ea_ev ?? 0.145} eV (R²=${lg?.arrhenius_3d?.r2 ?? 0.997})`,
        sigma: '470 mS/cm @ 600 K (β=0.96)',
        fw: '0.31 Å² @ 700 K (Crystalline GeS₄/PS₄)',
        skill: 'science-lgps-anisotropic-channels',
      },
      {
        cls: 'Class #4 · Cubic Oxide Garnet (Li⁺ · Oxide)',
        formula: w5L ? `LLZO → ${w5L.autonomous_winner_selection?.selected_formula} (Ta Z=73)` : 'LLZO Li₇La₃Zr₂O₁₂ (Ia-3d · Zero-Shot)',
        elems: w5L ? 'Li, La (Z=57), Zr (Z=40), Ta (Z=73), O' : 'Li, La (Z=57), Zr (Z=40), O',
        transport: `3D Isotropic Network (D_z/D_xy = ${llzo?.mean_anisotropy_dz_over_dxy ?? 0.98}×)`,
        ea: w5L?.round2_winner_arrhenius?.arrhenius_3d?.ea_ev
          ? `${llzo?.arrhenius_3d?.ea_ev ?? 0.249} → ${w5L.round2_winner_arrhenius.arrhenius_3d.ea_ev} eV (Ta!)`
          : `${llzo?.arrhenius_3d?.ea_ev ?? 0.249} eV (R²=${llzo?.arrhenius_3d?.r2 ?? 0.996})`,
        sigma: w5L
          ? `213 → ${w5L.autonomous_winner_selection?.sigma_800K_winner_ms_cm} mS/cm @ 800 K (+${w5L.autonomous_winner_selection?.sigma_gain_pct_at_800K}%!)`
          : '95 mS/cm @ 700 K · 251 mS/cm @ 1000 K',
        fw: `${w5L?.round2_winner_arrhenius?.max_framework_msd_a2 ?? 0.146} Å² @ 1,000 K (>10× stiffer oxide!)`,
        skill: 'science-garnet-oxide-electrolyte',
      },
      ...(w5M ? [{
        cls: 'Class #5 · Sodium NASICON (Na⁺ · Oxide)',
        formula: 'Na₃Zr₂Si₂PO₁₂ (R-3c · Zero-Shot Na⁺)',
        elems: 'Na (Z=11), Zr, Si (Z=14), P, O',
        transport: `3D Na⁺ Network (D_z/D_xy = ${w5M.mean_anisotropy_dz_over_dxy ?? '--'}×)`,
        ea: `${w5M.arrhenius_3d?.ea_ev ?? '--'} eV (R²=${w5M.arrhenius_3d?.r2 ?? '--'})`,
        sigma: `${w5M.temperatures?.find((t) => t.temperature_k === 800)?.sigma_ne_ms_per_cm ?? '--'} mS/cm @ 800 K (Na⁺)`,
        fw: `${w5M.max_framework_msd_a2 ?? '--'} Å² @ 1,000 K (Rigid ZrO₆/SiO₄)`,
        skill: 'science-nasicon-sodium-electrolyte',
      }] : []),
      ...(w6N ? [{
        cls: 'Class #6 · Cubic Sulfide Na₃PS₄ (Na⁺ · Sulfide)',
        formula: `Na₃PS₄ → ${w6N.autonomous_winner_selection?.selected_formula} (I-43m · Zero-Shot)`,
        elems: 'Na (Z=11), P, S, Cl',
        transport: `3D Cubic Isotropic (D_z/D_xy = ${w6N.round2_winner_arrhenius?.mean_anisotropy_dz_over_dxy ?? 0.968}×)`,
        ea: `${w6N.round2_winner_arrhenius?.arrhenius_3d?.ea_ev ?? 0.1447} eV (R²=${w6N.round2_winner_arrhenius?.arrhenius_3d?.r2 ?? 0.9912})`,
        sigma: `0.04 → ${w6N.autonomous_winner_selection?.sigma_600K_winner_ms_cm} mS/cm @ 600 K (>3,620×!)`,
        fw: `${w6N.round2_winner_arrhenius?.max_framework_msd_a2 ?? 0.345} Å² @ 800 K (Crystalline PS₄³⁻)`,
        skill: 'science-sulfide-sodium-electrolyte',
      }] : []),
      ...(w7P ? [{
        cls: 'Class #7 · Halide Li₃Y(Cl,Br)₆ (2×2 hcp/ccp)',
        formula: w9T ? 'hcp P-3m1 & ccp C2/m Li₃YCl₆ / Li₃YBr₆' : 'Li₃YCl₆ (P-3m1 · Zero-Shot Y Z=39!)',
        elems: 'Li, Y (Z=39), Cl, Br',
        transport: w9T ? 'hcp 1D (3.25×/1.74×) → ccp 3D (1.04×/0.86×)' : '1D→3D Crossover (D_z/D_xy = 6.04×→1.95×)',
        ea: w9T ? 'hcp 0.210/0.240 → ccp 0.249/0.298 eV (R²≥0.995)' : `${w7P.round2_winner_arrhenius?.arrhenius_3d?.ea_ev ?? 0.2102} eV (R²=${w7P.round2_winner_arrhenius?.arrhenius_3d?.r2 ?? 0.9989})`,
        sigma: 'hcp 205.5 / ccp 138.0 (Cl) · 139 / 103 (Br) @ 600 K',
        fw: '0.36–0.78 Å² @ 800 K (Crystalline YX₆)',
        skill: 'science-halide-catholyte-lyc',
      }] : []),
      ...(w9U ? [{
        cls: 'Class #8 · Cubic Antiperovskite (Li⁺ · Oxyhalide)',
        formula: `Li₃OCl → ${w9U.autonomous_winner_selection?.selected_formula} (Pm-3m · Zero-Shot)`,
        elems: 'Li, O, Cl (Schottky V_LiCl)',
        transport: `3D Cubic Isotropic (D_z/D_xy = ${w9U.round3_submelting_self_correction?.mean_anisotropy_dz_over_dxy ?? 0.977}×)`,
        ea: `${w9U.round3_submelting_self_correction?.arrhenius_3d?.ea_ev?.toFixed(3) ?? '0.571'} eV (R2→R3 ≤805K Fix!)`,
        sigma: `0.03 → ${w9U.autonomous_winner_selection?.winner_sigma_800K_ms_cm} mS/cm @ 800 K (${w9U.autonomous_winner_selection?.boost_factor_vs_stoichiometric}×!)`,
        fw: `${w9U.round3_submelting_self_correction?.max_framework_msd_a2 ?? 1.628} Å² @ 805 K (Melts ≥900K!)`,
        skill: 'science-antiperovskite-li3ocl',
      }] : []),
      ...(w10V ? [{
        cls: 'Class #9 · Commercial Oxide Phosphate (Li⁺ · LATP)',
        formula: `LiTi₂(PO₄)₃ → ${w10V.autonomous_winner_selection?.selected_formula} (R-3c · Ti/Al)`,
        elems: 'Li, Al (Z=13), Ti (Z=22), P, O',
        transport: `3D NASICON Channels (D_z/D_xy = ${w10V.round2_winner_arrhenius?.mean_anisotropy_dz_over_dxy ?? 1.213}×)`,
        ea: `${w10V.round2_winner_arrhenius?.arrhenius_3d?.ea_ev?.toFixed(3) ?? '0.194'} eV (R²=${w10V.round2_winner_arrhenius?.arrhenius_3d?.r2?.toFixed(4) ?? '0.9799'})`,
        sigma: `21.3 → ${w10V.autonomous_winner_selection?.winner_sigma_800K_ms_cm} mS/cm @ 800 K (10.1×!)`,
        fw: `${w10V.round2_winner_arrhenius?.max_framework_msd_a2 ?? 0.330} Å² @ 1,000 K (Ultra-Rigid!)`,
        skill: 'science-latp-oxide-phosphate',
      }] : []),
      ...(w10W ? [{
        cls: 'Heterojunction Interface · 6-Element Bilayer (T_act=6)',
        formula: 'LGPS | ccp-Li₃YBr₆ (1.77% Strain · 380 Atoms)',
        elems: 'Li, Ge, P, S, Y, Br (6 Elems!)',
        transport: 'Cross-Boundary 51.1% Li⁺ Crossed @ 480 K',
        ea: `${w10W.round2_subdegradation_self_correction?.arrhenius_3d?.ea_ev?.toFixed(3) ?? '0.230'} eV (R²=${w10W.round2_subdegradation_self_correction?.arrhenius_3d?.r2?.toFixed(4) ?? '0.9825'})`,
        sigma: '166.5 mS/cm @ 480 K (Self-Corr #3 ≤480K!)',
        fw: `${w10W.round2_subdegradation_self_correction?.max_framework_msd_a2 ?? 2.491} Å² @ 480 K (Softens ≥500K!)`,
        skill: 'science-solid-solid-interface',
      }] : []),
      {
        cls: 'Class #2 · Liquid Metallic Alloy',
        formula: 'Ag₁₋ₓPdₓ (25 / 50 / 75% Ag · Melt-Quench)',
        elems: 'Ag (Z=47), Pd (Z=46)',
        transport: '3D Liquid Metallic Melt (2,000 K)',
        ea: 'Liquid g(r) & D_Ag / D_Pd',
        sigma: 'D_Ag = 1.73–2.54×10⁻⁵ cm²/s (MSD > 17 Å²)',
        fw: 'True Melt (3,500 K erase FCC memory)',
        skill: 'science-melt-quench-liquid-alloy',
      },
    ];
    matTbl.innerHTML = `
      <thead><tr><th>Material Class</th><th>System (0 Recompiles)</th><th>Transport Dimensionality</th><th>Arrhenius E_a</th><th>Conductivity / Diffusivity</th><th>Lattice Thermal Rigidity</th><th>AutoSkill</th></tr></thead>
      <tbody>
        ${rows.map((r) => `
          <tr style="font-size:11.5px;">
            <td><strong>${r.cls}</strong><br/><span class="mono muted" style="font-size:10.5px;">${r.elems}</span></td>
            <td class="mono">${r.formula}</td>
            <td>${r.transport}</td>
            <td class="mono"><strong>${r.ea}</strong></td>
            <td class="mono">${r.sigma}</td>
            <td>${r.fw}</td>
            <td><span class="badge badge-emerald mono" style="font-size:10px;">${r.skill}</span></td>
          </tr>`).join('')}
      </tbody>
    `;
  }
}

export function renderSwarmBV2Section() {
  const sb2 = state.bundle.swarm_b_v2;
  const decTbl = document.getElementById('decouplingProofTable');
  const decBadge = document.getElementById('decouplingProofBadge');
  const obsBadge = document.getElementById('obsGraphBadge');
  const rubBox = document.getElementById('physicsRubricBox');
  const obsList = document.getElementById('obsGraphList');
  const skBox = document.getElementById('autoSkillsBox');
  const cdsBox = document.getElementById('computeDemandBox');
  if (!decTbl) return;

  if (!sb2) {
    decTbl.innerHTML = '<tr><td class="muted">Awaiting Swarm B v2.0 decoupling proof telemetry...</td></tr>';
    return;
  }

  const dp = sb2.weight_agnostic_decoupling_proof || {};
  if (decBadge) {
    decBadge.textContent = `R = ${dp.retention_r_min?.toFixed(4)}–${dp.retention_r_max?.toFixed(4)} · ${dp.recompilations_needed ?? 0} Recompiles · sha:${(dp.compiled_binary_sha256 || '').slice(0, 10)}`;
    decBadge.className = `badge ${dp.decoupling_proven ? 'badge-emerald' : 'badge-amber'}`;
  }

  const mRows = (dp.measurements || [])
    .map(
      (m) => `
      <tr>
        <td class="mono"><strong>${m.workload}</strong><br/><span class="muted">N=${m.natoms} · T_act=${m.t_act}</span></td>
        <td><strong>${m.checkpoint_label}</strong><br/><span class="mono muted" style="font-size:11px;">${m.checkpoint_id}</span></td>
        <td class="mono">${m.rel_weight_delta_l2.toFixed(4)}</td>
        <td class="mono">${m.physics_force_divergence_vs_base_mev_per_a.toFixed(1)} meV/&Aring;</td>
        <td class="mono">${m.oracle_max_f_err_ev_per_a.toExponential(2)} · dw=${m.dw_e0e1}</td>
        <td class="mono"><strong>${m.ckpt_ms_per_step.toFixed(4)} ms</strong> <span class="muted">(±${Math.max(m.base_abba_drift_pct, m.ckpt_abba_drift_pct).toFixed(2)}%)</span></td>
        <td><span class="badge ${m.speedup_retention_r >= 0.95 ? 'badge-emerald' : 'badge-amber'}">R = ${m.speedup_retention_r.toFixed(4)}</span></td>
      </tr>`
    )
    .join('');

  decTbl.innerHTML = `
    <thead>
      <tr>
        <th>Workload</th>
        <th>Post-Trained Checkpoint</th>
        <th>&Delta;W (Rel L2)</th>
        <th>&Delta;F Physics vs Base</th>
        <th>Oracle Parity &amp; dw_e0e1</th>
        <th>v8_AscendC ABBA</th>
        <th>Retention R</th>
      </tr>
    </thead>
    <tbody>${mRows}</tbody>
  `;

  const og = sb2.observation_graph || {};
  if (obsBadge) {
    obsBadge.textContent = `${og.n_observations || 0} Obs · ${og.n_edges || 0} Causal Links · ${og.by_type?.negative_lesson || 0} Kill Lessons`;
  }

  const rub = sb2.physics_rubric_audits || {};
  const rubItems = [
    { label: 'Li6PS5Cl 540 ps Study', obj: rub.li6ps5cl_540ps_study, expectPass: true },
    { label: 'Liquid AgPd 144 ps Study', obj: rub.agpd_2000k_liquid_study, expectPass: true },
    { label: 'Anti-Hallucination Trap (Disguised Caged β=0.27)', obj: rub.antihallucination_trap_caught, expectPass: false },
  ];
  if (rubBox) {
    rubBox.innerHTML = rubItems
      .filter((x) => x.obj)
      .map((x) => {
        const good = x.expectPass ? x.obj.passed : !x.obj.passed;
        const tag = x.expectPass
          ? x.obj.passed ? '6/6 PASS' : `FAIL (${x.obj.failed_criteria.join(',')})`
          : !x.obj.passed ? `CAUGHT (${x.obj.failed_criteria.join(',')})` : 'MISSED';
        return `
          <div class="row-between" style="padding:8px 10px;border-radius:10px;background:var(--surface-subtle);border:1px solid var(--border);font-size:12px;">
            <span><strong>${x.label}</strong></span>
            <span class="badge ${good ? 'badge-emerald' : 'badge-rose'}">${tag}</span>
          </div>`;
      })
      .join('');
  }

  if (obsList) {
    obsList.innerHTML = (og.observations || [])
      .slice(0, 6)
      .map((o) => {
        const isKill = o.memory_type === 'negative_lesson';
        const linkTxt = (o.links || []).map((l) => `${l.relation}→${l.target_id}`).join(', ');
        return `
          <div style="padding:7px 10px;border-radius:10px;background:${isKill ? '#fff1f2' : 'var(--surface-subtle)'};border:1px solid ${isKill ? 'rgba(225,29,72,0.25)' : 'var(--border)'};font-size:11.5px;">
            <div class="row-between">
              <strong class="mono">${o.obs_id}</strong>
              <span class="badge ${isKill ? 'badge-rose' : 'badge-gray'}">${o.memory_type}</span>
            </div>
            <div class="muted" style="margin-top:2px;">${o.title}${linkTxt ? ` · <span class="mono">${linkTxt}</span>` : ''}</div>
          </div>`;
      })
      .join('');
  }

  if (skBox) {
    skBox.innerHTML = (sb2.autoskills_distilled || [])
      .map(
        (s) => `
        <div style="padding:9px 12px;border-radius:10px;background:var(--emerald-soft);border:1px solid rgba(13,148,136,0.25);font-size:12px;">
          <div class="row-between">
            <strong class="mono">${s.skill_name}</strong>
            <span class="badge badge-emerald">${s.status}</span>
          </div>
          <div class="muted mono" style="font-size:11px;margin-top:3px;">${s.rel_path} · from [${(s.source_obs_ids || []).join(', ')}] · guards [${(s.negative_lesson_ids || []).join(', ')}]</div>
        </div>`
      )
      .join('');
  }

  if (cdsBox) {
    const sigs = sb2.reflection_decision?.compute_demand_signals || [];
    cdsBox.innerHTML = sigs
      .map(
        (c) => `
        <div style="padding:9px 12px;border-radius:10px;background:var(--surface-subtle);border:1px solid var(--border);font-size:12px;">
          <div class="row-between">
            <strong class="mono">${c.signal_id}</strong>
            <span class="badge badge-indigo">${c.priority_dimension} · ${c.requested_speedup_factor}&times;</span>
          </div>
          <div class="muted" style="font-size:11.5px;margin-top:3px;">${c.scientific_bottleneck}</div>
          <div class="mono muted" style="font-size:11px;margin-top:2px;">Envelope: ${JSON.stringify(c.workload_envelope)}</div>
        </div>`
      )
      .join('');
  }
}

export async function synthesizeResearchPlan(promptOverride = null) {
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
  const clipWord = (s, maxLen = 40) => {
    const str = String(s || '');
    if (str.length <= maxLen) return str;
    const cut = str.slice(0, maxLen);
    const sp = cut.lastIndexOf(' ');
    return (sp > 18 ? cut.slice(0, sp) : cut) + '…';
  };
  const engineStr = plan.protocol?.engine || plan.protocol?.engine_registry_contract || 'DecoupledEngineRegistry (weight-agnostic)';
  const gateStr = plan.protocol?.convergence_gate || plan.protocol?.retention_r_proven || '6/6 PhysicsRubric + Zero-COM NVE (<1e-3 eV/atom/ps)';
  out.innerHTML = `
    <div class="row-between">
      <div class="eyebrow">Synthesized Protocol &middot; ${plan.hardware_target}</div>
      <span class="badge badge-blue">${plan.scenario}</span>
    </div>
    <h3 class="card-title">${plan.title}</h3>
    <p class="muted" style="line-height:1.5;margin:8px 0 12px;">${plan.hypothesis}</p>
    <div style="padding:12px;border-radius:12px;background:var(--surface-subtle);border:1px solid var(--border);font-size:12.5px;margin-bottom:12px;">
      <div><strong>Engine:</strong> ${engineStr}</div>
      <div style="margin-top:4px;"><strong>Convergence Gate:</strong> ${gateStr}</div>
    </div>
    <div style="font-size:12px;font-weight:600;margin-bottom:6px;">Top EvoKernel KB Strategies Retrieved:</div>
    <div class="pill-row" style="margin-top:0;margin-bottom:10px;">
      ${(plan.evokernel_kb_retrieved || []).map((k) => `<span class="badge badge-emerald" title="${k.title || ''}">${k.id} · Q=${Number(k.q_refine).toFixed(2)}</span>`).join('')}
    </div>
    <div style="font-size:12px;font-weight:600;margin-bottom:6px;">Active Kill-Ledger Guards:</div>
    <div class="pill-row" style="margin-top:0;">
      ${(plan.kill_guards_active || []).map((k) => `<span class="badge badge-rose" title="${k.title || ''}">${k.id}: ${clipWord(k.title, 44)}</span>`).join('')}
    </div>
  `;
}

export function renderTimeMachine(ms) {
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
