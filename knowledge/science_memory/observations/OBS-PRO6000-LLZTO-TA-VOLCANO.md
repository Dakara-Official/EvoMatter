---
id: OBS-PRO6000-LLZTO-TA-VOLCANO
title: Autonomous Aliovalent Ta5+ Dopant Discovery on Cubic Garnet LLZTO (Li6.25La3Zr1.25Ta0.75O12: +43.7% sigma @ 800 K, 450 mS/cm @ 1,000 K, E_a=0.234 eV, 6/6 PASS)
memory_type: finding
material_system: LLZTO_Li6.25La3Zr1.25Ta0.75O12_cubic_garnet_ia-3d
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave5_llzto_nasicon.json
tags: [llzto, ta_doping, aliovalent, oxide_garnet, volcano, zero_shot_118]
created_at_utc: 2026-12-25T05:40:04Z
related_observations:
  - target: OBS-PRO6000-LLZO-GARNET-R2 | relation: refines | reason: Aliovalent Ta5+ doping at x*=0.75 boosts LLZO conductivity +43.7% @ 800 K and lowers E_a 0.249 -> 0.234 eV.
---

## Summary
Autonomous 2-round Ta5+ aliovalent doping discovery on cubic garnet Li_{7-x}La3Zr_{2-x}Ta_xO12 (pure zero-shot Ta Z=73, 0 kernel recompilations on CUDA v14_batch_md): Round-1 5-stoichiometry screen (x=0, 0.25, 0.50, 0.75, 1.00 @ 800 K, 150 ps x 4 seeds) discovered volcano peak at x*=0.75 (Li6.25La3Zr1.25Ta0.75O12, sigma=306.2 mS/cm = +43.75% vs undoped 213.0 mS/cm, turning over at x=1.00 to 277.7 mS/cm). Round-2 Arrhenius certification (600-1,000 K x 4 seeds x 250 ps, NVE 2.66e-6 eV/atom/ps) lowered E_a 0.2487 -> 0.2341 eV (R^2=0.9933), nearly doubled 1,000 K conductivity to 450.3 mS/cm while keeping oxide framework ultra-stiff (FW_MSD <= 0.146 A^2, 6/6 Rubric PASS).

## Details
Zero-shot 118-element discovery of optimal Ta5+ vacancy concentration on cubic garnet LLZO in 99.8 s wall time on RTX PRO 6000.

## Quantitative Metrics
```json
{
  "selected_x_ta": 0.75,
  "sigma_800K_undoped": 213.03,
  "sigma_800K_winner": 306.22,
  "sigma_gain_pct_800K": 43.75,
  "sigma_1000K_winner": 450.27,
  "ea_ev": 0.2341,
  "arrhenius_r2": 0.9933,
  "nve_drift": 2.663e-06,
  "max_fw_msd_a2": 0.146
}
```
