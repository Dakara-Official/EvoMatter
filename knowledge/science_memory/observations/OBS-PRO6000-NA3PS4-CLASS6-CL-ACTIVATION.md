---
id: OBS-PRO6000-NA3PS4-CLASS6-CL-ACTIVATION
title: Material Class #6 (Sulfide Na+): Cubic I-43m Na3PS4 Cl-Vacancy Activation (>3,620x Boost to 362 mS/cm, E_a=0.145 eV, R^2=0.9912, 6/6 PASS)
memory_type: finding
material_system: Na3PS4_Cl_cubic_sulfide_sodium_i-43m
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave6_na3ps4_gpucb.json
tags: [na3ps4, sodium, sulfide, vacancy_activation, material_class_6, i-43m, zero_shot_118]
created_at_utc: 2026-12-25T08:13:48Z
related_observations:
  - target: OBS-PRO6000-NASICON-NA-CLASS5 | relation: extends | reason: Completes 2x2 Ion x Anion matrix: Sulfide Na+ (0.145 eV) beats Oxide NASICON Na+ (0.181 eV), mirroring Li+.
---

## Summary
Pure zero-shot 118-element DPA4C-Nano MD on Material Class #6 cubic I-43m Na_{3-x}PS_{4-x}Cl_x (432->405 atoms, 0 recompilations on CUDA v14_batch_md) reproduces textbook Chu et al. (Nature Comm 2016) vacancy activation: pristine Na3PS4 (100% filled 6b Na sites) is frozen (0.04 mS/cm, beta=-0.001, 0% hops), while charge-balanced Cl-/V_Na' doping surges conductivity monotonically (103.8 -> 202.2 -> 261.9 -> 362.0 mS/cm at x*=0.50 Na2.5PS3.5Cl0.5, >3,620x activation!). Round-2 Arrhenius (400-800 K x 4 seeds x 250 ps, NVE 6.58e-7 eV/atom/ps) certifies E_a(Na+)=0.1447 eV (R^2=0.9912), 3D cubic isotropy D_z/D_xy=0.968x, crystalline PS43- framework (FW_MSD<=0.345 A^2), and 6/6 PhysicsRubric PASS — completing the universal 2x2 Ion (Li+/Na+) x Anion (Sulfide/Oxide) law!

## Details
Completes the 2x2 Ion x Anion physics matrix pure zero-shot: soft S2- frameworks have lower E_a than stiff O2- frameworks for BOTH Li+ (0.130 vs 0.234 eV) and Na+ (0.145 vs 0.181 eV).

## Quantitative Metrics
```json
{
  "mobile_ion": "Na+",
  "anion_chemistry": "sulfide",
  "pristine_sigma_600K": 0.04,
  "winner_formula": "Na2.5PS3.5Cl0.5",
  "winner_sigma_600K": 362.04,
  "activation_factor_floor0p1": 3620.4,
  "nve_drift": 6.577e-07,
  "ea_ev": 0.1447,
  "arrhenius_r2": 0.9912,
  "mean_dz_dxy": 0.968,
  "max_fw_msd_a2": 0.345
}
```
