---
id: OBS-PRO6000-LI3OCL-CLASS8-ANTIPEROVSKITE
title: Material Class #8: Cubic Antiperovskite Li3OCl Schottky-Vacancy Activation (971x Boost) & R2->R3 Melting Self-Correction
memory_type: finding
material_system: antiperovskite_li3ocl_pm3m
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json
tags: [antiperovskite, li3ocl, class8, schottky, rubric_self_correction, pro6000]
created_at_utc: 2026-12-25T09:42:36Z
related_observations:
  - target: SCI-KILL-006 | relation: refines | reason: R2 melting caught by PhysicsRubric motivated R3 <=805K sub-melting self-correction
---

## Summary
Pure zero-shot 118-element DPA4C on 4x4x4 cubic Pm-3m Li3OCl (320 atoms, 0 recompiles) proved stoichiometric Li3OCl is vacancy-starved/frozen (0.03 mS/cm @ 800 K, beta=-0.008, hops=0%), rejected over-vacancy melted x=0.25 (FW=10.88 A^2), and selected crystalline winner Li2.875OCl0.875 (971x boost to 29.12 mS/cm). After PhysicsRubric caught melting at 900-1,000 K (SCI-KILL-006), Swarm B autonomously tightened Round-3 to 680-805 K (350 ps x 4 seeds = 7.45 ns), achieving 6/6 PhysicsRubric PASS (NVE 1.31e-6, FW<=1.628 A^2, 3D cubic D_z/D_xy=0.977x, E_a=0.571 eV).

## Details
Autonomous R1 Schottky screen -> R2 melting caught by PhysicsRubric -> R3 sub-melting self-correction 6/6 PASS.

## Quantitative Metrics
```json
{
  "stoich_sigma_800K": 0.03,
  "winner_sigma_800K": 29.12,
  "boost_x": 970.7,
  "r3_ea_ev": 0.5709,
  "r3_max_fw_a2": 1.628,
  "r3_dz_dxy": 0.977,
  "r3_nve": 1.31e-06
}
```
