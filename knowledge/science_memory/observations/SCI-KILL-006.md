---
id: SCI-KILL-006
title: Low-Melting Antiperovskite Ceiling Guard (Li3OCl melts at 900-1,000 K; never apply oxide-garnet 1,000 K sweep!)
memory_type: negative_lesson
material_system: antiperovskite_li3ocl_pm3m
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json
tags: [antiperovskite, li3ocl, melting, rubric_self_correction, negative_lesson]
created_at_utc: 2026-12-25T09:42:36Z
related_observations: []
---

## Summary
In Wave 9 Study U Round-2 (600-1,000 K), independent PhysicsRubricGrader REJECTED Li2.875OCl0.875 on P2_FRAMEWORK_INTEGRITY because the O2-/Cl- antiperovskite lattice melted at 900 K (FW=5.44 A^2) and 1,000 K (FW=20.05 A^2), inflating apparent E_a to 1.20 eV. Over-vacancy x=0.25 also melted at 800 K (FW=10.88 A^2). Always enforce sub-melting ceilings (<= 805 K) and FW_MSD < 2.5 A^2 for oxyhalide antiperovskites.

## Details
### Kill Guard SCI-KILL-006
- Refractory oxide garnets (LLZO/Ta-LLZTO) remain rigid up to 1,000 K (FW_MSD < 0.25 A^2), whereas low-melting oxyhalide antiperovskites (Li3OCl, exp. T_m ~ 555 K) melt above ~820 K in MD (`FW=5.44 A^2 @ 900 K`, `20.05 A^2 @ 1,000 K`).
- Enforcing sub-melting sweeps (`680-805 K`, 350 ps x 4 seeds) recovered true solid-state crystalline transport (`FW <= 1.628 A^2`, `6/6 PhysicsRubric PASS`).

## Quantitative Metrics
```json
{
  "r2_900K_fw_msd_a2": 5.444,
  "r2_1000K_fw_msd_a2": 20.052,
  "x025_800K_fw_msd_a2": 10.883,
  "safe_ceiling_k": 805
}
```
