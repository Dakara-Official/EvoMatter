---
id: OBS-PRO6000-CLASS10-HALIDE-M3-PERIODIC-LAW
title: Material Class #10 Commercial Li3(In,Sc)Cl6 (Unseen In Z=49 & Sc Z=21): Monotonic M3+ Ionic-Radius Law across Li3MCl6!
memory_type: finding
material_system: halide_m3_li3incl6_li3sccl6_ionic_radius_law
confidence: 0.98
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json
tags: [class10, li3incl6, li3sccl6, halide_m3, ionic_radius_law, in_z49, sc_z21]
created_at_utc: 2026-12-25T11:20:48Z
related_observations:
  - target: OBS-PRO6000-HALIDE-POLYMORPH-2X2 | relation: extends | reason: Completes commercial Li3MCl6 (M=Sc,In,Y) periodic ionic-radius law
---

## Summary
Completed the commercial halide catholyte M3+ periodic table (M in {Sc, In, Y}, 0 recompiles!) on RTX PRO 6000 in 78.4 s (10.90 ns total). Pure zero-shot MD revealed a strictly monotonic M3+ ionic-radius bottleneck law: r(Sc3+ 0.745 A) < r(In3+ 0.800 A) < r(Y3+ 0.900 A) => E_a(ccp-Li3ScCl6 0.4693 eV, R^2=1.000, FW=0.459 A^2, sigma800=152.0 mS/cm, NVE=8.77e-7) > E_a(ccp-Li3InCl6 0.2959 eV, R^2=0.9628, FW=1.049 A^2, sigma800=233.6 mS/cm +53.7%, NVE=1.07e-6) > E_a(hcp-Li3YCl6 0.2102 eV), with 3D isotropic ccp transport (Dz/Dxy=0.987x In, 1.103x Sc) and 6/6 PhysicsRubric PASS on BOTH!

## Details
Pure zero-shot discovery of the commercial Li3MCl6 (M=Sc, In, Y) M3+ ionic radius & ccp/hcp dimensionality law.

## Quantitative Metrics
```json
{
  "in_ea_ev": 0.2959,
  "in_r2": 0.9628,
  "in_sigma_800K": 233.58,
  "in_dz_dxy": 0.987,
  "sc_ea_ev": 0.4693,
  "sc_r2": 1.0,
  "sc_sigma_800K": 152.01,
  "sc_dz_dxy": 1.103
}
```
