---
id: OBS-PRO6000-LI3YCL6-CLASS7-HALIDE-1D3D
title: Material Class #7 Halide Catholyte Li3YCl6 (P-3m1): Pure Zero-Shot Y (Z=39) 1D->3D Crossover & Tri-Anion Barrier Ladder
memory_type: finding
material_system: Li3YCl6_halide_catholyte
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json
tags: [li3ycl6, halide, catholyte, p-3m1, yttrium, anisotropy, tri_anion_ladder, class7]
created_at_utc: 2026-12-25T08:51:26Z
related_observations:
  - target: OBS-PRO6000-NA3PS4-CLASS6-CL-ACTIVATION | relation: supports | reason: Completes Tri-Anion Battery Barrier Ladder (Sulfide < Halide < Oxide) across 7 Material Classes
---

## Summary
Zero-shot 118-element DPA4C on exact trigonal P-3m1 Li3YCl6 (360 atoms, 0 recompiles, Y Z=39 = 16th element) discovers textbook 1D c-axis octahedral channel conduction (D_z/D_xy = 6.04x @ 400 K -> 1.95x @ 800 K) that collapses to 3D (1.06x) and drops sigma 190.6 -> 70.4-98.1 mS/cm under Y3+ anti-site channel blocking. R2 Arrhenius (400-800 K x 4 seeds x 250 ps): E_a = 0.2102 eV (R^2 = 0.9989), NVE = 5.74e-7 eV/at/ps, FW <= 0.360 A^2, 6/6 PhysicsRubric PASS — completing the Tri-Anion Barrier Ladder: Sulfide (0.130-0.145 eV) < Halide (0.210 eV) < Oxide (0.234-0.249 eV)!

## Details
RTX PRO 6000 CUDA v14_batch_md Wave 7 Study P (8.65 ns) + Live Huawei Ascend 910B4 Pure-ACL (1.103 ms, FD 1.61e-8, 1,000-step NVE drift 1.57e-4 eV/at/ps).

## Quantitative Metrics
```json
{}
```
