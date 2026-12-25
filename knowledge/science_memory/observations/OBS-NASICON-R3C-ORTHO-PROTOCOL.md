---
id: OBS-NASICON-R3C-ORTHO-PROTOCOL
title: Exact Rhombohedral R-3c -> Orthorhombic C-Cell Supercell Protocol for Zero-Shot Sodium NASICON MD
memory_type: protocol
material_system: NASICON_Na3Zr2Si2PO12_sodium_r-3c
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave5_llzto_nasicon.json
tags: [nasicon, protocol, r-3c, orthorhombic_c_cell, sodium]
created_at_utc: 2026-12-25T05:40:04Z
related_observations:
  - target: OBS-PRO6000-NASICON-NA-CLASS5 | relation: supports | reason: Exact R-3c -> orthorhombic C-cell unlocked 5.4 ns zero-shot Na+ Arrhenius certification (R^2=0.9818, 6/6 PASS).
---

## Summary
Generate Boilot 1988 R-3c (No. 167, 36 symmetry ops) hexagonal Na3Zr2Si2PO12 cell (ZrO6 CN=6 2.09-2.12 A, (Si/P)O4 CN=4 1.57-1.58 A, O-O >= 2.52 A) and transform via exact C-centered basis A=a1, B=a1+2a2, C=a3 (2x1x1 = 18.10 x 15.68 x 23.09 A, 480 atoms, half_box >= 7.84 A > r_skin) for native orthorhombic MIC in CUDA v14_batch_md.

## Details
Enables distortion-free batched Zero-COM MD of rhombohedral R-3c NASICON frameworks with NVE drift 3.00e-6 eV/atom/ps.

## Quantitative Metrics
```json
{
  "n_sym_ops": 36,
  "natoms": 480,
  "min_half_box_a": 7.838,
  "global_min_dist_a": 1.571
}
```
