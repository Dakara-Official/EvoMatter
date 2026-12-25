---
id: SCI-KILL-012
title: Liquid Water MD Requires dt=0.5 fs, 2x2x2 Tiling (L=24.89 A >> 2*r_skin), and Voronoi Nearest-O Covalent Assignment
memory_type: negative_lesson
material_system: h2o_pbe0ts_md_liquid_water_covalent_check
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_water.json
tags: [negative_lesson, water, h2o, mic_tiling, voronoi_covalent]
created_at_utc: 2026-12-25T11:59:58Z
related_observations:
  - target: SCI-OBS-057 | relation: guided_resolution_of | reason: 2x2x2 tiling + dt=0.5fs + Voronoi O-H check enabled 4/4 GREEN water convergence
---

## Summary
Single-cell 64-H2O water (L=12.445 A) violates L/2 > r_skin=6.8 A for BatchedCUDAv14MDSimulator; 2x2x2 tiling (512 H2O = 1,536 atoms, L=24.89 A) + dt=0.5 fs guarantees exact MIC and NVE=5.96e-6 eV/at/ps. Furthermore, naive CN(r<1.25 A)==2 double-counts ultra-short hydrogen bonds (<1.25 A) as fake CN=3 defects; use Voronoi nearest-O assignment (argmin) + d_OH in [0.80, 1.25] A to accurately separate true dissociation (Iter 0: 81.25% intact) from intact H-bonded liquid water (Iter 4: 100.0% intact).

## Details
Tile 64-H2O to 2x2x2 (L=24.89 A >> 2*r_skin), run dt=0.5 fs, and audit covalent H2O integrity via Voronoi nearest-O assignment.

## Quantitative Metrics
```json
{
  "tiled_box_a": 24.89,
  "dt_fs": 0.5,
  "nve_drift": 5.96e-06
}
```
