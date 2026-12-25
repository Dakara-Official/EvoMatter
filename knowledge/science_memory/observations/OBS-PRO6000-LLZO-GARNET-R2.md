---
id: OBS-PRO6000-LLZO-GARNET-R2
title: Material Class #4: Zero-Shot Cubic Oxide Garnet LLZO Li7La3Zr2O12 (5.40 ns R2, E_a=0.249 eV, R^2=0.9955, 6/6 Rubric PASS)
memory_type: finding
material_system: LLZO_Li7La3Zr2O12_cubic_garnet_ia-3d
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_llzo_and_16ns_batched.json
tags: [llzo, oxide_garnet, material_class_4, 3d_isotropic, zero_shot_118, rubric_self_correction]
created_at_utc: 2026-12-25T04:50:00Z
related_observations: []
---

## Summary
Pure zero-shot 118-element DPA4C-Nano MD on exact Ia-3d (No. 230) LLZO (384 atoms, unseen La Z=57 & Zr Z=40 & O Z=8, 0 recompilations on CUDA v14_batch_md R=20 = 5,808 ns/day) passes 4x10 ps NVE audit (2.13e-6 eV/atom/ps), proves 3D isotropic transport (mean D_z/D_xy = 0.976x vs LGPS 1D 2.80x), holds an ultra-stiff ZrO6/LaO8 oxide lattice (max FW_MSD = 0.178 A^2 even at 1,000 K vs sulfide argyrodite softening >2.5 A^2 at 800 K), and recovers textbook garnet E_a = 0.2487 eV (R^2 = 0.9955, 6/6 PhysicsRubric PASS).

## Details
Expands Swarm B to 4 distinct material classes across 12 chemical elements (Li, P, S, Cl, Br, I, Ge, La, Zr, O, Ag, Pd) on ONE decoupled weight-agnostic engine with 0 recompilations.

## Quantitative Metrics
```json
{
  "nve_drift": 2.13e-06,
  "ea_3d_ev": 0.2487,
  "arrhenius_r2": 0.9955,
  "mean_anisotropy_dz_dxy": 0.976,
  "max_fw_msd_1000K_a2": 0.178,
  "r2_total_ns": 5.4,
  "r2_wall_s": 80.32
}
```
