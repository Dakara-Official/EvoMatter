---
id: OBS-PRO6000-NASICON-NA-CLASS5
title: Material Class #5 (Beyond Lithium!): Zero-Shot Sodium-Ion NASICON Na3Zr2Si2PO12 (E_a(Na+)=0.181 eV, R^2=0.9818, FW_MSD<=0.244 A^2, 6/6 Rubric PASS)
memory_type: finding
material_system: NASICON_Na3Zr2Si2PO12_sodium_r-3c
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave5_llzto_nasicon.json
tags: [nasicon, sodium, beyond_lithium, material_class_5, r-3c, zero_shot_118]
created_at_utc: 2026-12-25T05:40:04Z
related_observations:
  - target: OBS-PRO6000-LLZO-GARNET-R2 | relation: extends | reason: Extends zero-shot 118-element oxide superionic discovery beyond Lithium to Sodium-ion NASICON.
---

## Summary
Pure zero-shot 118-element DPA4C-Nano MD on Beyond-Lithium Sodium-Ion NASICON Na3Zr2Si2PO12 (exact R-3c No. 167 -> orthorhombic C-centered 480-atom cell, unseen Na Z=11 & Si Z=14, 0 kernel recompilations on CUDA v14_batch_md) passes 4x10 ps NVE audit (3.00e-6 eV/atom/ps) and 600-1,000 K x 4 seeds x 250 ps Arrhenius sweep in 54.8 s: sigma_Na = 103.9 -> 248.7 mS/cm, E_a(Na+) = 0.1813 eV (R^2 = 0.9818), mean D_z/D_xy = 1.418x, ultra-stiff ZrO6/(Si/P)O4 oxide framework (FW_MSD <= 0.244 A^2 @ 1,000 K), 6/6 PhysicsRubric PASS.

## Details
Proves EvoMatter Swarm B generalizes autonomously beyond Lithium-ion chemistry to Sodium-ion solid-state electrolytes across 5 Material Classes and 15 chemical elements (47.17 ns cumulative verified MD, 0 recompilations).

## Quantitative Metrics
```json
{
  "mobile_ion": "Na+",
  "natoms": 480,
  "nve_drift": 2.998e-06,
  "ea_ev": 0.1813,
  "arrhenius_r2": 0.9818,
  "sigma_600K_ms_cm": 103.85,
  "sigma_1000K_ms_cm": 248.74,
  "mean_anisotropy_dz_dxy": 1.418,
  "max_fw_msd_1000K_a2": 0.244
}
```
