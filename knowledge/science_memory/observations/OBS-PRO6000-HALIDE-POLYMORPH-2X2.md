---
id: OBS-PRO6000-HALIDE-POLYMORPH-2X2
title: Zero-Shot 2x2 Halide Polymorph Selection Law (hcp P-3m1 1D vs ccp C2/m 3D Isotropic across Li3YCl6 & Li3YBr6)
memory_type: finding
material_system: halide_polymorph_li3ycl6_li3ybr6
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json
tags: [halide_catholyte, polymorph, li3ybr6, li3ycl6, zero_shot, pro6000]
created_at_utc: 2026-12-25T09:42:36Z
related_observations:
  - target: OBS-PRO6000-LI3YCL6-CLASS7-HALIDE-1D3D | relation: refines | reason: Extends hcp P-3m1 Li3YCl6 into complete 2x2 hcp/ccp x Cl/Br polymorph law
---

## Summary
Motivated by Wave 8 finding that Br- slowed hcp P-3m1 (0.210 -> 0.240 eV), Swarm B constructed exact ccp ABCABC rocksalt-ordered C2/m polymorphs (360 atoms) for both Li3YBr6 and Li3YCl6 (0 recompiles). Switching hcp -> ccp universally transformed transport dimensionality from 1D c-axis (3.25x Cl / 1.74x Br) to 3D isotropic (1.04x Cl / 0.86x Br) while raising migration barriers (+0.038 eV Cl: 0.210 -> 0.249 eV R^2=0.9949; +0.058 eV Br: 0.240 -> 0.298 eV R^2=0.9961; NVE 7.81e-7..1.50e-6; both 6/6 PhysicsRubric PASS).

## Details
Complete 2x2 anion-stacking geometry law discovered pure zero-shot on RTX PRO 6000 (0 recompiles).

## Quantitative Metrics
```json
{
  "hcp_cl_ea": 0.2102,
  "ccp_cl_ea": 0.2485,
  "hcp_br_ea": 0.2404,
  "ccp_br_ea": 0.2985,
  "ccp_br_dz_dxy": 0.862,
  "ccp_cl_dz_dxy": 1.041
}
```
