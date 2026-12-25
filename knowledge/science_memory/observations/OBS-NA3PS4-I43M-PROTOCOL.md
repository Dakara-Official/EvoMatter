---
id: OBS-NA3PS4-I43M-PROTOCOL
title: Cubic I-43m Na3PS4 Aliovalent Cl-Vacancy Activation & 3D Isotropic Batched MD Protocol
memory_type: protocol
material_system: Na3PS4_Cl_cubic_sulfide_sodium_i-43m
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave6_na3ps4_gpucb.json
tags: [na3ps4, protocol, i-43m, sodium, sulfide]
created_at_utc: 2026-12-25T08:13:48Z
related_observations:
  - target: OBS-PRO6000-NA3PS4-CLASS6-CL-ACTIVATION | relation: supports | reason: Cubic I-43m Cl-vacancy protocol certified 3,620x activation & E_a=0.1447 eV (R^2=0.9912, 6/6 PASS).
---

## Summary
Build exact I-43m (No. 217, a=6.9965 A, u_S=0.170) 3x3x3 Na3PS4 supercell (432 atoms, P-S=2.060 A), verify pristine 6b-filled state is insulating (beta~0), apply charge-balanced S2-+Na+ -> Cl-+V_Na' substitution (max 1 Cl/PS4 + farthest-point Na vacancies) across x in [0, 0.5], pass 4x10 ps NVE (<1e-3), and certify R=20 batched Arrhenius (400-800 K x 4 seeds x 250 ps) with Zero-COM projection.

## Details
Mandatory protocol for cubic sulfide Na+ superionic discovery without recompile.

## Quantitative Metrics
```json
{
  "space_group_no": 217,
  "global_min_dist_a": 2.06,
  "nve_drift": 6.577e-07
}
```
