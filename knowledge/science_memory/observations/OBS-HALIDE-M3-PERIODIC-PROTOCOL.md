---
id: OBS-HALIDE-M3-PERIODIC-PROTOCOL
title: Zero-Shot C2/m ccp-Li3MCl6 (M=Sc, In, Y) M3+ Radius Screening & Isotropic Arrhenius Protocol
memory_type: protocol
material_system: halide_m3_li3incl6_li3sccl6_ionic_radius_law
confidence: 0.98
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json
tags: [halide_m3, protocol, li3incl6, li3sccl6]
created_at_utc: 2026-12-25T11:20:48Z
related_observations: []
---

## Summary
Build exact 320-atom 4x4x3 ccp rocksalt-ordered Li3MCl6 supercells (farthest-point M3+ avoiding M-M dimers, global min_dist >= 2.50 A), pass 4x10 ps NVE (<1e-3), certify R=20 400-800 K x 4 seeds x 250 ps Arrhenius with explicit sub-diffusive flagging (beta < 0.75) and directional Dz/Dxy audit.

## Details
Verified protocol distilled into AutoSkill #12 (science-halide-m3-periodic-table).

## Quantitative Metrics
```json
{
  "natoms": 320,
  "recompilations": 0
}
```
