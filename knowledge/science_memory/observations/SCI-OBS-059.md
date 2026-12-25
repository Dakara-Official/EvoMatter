---
id: SCI-OBS-059
title: Protocol: Cross-Domain Liquid Water H2O-PBE0TS-MD (Element #22 H, 512 H2O / 1,536 atoms, dt=0.5 fs) Convergence
memory_type: protocol
material_system: h2o_pbe0ts_md_liquid_water_protocol
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_water.json
tags: [protocol, water, h2o, pbe0ts, element_22_H]
created_at_utc: 2026-12-25T11:59:58Z
related_observations: []
---

## Summary
Standard operating protocol for molecular liquid water MLIP convergence without kernel recompilation: 2x2x2 tiled 1,536-atom box (24.89 A), dt=0.5 fs Zero-COM BAOAB/NVE, Voronoi nearest-O covalent integrity audit (0% O-H broken, 100% intact H2O), and PRL-2018 PBE0+TS g_OO(r) verification.

## Details
Repeatable cross-domain covalent liquid water convergence protocol.

## Quantitative Metrics
```json
{
  "natoms": 1536,
  "dt_fs": 0.5,
  "zero_recompiles": 1,
  "retention_r": 1.0111
}
```
