---
id: OBS-LATP-R3C-PROTOCOL
title: Exact R-3c NASICON-Type Orthorhombic C-Cell & Aliovalent Al3+/M2-Li+ Interstitial Protocol for LATP
memory_type: protocol
material_system: latp_oxide_phosphate_r3c
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [latp, oxide_phosphate, protocol]
created_at_utc: 2026-12-25T10:30:10Z
related_observations: []
---

## Summary
Build exact R-3c LATP in orthorhombic C-centered 2x1x1 supercell (min_half_box=7.372 A, zero clashes), substitute Al3+ on Ti4+ octahedral sites paired with M2 interstitial Li+ (x in [0, 0.50]), verify NVE (<1e-5 eV/at/ps), and run R=20 600-1,000 K x 4 seeds x 250 ps batched Arrhenius.

## Details
Verified LATP zero-shot protocol across Ti (Z=22) and Al (Z=13).

## Quantitative Metrics
```json
{
  "natoms_winner": 444,
  "x_al_optimal": 0.5,
  "recompilations": 0
}
```
