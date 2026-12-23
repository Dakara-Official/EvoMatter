---
id: SCI-KILL-001
title: Caged Sub-Diffusive Conductivity Trap (beta < 0.75 at 250-300 K)
memory_type: negative_lesson
material_system: Li6PS5Cl_argyrodite_electrolyte
confidence: 1.00
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [kill_lesson, subdiffusive, caged, beta, electrolyte]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-LI-6T-ARRHENIUS | relation: contradicts | reason: Flags 250-300 K caged rattling (beta<0.75) against naive room-T conductivity claims.
---

## Summary
At 250-300 K over <=30 ps, Li+ ions rattle inside cages (beta=0.27-0.42 < 0.75, hops >2.5 A only 1.7-2.8%); reporting raw Nernst-Einstein sigma as converged bulk conductivity is physically invalid.

## Details
Mandatory guard: explicitly flag beta < 0.75 regimes, report 95% CI, and anchor Arrhenius fits on diffusive temperatures (300-700 K).

## Quantitative Metrics
```json
{
  "beta_250K": 0.417,
  "beta_300K": 0.265,
  "beta_threshold": 0.75
}
```
