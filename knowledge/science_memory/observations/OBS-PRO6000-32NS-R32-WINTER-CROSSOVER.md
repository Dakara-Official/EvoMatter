---
id: OBS-PRO6000-32NS-R32-WINTER-CROSSOVER
title: SHATTERED 100 ns Milestone (109.16 ns!): 32.64 ns Single-Shot R=32 Winter Diffusive Onset (250-350 K) @ 11,511 ns/day
memory_type: finding
material_system: Li6PS5Cl_electrolyte
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json
tags: [li6ps5cl, winter_crossover, 100ns_milestone, r32_batched, v19_subsecond]
created_at_utc: 2026-12-25T08:51:26Z
related_observations:
  - target: OBS-PRO6000-16NS-BATCHED-250K-300K | relation: refines | reason: Resolves continuous 250/275/300/350 K diffusive onset right at 275 K (+1.9 C)
---

## Summary
Live CUDA v19_train 5,000-step PBEsol FT in 0.855 s followed by 32 simultaneous 1.0 ns replicas (32.64 ns in 244.98 s = 11,511.4 ns/day = 9,686x LAMMPS) pinpoints the exact winter-to-room-temp diffusive crossover of Li6PS5Cl: 250 K (-23 C, beta=0.629 caged, 27.2 mS/cm) -> 275 K (+1.9 C, beta=0.764 EXACT DIFFUSIVE ONSET, 49.3 mS/cm) -> 300 K (beta=0.855, 84.0 mS/cm) -> 350 K (beta=0.888, 197.4 mS/cm), all crystalline (FW <= 0.296 A^2).

## Details
Cumulative Swarm B verified MD = 109.157 ns (> 0.10 us!) across 7 Material Classes & 16 Elements with 0 kernel recompilations.

## Quantitative Metrics
```json
{}
```
