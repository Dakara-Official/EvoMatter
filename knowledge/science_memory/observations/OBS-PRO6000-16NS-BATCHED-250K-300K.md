---
id: OBS-PRO6000-16NS-BATCHED-250K-300K
title: 16.32 ns Batched Nanosecond Marathon (8x1.0 ns @ 300 K + 8x1.0 ns @ 250 K Winter in 148.6 s = 9,491 ns/day)
memory_type: finding
material_system: Li6PS5Cl_argyrodite_electrolyte
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_llzo_and_16ns_batched.json
tags: [16ns, batched_md, 250K_winter, 300K, cuda_v14_batch_md, electrolyte]
created_at_utc: 2026-12-25T04:50:00Z
related_observations:
  - target: OBS-PRO6000-3NS-300K-RESOLVED | relation: refines | reason: Extends 3x1ns 300 K to 8x1ns 300 K + 8x1ns 250 K winter marathon at 9,491 ns/day.
---

## Summary
CUDA v14_batch_md (R=16 simultaneous Zero-COM replicas) completed 16.32 ns in 148.56 s (9,491 ns/day). At 300 K (8x1.0 ns), Li6PS5Cl converges diffusively (MSD=28.26 A^2, D_Li=4.16e-7 cm^2/s, sigma=60.4 mS/cm, beta=0.777, FW_MSD=0.364 A^2, hops>2.5A=21.7%). At 250 K (-23 C winter, 8x1.0 ns, 33x longer than prior 30 ps), Li+ stays genuinely sub-diffusive/cage-correlated even at 1.0 ns (MSD=10.58 A^2, sigma=23.8 mS/cm, beta=0.588 < 0.75, hops=6.9%, FW_MSD=0.316 A^2).

## Details
Directly distinguishes room-temperature diffusive convergence from deep sub-zero winter correlated cage trapping over full nanosecond ensembles.

## Quantitative Metrics
```json
{
  "total_ns": 16.32,
  "wall_s": 148.56,
  "throughput_ns_day": 9491.19,
  "beta_300K_1ns": 0.777,
  "sigma_300K_ms_cm": 60.4,
  "beta_250K_1ns": 0.588,
  "sigma_250K_ms_cm": 23.8
}
```
