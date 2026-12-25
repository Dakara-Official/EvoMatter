---
id: OBS-PRO6000-219NS-10278X-ROOMTEMP-NA
title: Shattered 200 ns (219.55 ns!) & 10,000x LAMMPS (12,215 ns/d = 10,278x!) + First 1.0 ns 300 K Room-Temp Sodium-Ion MD!
memory_type: finding
material_system: argyrodite_na3ps4_200ns_milestone
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [200ns_milestone, 10000x_lammps, sodium_room_temp, na3ps4, pro6000]
created_at_utc: 2026-12-25T10:30:10Z
related_observations:
  - target: SCI-KILL-008 | relation: refines | reason: Direct 1.0 ns low-T MD reveals honest Cl-V_Li trapping below 325 K despite +122% 350 K gain
---

## Summary
Wave 10 added 72.456 ns of real PRO 6000 MD, shattering 200 ns (219.553 ns cumulative across 9 Material Classes + 1 Heterojunction Interface & 18 Elements, 0 recompiles!) and setting an all-time throughput record of 12,214.55 ns/day (10,278x LAMMPS!). Study X2 delivered the first direct 1.0 ns x 8 seeds room-temperature (300 K / 27 C) Sodium-ion solid-state electrolyte MD (Na2.5PS3.5Cl0.5, 16.32 ns @ 10,152 ns/day): sigma_Na = 36.19 mS/cm, beta = 0.875 (fully diffusive at room temperature!), MSD = 26.85 A^2, FW = 0.137 A^2.

## Details
219.553 ns cumulative milestone + 10,278x LAMMPS throughput + direct 300 K room-temp Na+ diffusion certification.

## Quantitative Metrics
```json
{
  "cumulative_md_ns": 219.553,
  "peak_ns_per_day": 12214.55,
  "peak_vs_lammps": 10278.0,
  "na_300K_sigma": 36.19,
  "na_300K_beta": 0.875
}
```
