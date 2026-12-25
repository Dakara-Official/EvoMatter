---
id: OBS-PRO6000-273NS-300K-STRAIN-VOLCANO
title: Shattered 273.38 ns (>0.27 us!) across 10 Classes + 2 Interfaces & 21 Elements: 300 K Room-Temp Strain Volcano (+2% Peak = 178.1 mS/cm!)
memory_type: finding
material_system: li6ps5cl_argyrodite_strain_volcano
confidence: 0.98
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json
tags: [273ns_milestone, strain_volcano, activation_volume, 300K, li6ps5cl]
created_at_utc: 2026-12-25T11:20:48Z
related_observations:
  - target: SCI-KILL-010 | relation: refines | reason: Captures +2% optimal room-temp strain peak and +4% over-expansion framework collapse
  - target: OBS-PRO6000-219NS-10278X-ROOMTEMP-NA | relation: extends | reason: Pushes verified real MD 219.553 -> 273.377 ns across 10 Classes + 2 Interfaces & 21 Elements
---

## Summary
Wave 11 added 53.824 ns of real PRO 6000 MD (273.377 ns cumulative, 0 recompiles across 21 elements!). Study AA ran live 0.773 s CUDA v21 5k PBEsol FT + 32.64 ns @ 300 K (27 C, 4 strains x 8 x 1.0 ns seeds @ 7,086 ns/d), uncovering a sharp room-temp hydrostatic strain volcano: -3% (16.95 mS/cm, beta=0.580) -> 0% (93.86 mS/cm, beta=0.889) -> +2% OPTIMAL PEAK (178.12 mS/cm = +89.8% / 10.5x vs -3%, beta=0.953, FW=0.452 A^2; elastic DeltaV* ~ +1.48 cm^3/mol) -> +4% collapse (40.53 mS/cm, FW=1.291 A^2 per SCI-KILL-010)!

## Details
273.377 ns cumulative milestone + direct 300 K room-temperature hydrostatic strain volcano & elastic activation volume.

## Quantitative Metrics
```json
{
  "cumulative_md_ns": 273.377,
  "live_v21_5k_ft_s": 0.773,
  "peak_strain_pct": 2.0,
  "peak_300K_sigma": 178.12,
  "elastic_dv_cm3_mol": 1.48
}
```
