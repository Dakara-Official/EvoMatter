---
id: OBS-LI-6T-ARRHENIUS
title: 540 ps 6-Temperature Li6PS5Cl Arrhenius & Winter Cage-Trapping Crossover
memory_type: finding
material_system: Li6PS5Cl_argyrodite_electrolyte
confidence: 0.95
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [arrhenius, li6ps5cl, van_hove, winter_battery, electrolyte]
created_at_utc: 2026-12-23T11:44:37Z
related_observations: []
---

## Summary
Across 250-700 K (30 ps x 3 seeds/T = 540 ps real MD), Li6PS5Cl yields E_a = 0.130 eV (R^2 = 0.9801 over 300-700 K), crystalline host framework (FW_MSD <= 1.69 A^2), and winter Li+ cage trapping at 250-300 K (hops >2.5 A drop 48.7% @ 700 K -> 1.7-2.8% @ <=300 K).

## Details
NVE conservation verified to 1.314e-05 eV/atom/ps over 1,000 steps on v8_AscendC (and 1.72e-05 on v3).

## Quantitative Metrics
```json
{
  "ea_ev_300_700K": 0.1303,
  "arrhenius_r2": 0.9801,
  "nve_drift_v8": 1.314e-05,
  "max_fw_msd_a2": 1.692,
  "van_hove_frac_700K": 0.487,
  "van_hove_frac_300K": 0.0173
}
```
