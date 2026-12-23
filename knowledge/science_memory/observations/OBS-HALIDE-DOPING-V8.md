---
id: OBS-HALIDE-DOPING-V8
title: 297 ps 3-Phase Halide-Doping Mechanism (Li7PS6 -> Li6PS5Cl -> Li5PS4Cl2)
memory_type: finding
material_system: Li7PS6_Li6PS5Cl_Li5PS4Cl2_argyrodite_electrolyte
confidence: 0.96
source_agent: swarm-b-scientist
evidence_ref: evidence/argyrodite_halide_doping_v8_long.json
tags: [halide_doping, li5ps4cl2, li7ps6, electrolyte, v8_ascendc]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-LI-6T-ARRHENIUS | relation: refines | reason: Resolves Cl-doping mechanism explaining fast inter-cage Li+ hopping.
---

## Summary
Cl-doping raises Li+ diffusion +34.1% @ 500 K (4.07 -> 5.45e-6 cm^2/s) and +28.6% @ 600 K (7.54 -> 9.69e-6 cm^2/s) while boosting >2.5 A inter-cage hops +124% @ 500 K (4.9% -> 11.0%) and +50% @ 600 K (17.5% -> 26.1%) with crystalline FW_MSD <= 1.04 A^2.

## Details
Executed on v8_AscendC + NPUGraph (1.54-2.01 ms/step across 384-448 atoms, 1 graph capture/phase).

## Quantitative Metrics
```json
{
  "d_ratio_500k_2cl": 1.341,
  "d_ratio_600k_2cl": 1.286,
  "hops_500k_0cl": 0.049,
  "hops_500k_2cl": 0.1096,
  "hops_600k_0cl": 0.1745,
  "hops_600k_2cl": 0.2614,
  "total_ps": 297.0
}
```
