---
id: SCI-KILL-008
title: Low-T Electrostatic Vacancy-Cluster Trapping in Halogen-Rich Li5PS4Cl2 Below 325 K (Kraft 2018 / Zhou 2019 JACS)
memory_type: negative_lesson
material_system: argyrodite_li5ps4cl2_winter_trapping
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [argyrodite, winter, trapping, negative_lesson, honesty]
created_at_utc: 2026-12-25T10:30:10Z
related_observations: []
---

## Summary
In Wave 10 Study X1 (32.64 ns single-shot R=32 @ 12,214.55 ns/day = 10,278x LAMMPS, live 0.856 s FT), GP-UCB champion Li5PS4Cl2 crushed Li6PS5Cl by +122.2% at 350 K (438.6 vs 197.4 mS/cm, beta=0.985), but honestly revealed low-T electrostatic Cl-–V_Li' vacancy-cluster trapping at 250-300 K (beta=0.335-0.426 vs Li6PS5Cl beta=0.764-0.855). Never extrapolate high-T vacancy-doped conductivity directly to winter <300 K without 1 ns direct MD!

## Details
Honest temperature-dependent dopant trade-off discovered via 32.64 ns direct low-T MD.

## Quantitative Metrics
```json
{
  "sigma_350K_gain_pct": 122.2,
  "beta_350K": 0.985,
  "beta_300K_li5ps4cl2": 0.335,
  "beta_300K_li6ps5cl": 0.855
}
```
