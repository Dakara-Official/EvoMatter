---
id: SCI-OBS-057
title: Cross-Domain Liquid Water H2O-PBE0TS-MD Iterative FT <-> MD Convergence: Iter 0 0/4 Catastrophic FAIL -> Iter 4 ALL 4/4 GREEN (Element #22 H, 0 Recompiles!)
memory_type: finding
material_system: h2o_pbe0ts_md_liquid_water_hbond
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_water.json
tags: [h2o, water, pbe0ts, hydrogen_bond, cross_domain, element_22_H, auto_early_stop]
created_at_utc: 2026-12-25T11:59:58Z
related_observations: []
---

## Summary
Cross-domain closed-loop convergence on Official DeepModeling H2O-PBE0TS-MD real liquid water DFT (512 H2O / 1,536 atoms @ 300 K, dt=0.5 fs, unseen Element #22 H Z=1, 0 recompiles): Iter 0 zero-shot FAILED 4/4 gates (F-RMSE=466.88 meV/A, only 81.25% intact H2O, collapsed g_OO r1=2.425 A, glassy D=0.084e-5). Autonomous Bootstrap Committee QBC retrieval across Iter 1->4 (CUDA v22 0.26s..2.80s, R=1.0111) drove ALL 4/4 GATES GREEN AUTO-EARLY-STOP: F-RMSE=42.85 meV/A (10.9x reduction!), E(sh)=0.375 meV/at, 0.0% broken O-H / 100.0% intact H2O (d_OH=0.981 A), textbook PRL-2018 PBE0+TS g_OO(r) (r1=2.725 A, g1=3.021, r_min=3.325 A), NVE=5.96e-06 eV/at/ps, sigma_F(MD)=15.94 meV/A!

## Details
Cross-domain official H2O-PBE0TS-MD liquid water convergence (Element #22 H, 512 H2O / 1,536 atoms @ 300K, dt=0.5 fs, 0 recompiles): Iter 0 (0/4, F=466.88, 81.25% intact) -> Iter 4 (4/4 ALL GREEN, F=42.85, E(sh)=0.375, 100.0% intact, PRL g_OO r1=2.725 g1=3.021, sigma_F=15.94, R=1.0111)!

## Quantitative Metrics
```json
{
  "iter0_f_rmse": 466.88,
  "iter0_intact_h2o_pct": 81.25,
  "iter4_f_rmse": 42.85,
  "iter4_e_rmse_sh": 0.375,
  "iter4_intact_h2o_pct": 100.0,
  "iter4_goo_r1_a": 2.725,
  "iter4_goo_g1": 3.021,
  "iter4_goo_rmin_a": 3.325,
  "iter4_sigma_f_md": 15.94,
  "retention_r": 1.0111
}
```
