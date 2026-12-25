---
id: SCI-OBS-056
title: Closed-Loop Battery Iterative FT <-> MD Convergence: Iter 0 FAIL -> Iter 1 Extrapolation Trap -> Iter 2 ALL 4/4 GREEN Auto-Early-Stop (6.1% Pool!)
memory_type: finding
material_system: iterative_md_convergence_battery_li7ps6_li6ps5cl_li5ps4cl2
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_battery.json
tags: [iterative_md_convergence, protagonist, qbc, bootstrap_committee, cuda_v22, auto_early_stop]
created_at_utc: 2026-12-25T11:59:58Z
related_observations:
  - target: SCI-OBS-057 | relation: generalizes_closed_loop_to_domain | reason: Same CUDA v22 + v14 loop generalizes from superionic crystals to covalent liquid water
---

## Summary
True MD-feedback closed-loop convergence across Li7PS6/Li6PS5Cl/Li5PS4Cl2 (28.1k Zenodo PBEsol real DFT pool, 0 synthetic labels, 0 test leakage, 0 recompiles): Iter 0 zero-shot FAILED 3/4 gates (F-RMSE=153.16 meV/A, E-RMSE=16.208 meV/at, inverted halide physics D_Li5/D_Li7=0.84x, 300K beta=0.544). Iter 1 scoped 96-frame Li6PS5Cl-only FT (CUDA v22 0.301s) exposed unseen Li5PS4Cl2 extrapolation (F=87.83 meV/A, live MD Bootstrap Committee sigma_F=24.43 meV/A). Iter 2 unsupervised QBC retrieved 366 total frames (6.1% of 6k pool, CUDA v22 0.540s, R=0.9992) -> ALL 4/4 GATES GREEN AUTO-EARLY-STOP (F-RMSE=65.51 meV/A, E(sh)=2.463 meV/at, sigma_F(MD)=12.11 meV/A, R^2=0.9967, 300K beta=0.806, 19.47 ns real MD).

## Details
Closed-loop battery cross-stoichiometry FT<->MD convergence: Iter 0 (1/4) -> Iter 1 (96f Li6PS5Cl-only, sigma_F=19.35) -> Iter 2 (366f=6.1% pool, CUDA v22 0.54s, R=0.9992) ALL 4/4 GREEN Auto-Early-Stop!

## Quantitative Metrics
```json
{
  "iter0_f_rmse": 153.16,
  "iter1_sigma_f_md": 19.35,
  "iter2_f_rmse": 65.51,
  "iter2_e_rmse_sh": 2.463,
  "iter2_sigma_f_md": 12.11,
  "converged_iter": 2,
  "frames_used": 366,
  "pool_fraction_pct": 6.1,
  "retention_r": 0.9992,
  "total_md_ns": 19.472
}
```
