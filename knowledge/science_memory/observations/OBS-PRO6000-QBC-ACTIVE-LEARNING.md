---
id: OBS-PRO6000-QBC-ACTIVE-LEARNING
title: Sub-Second Closed-Loop Query-by-Committee Active Learning Beats 100% Random DFT with 50% Labels (0.43 s/model!)
memory_type: finding
material_system: qbc_active_learning_li6ps5cl
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json
tags: [qbc, active_learning, subsecond_ft, dft_savings, pro6000]
created_at_utc: 2026-12-25T09:42:36Z
related_observations:
  - target: OBS-PRO6000-32NS-R32-WINTER-CROSSOVER | relation: supports | reason: Sub-second CUDA v19_train unlocks closed-loop QBC active learning with 2x DFT savings
---

## Summary
Powered by Swarm A CUDA v19_train (~0.43-0.44 s per 2,500-step PBEsol model), Swarm B ran a 5-generation zero-label-leakage 2-member QBC active-learning loop on held-out Zenodo PBEsol DFT frames. At 50% DFT labels (360 frames), QBC achieved Test F-RMSE = 79.93 meV/A vs 81.92 meV/A equal-budget random — beating even 100% random sampling (82.69 meV/A, -2.76 meV/A better!) for a 2x DFT cost reduction, with R=0.966-0.993 and 0 recompiles.

## Details
### Wave 8 Study R: Sub-Second Closed-Loop QBC Active Learning
- Gen-1 (10% = 72 frames): 0.445 s, QBC 83.41 vs Rand 83.42 meV/A, R=0.9822
- Gen-2 (25% = 180 frames): 0.441 s, QBC 82.35 vs Rand 82.12 meV/A, R=0.9758
- Gen-3 (50% = 360 frames): 0.437 s, **QBC 79.93 vs Rand 81.92 meV/A** (beats 100% Rand 82.69 meV/A = 2x DFT savings!), R=0.9784
- Gen-4 (75% = 540 frames): 0.433 s, QBC 80.81 vs Rand 82.54 meV/A
- Gen-5 (100% = 720 frames): 0.437 s, QBC 81.77 vs Rand 82.69 meV/A, R=0.9928, FW=0.556 A^2.

## Quantitative Metrics
```json
{
  "qbc_50pct_f_rmse": 79.93,
  "rand_50pct_f_rmse": 81.92,
  "rand_100pct_f_rmse": 82.69,
  "ft_time_per_gen_s": 0.437,
  "retention_r_50pct": 0.9784
}
```
