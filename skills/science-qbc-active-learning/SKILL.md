---
name: science-qbc-active-learning
description: Sub-second closed-loop Query-by-Committee (QBC) active learning protocol powered by CUDA v19/v20_train (~0.43 s per 2,500-step PBEsol model), achieving 2x DFT label reduction with zero label leakage.
domain: closed_loop_active_learning
distilled_from: [OBS-PRO6000-QBC-ACTIVE-LEARNING, OBS-QBC-AL-PROTOCOL]
kill_guards: [SCI-KILL-001, SCI-KILL-004]
---

# science-qbc-active-learning

Sub-second closed-loop Query-by-Committee (QBC) active learning protocol powered by CUDA v19/v20_train (~0.43 s per 2,500-step PBEsol model), achieving 2x DFT label reduction with zero label leakage.

## Standard Operating Protocol
1. Initialize an independent 2-member DPA4C committee from pretrained-dev.pt on an unlabeled DFT candidate pool using strict zero-label-leakage unsupervised force disagreement sigma_F(x) = RMS(F_A - F_B).
2. At each active-learning generation (10% -> 25% -> 50% -> 75% -> 100%), acquire top-uncertainty frames by sigma_F(x) and train both committee members live in ~0.43-0.44 s each via CUDA v19/v20_train.
3. Compare QBC held-out Test F-RMSE directly against an equal-budget random-sampling baseline at every generation to quantify true sample-efficiency gain.
4. Audit weight-agnostic Speedup Retention R (>= 0.85; verified R=0.966-0.993, 0 kernel recompilations) and run closed-loop production MD at 600 K on each generation's model to confirm crystalline framework stability (FW_MSD < 1.0 A^2).

## Mandatory Physics Acceptance Rubric
- Strictly zero label leakage: acquisition uses ONLY unsupervised committee disagreement sigma_F(x)
- QBC at 50% DFT labels beats 100% random sampling on held-out Test F-RMSE (verified 79.93 vs 82.69 meV/A = 2x DFT cost savings)
- Sub-second model re-training (< 1.0 s per generation via Swarm A CUDA v19/v20_train)
- Weight-agnostic MD retention R >= 0.85 across all AL generations with 0 recompilations

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T10:30:10Z`.
- Supporting observations: `OBS-PRO6000-QBC-ACTIVE-LEARNING, OBS-QBC-AL-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-001, SCI-KILL-004`.
