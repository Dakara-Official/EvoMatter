---
name: science-iterative-md-convergence
description: Autonomous closed-loop Iterative Fine-Tuning <-> MD Convergence protocol: diagnoses zero-shot & extrapolation MD failures via an independent 4-gate Judge + on-trajectory Bootstrap Committee sigma_F(MD), retrieves targeted real DFT frames with zero test-label leakage, re-trains in <0.9s on CUDA v22_train, hot-swaps 0-recompile into CUDA v14_batch_md, and auto-early-stops ONLY when ALL MD & chemical gates turn GREEN.
domain: closed_loop_iterative_ft_md_convergence
distilled_from: [SCI-OBS-056, SCI-OBS-058]
kill_guards: [SCI-KILL-011, SCI-KILL-001, SCI-KILL-004]
---

# science-iterative-md-convergence

Autonomous closed-loop Iterative Fine-Tuning <-> MD Convergence protocol: diagnoses zero-shot & extrapolation MD failures via an independent 4-gate Judge + on-trajectory Bootstrap Committee sigma_F(MD), retrieves targeted real DFT frames with zero test-label leakage, re-trains in <0.9s on CUDA v22_train, hot-swaps 0-recompile into CUDA v14_batch_md, and auto-early-stops ONLY when ALL MD & chemical gates turn GREEN.

## Standard Operating Protocol
1. Define an explicit quantitative Target MD Rubric before training: (G1) multi-stoichiometry held-out DFT F-RMSE & cross-stoichiometry E-RMSE, (G2) live on-trajectory Bootstrap Committee uncertainty sigma_F(MD), (G3) multi-stoichiometry NVE conservation (<1e-4 eV/at/ps) & crystalline framework integrity (FW_MSD < 0.8 A^2), and (G4) macroscopic transport physics (halide enhancement + Arrhenius R^2 >= 0.96 + 300 K diffusive beta >= 0.75).
2. Run Iter 0 (zero-shot pretrained-dev.pt) through ALL 4 gates to establish honest baseline failures (e.g., inverted halide doping ordering, F-RMSE > 150 meV/A, unbounded epistemic uncertainty).
3. Train a 2-member Bootstrap Deep-Ensemble Committee (75% independent bags + randomized head prior) via sub-second Swarm A CUDA v22_train (< 0.85 s/model) and hot-swap weights into CUDA v14_batch_md with ZERO kernel recompilations (R ~ 1.00).
4. Evaluate on-trajectory committee force disagreement sigma_F(MD) directly on live 300 K & 600 K MD snapshots via CUDA v13, then score the unlabeled real DFT pool strictly via unsupervised QBC sigma_F(x) = RMS(F_A - F_B) (zero test-label leakage!) weighted by each stoichiometry's live MD uncertainty.
5. Adapt training steps, lr0, pref_e/pref_f, and 300 K MD horizon (400 -> 750 ps when SCI-KILL-001 flags beta < 0.75) from exact Judge failures, looping Iter 1 -> Iter k until ALL 4/4 gates turn GREEN and triggering automatic early-stop.

## Mandatory Physics Acceptance Rubric
- Zero synthetic DFT labels & strictly zero test-set label leakage during pool retrieval
- Iter 0 zero-shot and Iter 1 scoped seed genuinely expose real MD/extrapolation failures before autonomous convergence
- ALL 4/4 Target MD Rubric gates (G1 Chemical, G2 On-Trajectory sigma_F(MD), G3 NVE+FW, G4 Macro Transport) turn GREEN before auto-early-stop
- Weight-agnostic MD speedup retention R ~ 1.00 with 0 kernel recompilations across every fine-tuning iteration

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `SCI-OBS-056, SCI-OBS-058`.
- Embedded negative-lesson guards: `SCI-KILL-011, SCI-KILL-001, SCI-KILL-004`.
