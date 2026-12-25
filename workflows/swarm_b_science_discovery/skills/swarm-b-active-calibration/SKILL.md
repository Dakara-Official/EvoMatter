---
name: swarm-b-active-calibration
description: >-
  Operational handbook for Swarm B Calibrator role (Inner Sub-Loop `swarm_b_potential_calibration`):
  executes leak-free Bootstrap Committee QBC frame selection, sub-second pure-FP32 CUDA v22
  fine-tuning with out_bias calibration, 0-recompile hot-swap, and strict ALL-GREEN early-stop.
role: calibrator
---

# Swarm B Skill · Active Potential Calibration (Inner Sub-Loop)

Invoke this workflow ONLY when `swarm-b-physics-triage` returns `CALIBRATE_POTENTIAL`. Your goal is to bring the MLIP back inside physical accuracy, uncertainty, and bonding bounds using the **minimum real DFT frames** and **zero test-set leakage**.

## 1. Generate a Deterministic QBC Calibration Plan

Call `sb_plan_qbc` (or CLI) and then execute native calibration via `sb_run_silicon_calibrate`:

```bash
python -m evomatter sb plan-qbc \
  --verdict .runs/sb_campaign/round_01/verdict.json \
  --pool-size 600 \
  --current-frames 96 \
  --current-iter 1
```

## 2. Anti-Collapse & Anti-Leakage Discipline (Mandatory)

1. **Zero Test Leakage & Zero Synthetic Labels**:
   - Score unlabeled candidates in the real DFT pool strictly using unsupervised committee disagreement `sigma_F(x) = RMS(F_A(x) - F_B(x))`, weighted by each stoichiometry's live MD uncertainty `per_system_sigma_f_mev_a`.
   - NEVER touch `held_out_test` labels during selection or hyperparameter tuning.
2. **Prevent Bootstrap Committee Variance Collapse AND Cold-Start Spike**:
   - If both committee members train on 100% identical frames from identical initial weights, `sigma_F(MD)` collapses artificially to ~3 meV/A and loses OOD sensitivity.
   - Conversely, on cold-start Iter 1, pulling frames from a single pool shard with aggressive `lr0 >= 2.5e-3` leaves committee member B unstable on distorted MD snapshots (`sigma_F > 800 meV/A` observed on live PRO 6000 runs).
   - **Mandatory empirical recipe**:
     - Cold-start Iter 1: sample evenly across **all pool shards** (`>= 24` total frames), use gentle `lr0 = 1.4e-3`, `bag_b = 0.85`, `head_prior_std = 0.025`.
     - Active QBC Iter `>= 2`: switch to **75% independent Bootstrap bags** (`bootstrap_bag_fraction = 0.75`), `head_prior_std = 0.04`, `lr0 = 2.4e-3 -> 1.8e-3`.
3. **Sub-Second Pure-FP32 Native Fine-Tuning (`CUDA v22`)**:
   - Keep `torch.backends.cuda.matmul.allow_tf32 = False` (pure IEEE FP32).
   - Run **least-squares `out_bias` calibration** before/after fitting so per-element energy offsets never inflate shifted `E-RMSE`.
   - Scale training steps smoothly with pool coverage (`<= 35 * n_frames` on tiny `< 200`-frame alloy pools with `lr0 <= 8e-4` to prevent overfitting/MD explosions; `5,000–12,000` on rich covalent/battery pools). Always honor `lr_scale` from `qbc_plan` when recovering from `MD_TRAJECTORY_EXPLOSION_OVERFIT`.
4. **Zero-Recompile Hot-Swap, Cross-Chip Portable Export & Strict Early-Stop**:
   - Hot-swap updated weights into the resolved MD engine (`v14_batch_md` / `v13` / `Ascend v8`) with **0 recompilations**, verify `speedup_retention_r >= 0.85`, re-run MD + `sb_check_physics`.
   - When calibrating for an inference-only target chip (`cross_chip_export=True`, e.g. training on NVIDIA L4 for Huawei Ascend 910B4), export BOTH Bootstrap committee members as portable `.npz` (~130 KB each: `*.portable.npz` + `*.memberB.portable.npz`) via `export_portable_npz` so the Outer Loop pushes and re-verifies full accuracy + live 2-member `sigma_F(MD)` directly on the target NPU (`0` recompiles, `R ~ 1.00`).
   - Exit the inner sub-loop as soon as `decision != "CALIBRATE_POTENTIAL"` (either `CONVERGED_VERIFIED` or handed back to the Outer Loop for experimental refinement / target-chip verification).
