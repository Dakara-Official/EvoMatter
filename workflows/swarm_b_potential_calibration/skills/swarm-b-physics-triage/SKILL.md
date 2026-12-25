---
name: swarm-b-physics-triage
description: >-
  Operational handbook for Swarm B Critic / Physics Judge role (Outer Loop Stage 3): runs the
  deterministic physical verifier and classifies every round into one of 3 scientific paths
  (CONVERGED_VERIFIED, CALIBRATE_POTENTIAL, or REVISE_EXPERIMENT_OR_HYPOTHESIS).
role: critic
---

# Swarm B Skill · Deterministic Physics Grading & 3-Way Triage

Your job is to inspect **on-disk numerical artifacts** (never trust prose claims!) and separate **model failures** from **experimental protocol / hypothesis failures**.

## 1. Always Run the Deterministic Verifier First

- Single-branch round: call `sb_check_physics` (or `python -m evomatter sb check-physics`).
- Multi-branch parallel round: first call `sb_compare_branches(run_dir, round_tag)` to grade every `branch_*/metrics.json`, rank competing hypotheses deterministically into `branch_tournament.json`, and identify falsified branches.
- Whenever `decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS"`, call `sb_apply_protocol_revision(run_dir, verdict_path)` so updated `md_duration_ps`, `dt_fs`, `temperature_k` (with 250 K physical floor), and `n_seeds` are persisted idempotently in `protocol_state.json` (keyed by `verdict_key` for safe `hmz` crash-replay!) — never rely on memory or prose!
- Before finalizing any round, run `sb_verify_artifacts`, and upon `CONVERGED_VERIFIED`, call `sb_export_report`.

```bash
python -m evomatter sb check-physics \
  --run-dir .runs/sb_campaign \
  --metrics .runs/sb_campaign/round_01/metrics.json
```

This verifies `campaign_spec.json` SHA-256 integrity, evaluates every quantitative gate, and writes `verdict.json` with a deterministic `decision`.

## 2. The 3-Way Scientific Triage Decision Tree

| Decision | When It Fires | Next Action |
|---|---|---|
| **`CONVERGED_VERIFIED`** | All required gates pass (`chemical_accuracy`, `uncertainty`, `conservation`, `structure`, `transport`, `retention`) | **Auto-early-stop.** Run `evomatter sb export-report` and present evidence-bound findings. |
| **`CALIBRATE_POTENTIAL`** | Potential reliability failed: held-out `F-RMSE` / `E-RMSE` too high, live `sigma_f_md_mev_a` too high, covalent bond dissociation, or collapsed RDF | **Dispatch Inner Sub-Loop (`swarm_b_potential_calibration`).** Retrieve real DFT frames via QBC and fine-tune until model reliability gates turn green. |
| **`REVISE_EXPERIMENT_OR_HYPOTHESIS`** | Potential accuracy & uncertainty are ALREADY solid, yet MD protocol or hypothesis failed | **Stay in Outer Loop (DO NOT waste GPU fine-tuning!).** Revise MD horizon, timestep, temperature, seed count, or scientific hypothesis. |

## 3. Failure Symptom -> Root Cause -> Exact Fix Matrix

| Observed Failure | Root Cause | Correct Action |
|---|---|---|
| Exploded MD (`md_aborted_instability`, `MSD > 1e4`, `NVE > 1.0`, `sigma_F > 5000`) while **static DFT accuracy PASSED** AND `dt_fs >` mass-scaled Verlet bound (`>0.55 fs` for H, `>1.5 fs` for Li/O, `>2.5 fs` for heavy metals) | Integrator Nyquist instability (`INTEGRATOR_TIMESTEP_BLOWUP`), NOT a bad potential! | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `REDUCE_TIMESTEP` (`dt *= 0.5`, ZERO wasted retraining) |
| Exploded MD (`non-finite`, `MSD > 1e4`, `sigma_F > 5000`, `NVE > 1.0`) when static DFT accuracy FAILED OR `dt_fs` is already safe | Exploded MD from small-pool overfitting (`MD_TRAJECTORY_EXPLOSION_OVERFIT`) | `CALIBRATE_POTENTIAL` (reject ALL gates, halve `lr_scale=0.5`, cap steps `<= 35 * n_frames`) |
| High `f_rmse_mev_a` or high `sigma_f_md_mev_a` | Unseen composition / high-T OOD extrapolation | `CALIBRATE_POTENTIAL` -> QBC weighted by `per_system_sigma_f_mev_a` |
| Broken O–H bonds (`intact_h2o_pct < 99.9`) or collapsed `g_OO(r)` | Repulsive wall / covalent stiffness under-trained | `CALIBRATE_POTENTIAL` -> QBC + `pref_f_scale = 2.0` + more steps |
| Accurate model, but `diffusive_beta < 0.75` at 300 K | Sampling window too short (caged regime) | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `EXTEND_MD_HORIZON` (e.g. `1.875x`) |
| Accurate model, but `max_framework_msd_a2 >= limit` at high T (`> 350 K`) | Real physical melting (`T >= T_m`, e.g. `Li3OCl` @ 900 K) | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS` (floor `>= 250 K`) |
| Accurate model for liquid alloy, but `min_liquid_msd_a2 < 1.5 A^2` | Metastable superheated solid lattice (not yet melted!) | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `RAISE_MELT_TEMPERATURE` (`+400 K`, `1.5x` horizon, ZERO retraining) |
| `max_framework_msd_a2 >= limit` EVEN at `<= 350 K`, keeps melting after cooling, OR `synthetic_or_untrained_weights=true` | Untrained/uncalibrated weights, NOT high-T melting | `CALIBRATE_POTENTIAL` (or emit `ComputeDemandSignal(domain="train")` if target chip lacks a native training engine!) |
| Accurate model, but `nve_drift >= limit` | Timestep `dt_fs` too large for lightest element | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `REDUCE_TIMESTEP` (`dt *= 0.5`) |
| Accurate model & good NVE, but transport gate fails with `< 8` seeds or `rel_ci_pct > 20%` | Insufficient statistical sampling, NOT falsified hypothesis | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> `INCREASE_ENSEMBLE_SEEDS` (`2x` horizon, `>= 8` seeds) |
| High-statistics transport gate still borderline while `F-RMSE > 58 meV/A` | Barrier energy nuance under-resolved (e.g. halide doping ratio) | `CALIBRATE_POTENTIAL` (one targeted QBC barrier refinement) before declaring falsified |
| High-precision model (`F-RMSE <= 58 meV/A`) & tight-CI MD still fail trend | Original scientific hypothesis is genuinely falsified | `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> record negative result & propose next candidate |
| `speedup_retention_r < 0.85` | Engine dispatch regression or shape mismatch | `AUDIT_ENGINE_DISPATCH` & emit `ComputeDemandSignal` if chip bottlenecked |
