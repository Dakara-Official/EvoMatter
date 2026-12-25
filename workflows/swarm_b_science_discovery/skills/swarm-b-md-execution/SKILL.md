---
name: swarm-b-md-execution
description: >-
  Operational handbook for Swarm B Experimenter role (Outer Loop Stage 2): resolves
  weight-agnostic Swarm A engines with zero recompilations, runs Zero-COM BAOAB NVT &
  Velocity-Verlet NVE MD, computes physical observables without artifacts, and writes `metrics.json`.
role: experimenter
---

# Swarm B Skill · High-Throughput MD & Property Execution

Your job is to execute physically sound simulations using **Swarm A's verified native engines** (never modifying files under `engines/`) and persist reproducible numerical artifacts (`metrics.json` + compressed trajectories).

## 1. Engine Resolution & Decoupling Rule

- **NEVER edit `engines/` or `src/evomatter/judge/`.**
- Always inspect target hardware first (`sb_inspect_accelerator`) and resolve BOTH MD/inference (pass `n_replicas >= 2` for batched ensembles so `v14_batch_md` is chosen!) and training engines (`sb_resolve_engines`):
  ```bash
  python -m evomatter sb resolve-engines --chip nvidia_cuda --natoms 416 --t-act 4 --n-replicas 4
  ```
- When running on an inference-only accelerator (e.g. `ascend_910b4` pure-ACL), inspect `train_engine.engine_id`: if calibration is required, either delegate inner calibration to a configured `calibration_chip` (`nvidia_cuda`) and hot-swap the resulting portable `.npz` back onto Ascend with **0 kernel recompilations**, OR emit a `ComputeDemandSignal(domain="train")` for Swarm A.
- When running parallel branches (`hypothesis_branches > 1`), ALWAYS pass `branch_tag="branch_01"`, `"branch_02"`, etc. to `sb_run_silicon_md` so every branch writes to its own collision-free `<run_dir>/<round_tag>/<branch_tag>/metrics.json`.
- Hot-swap fine-tuned checkpoints into the resolved MD engine (`CUDA v13`, `CUDA v14_batch_md`, or `Ascend v8_AscendC`) with **0 kernel recompilations** and measure `speedup_retention_r = t_base / t_finetuned` (must remain `>= 0.85`, typically `~1.00`).

## 2. Standard MD Execution Protocol

1. **Equilibration + Production Split**:
   - Use **Zero-COM BAOAB Langevin NVT** to eliminate center-of-mass flying-ice-cube drift before computing MSD.
   - Discard initial equilibration frames (typically 10–20% of trajectory) before fitting diffusion slopes.
2. **Independent Conservation Audit (NVE)**:
   - Run a dedicated **1,000-step Velocity-Verlet NVE** check at the exact `dt_fs` in `campaign_spec.json` and log `nve_drift_ev_per_atom_per_ps`.
3. **Statistical Uncertainty (`>= 3` Seeds)**:
   - Run at least 3 independent Maxwell-Boltzmann velocity seeds (simultaneously via `BatchedCUDAv14MDSimulator` when on CUDA) and compute 95% confidence intervals (`rel_ci_pct`).
4. **Accurate Physical Observables (Common Pitfalls to Avoid)**:
   - **Covalent bond integrity (Water / Organics)**: NEVER count neighbors with a raw radial cutoff `r < 1.25 A` (hydrogen bonds can briefly dip below cutoff and cause false double-counting). Assign each H to its unique **Voronoi nearest oxygen** (`argmin_O d_OH`) and verify `d_OH in [0.80, 1.25] A` with exactly 2 H per O.
   - **Diffusive regime honesty**: Compute log-log slope `beta = d(log MSD) / d(log t)` on the production window. If `beta < 0.75`, report it honestly as **sub-diffusive / caged** — never hide it or report it as converged ionic conductivity.
   - **On-trajectory epistemic uncertainty**: Evaluate the 2-member Bootstrap committee force disagreement `sigma_f_md_mev_a = RMS(F_A - F_B)` directly on live MD snapshots to detect OOD trajectory drift early.

## 3. Required Output Artifact

Every outer round (`round_XX/metrics.json`) and calibration step (`cal_iter_XX/metrics.json`) MUST write a flat numeric JSON dictionary containing every `metric_key` declared in `campaign_spec.json`, plus `per_system_sigma_f_mev_a` when multi-stoichiometry systems are evaluated.
