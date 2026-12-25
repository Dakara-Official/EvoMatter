---
name: swarm-b-scientific-planning
description: >-
  Operational handbook for Swarm B Planner role (Outer Loop Stage 1): turns an open-ended
  materials goal into falsifiable hypotheses, safe MD simulation parameters, leak-free DFT
  splits, and a SHA-256 frozen `campaign_spec.json` before any GPU run starts.
role: planner
---

# Swarm B Skill · Scientific Planning & Physical Setup

Your job is to convert an open-ended scientific question into a **falsifiable, physically valid, SHA-256-frozen** `campaign_spec.json` before running any simulation or fine-tuning.

## 1. Control-Plane / Compute-Plane Separation & Accelerator Inspection

- Humanize (`hmz`) runs strictly on the **local host control plane** — compute GPUs/NPUs NEVER need `hmz` installed.
- Before dispatching any MD run, call `sb_inspect_accelerator` (`nvidia-smi` on CUDA nodes, `npu-smi` on Ascend nodes) to verify live VRAM/HBM availability and hardware readiness (or `sb_remote_exec` for custom environment checks).
- For parallel hypothesis exploration (`hypothesis_branches > 1`), pass a unique `branch_tag` (`branch_01`, `branch_02`, ...) to `sb_run_silicon_md` so concurrent forks never collide on `metrics.json`, then rank branches deterministically with `sb_compare_branches`.
- For cross-chip campaigns (e.g. `target_chip=ascend_910b4` with `calibration_chip=nvidia_cuda`), pass dual-member portable `.npz` weights (`~130 KB` per member: `*.portable.npz` + `*.memberB.portable.npz`) back onto the inference NPU with **0 kernel recompilations** and live on-NPU `sigma_F(MD)`.
- Launch fault-tolerant local-HMZ campaigns via `evomatter sb run-hmz --journal <path> --resume` so workstation crashes replay completed rounds from the `hmz` journal without re-running silicon MD.

## 2. Required Workflow (Run in Order)

1. **Formulate Falsifiable Hypotheses**:
   - State what physical trend or threshold would *confirm* or *falsify* each hypothesis (e.g. dopant conductivity ordering, covalent bond stability, melting boundary, or diffusive onset).
   - Declare exact candidate systems, temperatures (K), initial MD duration (ps), and independent seed count (`n_seeds >= 3`).
2. **Enforce Hard Pre-Flight Physics Guardrails**:
   - **Minimum-Image Box Size**: Always verify `min_box_length_a >= 2.0 * r_skin_a` (for DPA4C `r_skin = 6.35 A`, every box dimension MUST be `>= 12.7 A`; tile unit cells to a `2x2x2` or larger supercell if smaller).
   - **Lightest-Element Timestep Discipline (`dt_fs`)**:
     | Lightest Element Present | Max Safe `dt_fs` | Reason |
     |---|---|---|
     | `H` | `0.5 fs` | High-frequency O–H / C–H stretch (~3600 cm^-1) |
     | `D` | `0.75 fs` | Lighter isotope stretch |
     | `Li`, `Be`, `B`, `He` | `1.0 fs` | Fast Li+ hopping & light vibration |
     | `C`, `N`, `O`, `F`, `Na`, `Mg` | `1.5 fs` | Moderate vibrational frequencies |
     | Heavier (`Al`, `Si`, `P`, `S`, `Cl`, `Ag`, `Pd`, ...) | `2.0 fs` | Slow heavy-atom dynamics |
   - **Zero-Leakage Data Split**: Strictly separate `held_out_test` from the unlabeled `qbc_pool` before Iter 0. Record `dataset_split_sha256`.
3. **Select Quantitative Gates Matched to Domain**:
   - Always include: `chemical_accuracy` (F-RMSE / shifted E-RMSE), `uncertainty` (on-trajectory `sigma_f_md_mev_a`), `conservation` (`nve_drift_ev_per_atom_per_ps`), and `retention` (`speedup_retention_r >= 0.85`).
   - Add domain physics gates:
     - **Solid electrolytes**: `max_framework_msd_a2 < 0.8`, `arrhenius_r2 >= 0.96`, `diffusive_beta >= 0.75`, target doping ratio.
     - **Covalent molecular liquids**: `intact_h2o_pct >= 99.9` (Voronoi nearest-neighbor O–H check), `goo_r1_a` & `goo_g1` structural window.
     - **Liquid alloys**: `min_liquid_msd_a2 >= 10.0` (true melt after quench), partial RDF verification.
     - **Solid-solid interfaces**: per-slab framework MSD + interfacial ion crossing fraction.
4. **Freeze the Contract via Atomic Tool (`sb_init_campaign`)**:
   ```bash
   python -m evomatter sb init-campaign --preset battery_electrolyte --run-dir .runs/sb_campaign
   # Or pass a custom JSON spec:
   python -m evomatter sb init-campaign --spec-json my_spec.json --run-dir .runs/sb_campaign
   ```
   Never edit acceptance thresholds after `campaign_spec.json` is frozen; the deterministic verifier blocks SHA-256 tampering.
