# EvoMatter Agent Skills Index

EvoMatter separates **operational role handbooks** (actively injected into Humanize agent sessions) from **reference material casebooks** (historical domain studies distilled from completed campaigns).

## 1. Swarm B Core Operational Skills (Loaded Directly by Nested Workflows)

| Skill | Bound Role | Stage | Purpose |
|---|---|---|---|
| [swarm-b-scientific-planning](swarm-b-scientific-planning/SKILL.md) | `planner` | Outer Stage 1 | Falsifiable hypotheses, supercell/timestep physics guards, frozen `campaign_spec.json` |
| [swarm-b-md-execution](swarm-b-md-execution/SKILL.md) | `experimenter` / `scientist` | Outer Stage 2 | Engine resolution, 0-recompile hot-swap, Zero-COM BAOAB NVT & NVE, Voronoi bond checks |
| [swarm-b-physics-triage](swarm-b-physics-triage/SKILL.md) | `critic` / `physics_grader` | Outer Stage 3 | Deterministic `sb check-physics` & 3-way triage (`CONVERGED` / `CALIBRATE` / `REVISE`) |
| [swarm-b-active-calibration](swarm-b-active-calibration/SKILL.md) | `calibrator` | Inner Sub-Loop | Unsupervised leak-free QBC, 75% Bootstrap anti-collapse, pure-FP32 `CUDA v22` FT |

## 2. Swarm A Hardware & Optimization Skills

| Skill | Scope |
|---|---|
| [dpa4c-5layer-opt](dpa4c-5layer-opt/SKILL.md) | Cross-chip D1–D5 whole-engine optimization methodology |
| [cuda-triton-hardware](cuda-triton-hardware/SKILL.md) | NVIDIA Blackwell (`sm_120`) zero-spill CUDA constraints |
| [ascend910-hardware](ascend910-hardware/SKILL.md) | Huawei Ascend 910C/910B4 UB-resident Ascend C & pure-ACL rules |
| [s5000-mp31-hardware](s5000-mp31-hardware/SKILL.md) | Moore Threads MTT S5000 (`mp_31`) MUSA C++ constraints |

## 3. Reference Material Casebooks (`science-*`, 15 Historical Studies)

Domain-specific recipes preserved as read-only scientific references from Waves 1–11 and Dual-Domain Convergence campaigns (`science-argyrodite-ion-transport`, `science-liquid-water-hbond-md`, `science-iterative-md-convergence`, `science-qbc-active-learning`, `science-solid-solid-interface`, `science-cathode-electrolyte-interface`, `science-garnet-oxide-electrolyte`, `science-nasicon-sodium-electrolyte`, `science-sulfide-sodium-electrolyte`, `science-halide-catholyte-lyc`, `science-halide-m3-periodic-table`, `science-latp-oxide-phosphate`, `science-lgps-anisotropic-channels`, `science-antiperovskite-li3ocl`, `science-melt-quench-liquid-alloy`).
