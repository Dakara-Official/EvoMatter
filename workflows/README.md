# EvoMatter Humanize (`hmz`) Flowverse (`workflows/`)

This directory is a standard [Humanize](https://github.com/humanfia/humanize) Flowverse (`workflows/hmz.toml`, `format = "0"`) containing **10 typed workflows**:

## Swarm A — Whole-Engine Cross-Silicon Compute RSI (5 Flows)

| Flow ID | Role | Summary |
|---|---|---|
| `swarm_a_whole_engine_diagnosis` | Diagnostician + Reviewer | `profile -> scan -> freeze` across MLIP dimensions D1–D5 (SOL / Roofline / flamegraph) |
| `swarm_a_daily_meeting` | Ideators + Synthesizer | Parallel hypothesis review with automatic `KILL-*` ledger veto |
| `swarm_a_flame_chase` | Chasers + Reviewer | Progressive fork/worktree native kernel sprint inside isolated `tightened()` cells |
| `swarm_a_ralph_loop` | Deep Tuner | Focused multi-round micro-architecture optimization loop |
| `swarm_a_cleanroom_release` | Engineer + Reviewer | `intake -> certify -> promote` OCI clean-room build + 6-Gate/5-Stage/NVE/`R~1.00` release into `DecoupledEngineRegistry` |

## Swarm B — Nested Dual-Loop Autonomous Materials Scientist (2 Base Flows + 1 Optional RSI Flow)

| Flow ID | Layer | Summary |
|---|---|---|
| `swarm_b_science_discovery` | **Outer Loop (Base)** | Domain-agnostic materials discovery: loads operational `swarm-b-*` skills, resolves MD + train engines (`read_only("./engines")`), runs deterministic 3-way physics triage (`CONVERGED_VERIFIED` \| `CALIBRATE_POTENTIAL` \| `REVISE_EXPERIMENT_OR_HYPOTHESIS`), and dispatches the inner loop only when the potential is unreliable |
| `swarm_b_potential_calibration` | **Inner Sub-Loop (Base)** | On-demand potential calibration: leak-free Bootstrap QBC retrieval + sub-second pure-FP32 Swarm A fine-tuning + 0-recompile hot-swap until ALL gates turn GREEN |
| `swarm_b_autoskill_distill` | Optional RSI Layer | Post-campaign skill distillation from verified observation graphs (decoupled from the base scientific loop) |

## Orchestration & Meta-Control (2 Flows)

| Flow ID | Role | Summary |
|---|---|---|
| `dual_swarm_root` | Dual-Swarm Coordinator | Connects Swarm B demand signals -> Compute-ROI Gate -> Swarm A -> Human-in-the-loop `Outworlder` `Face` |
| `meta_evolution` | Level-3 Controller | Bounded search/quota hyperparameter tuning with mandatory auto-rollback (strictly barred from `src/evomatter/judge/`) |
