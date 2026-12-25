# Foundational Science Harnesses (`science/experiments/`)

Shared MD utilities and foundational Ascend 910 / cross-silicon science runners used across EvoMatter:

- [`run_swarm_b_science.py`](./run_swarm_b_science.py) — Shared trajectory exporter (`export_compact_trajectory`), batch prep (`prep_batch`), least-squares energy bias calibration (`calibrate_out_bias_least_squares`), split evaluator (`evaluate_split`), and foundational `Li6PS5Cl` / `AgPd` runner.
- [`run_halide_doping_v8.py`](./run_halide_doping_v8.py) — 3-phase argyrodite halide-doping study (`Li7PS6 -> Li6PS5Cl -> Li5PS4Cl2`) on native Ascend C `v8_AscendC`.
- [`run_agpd_liquid_2000k.py`](./run_agpd_liquid_2000k.py) — Liquid `AgPd` 2000 K composition & partial RDF study on Ascend 910.
- [`run_long_horizon_science.py`](./run_long_horizon_science.py) — 5k-step PBEsol fine-tuning and multi-temperature `Li6PS5Cl` long-horizon discovery harness.

For the flagship Dual-Domain Iterative FT⇄MD Convergence loops, E2E Dual-Swarm orchestrator, and Ascend 910B4 verification suite, see [`scripts/`](../../scripts/). For the Wave 1–11 RTX PRO 6000 discovery campaigns, see [`scripts/campaigns/`](../../scripts/campaigns/README.md).
