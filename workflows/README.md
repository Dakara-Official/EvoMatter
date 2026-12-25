# EvoMatter Humanize (`hmz`) Flowverse (`workflows/`)

This directory is an official [Humanize (`hmz`)](https://github.com/humanfia/humanize) **Flowverse** (`type = "flowverse"`), structurally aligned 1:1 with `NVlabs/kda` and `RSIBench-Infra` while unifying **Swarm A (Cross-Chip AI Infra)** and **Swarm B (Decoupled Material Science)** on a single runtime.

## Catalog (9 Production Flows)

### Swarm A — Cross-Chip AI Infra RSI (MLIP Whole-Engine RSI × `RSIBench-Infra`)
1. `swarm_a_whole_engine_diagnosis`: Whole-engine **Profile → Scan (D1–D5 SOL Roofline & Flamegraph) → Freeze** for analytic forces, kernel fusion, batched MD, and fused native training with cross-model SHA-256 review.
2. `swarm_a_daily_meeting`: Parallel dual-model brainstorm (`ideator_a` + `ideator_b`) filtered by EvoKernel Kill Ledger → ranked Cell briefs.
3. `swarm_a_flame_chase`: Shared-prefix `agent.fork()` + `derive_worktree()` parallel D1..D5 search → alternating dual-model flame-chase → `evomatter submit` → read-only review.
4. `swarm_a_ralph_loop`: Offline single-nous deep kernel sprint (`resumable=True`, fresh session per round, `on_stop` parity gate).
5. `swarm_a_cleanroom_release`: RSIBench-Infra Deliver-Before-Optimize **Intake → OCI Clean-Room Certify (6-Gate parity, NVE, R≈1.00) → Promote** into `DecoupledEngineRegistry`, releasing verified `REPORT.md` & `NEXT_STEPS.md`.

### Swarm B — Autonomous Material Science RSI (`EvoScientist`, Weight-Agnostic Decoupled)
6. `swarm_b_science_discovery`: Dual-mode `PLAN / REFLECTION` with `read_only("./engines")` decoupling fence, `evomatter registry` routing, forked hypotheses, anti-hallucination `on_stop` CI/beta gate, read-only `PhysicsGrader`, and async `ComputeDemandSignal` emission.
7. `swarm_b_autoskill_distill`: Distills verified Observation Graph chains into validated `skills/science-*/SKILL.md` protocols gated by `PhysicsGrader`.

### Meta & Top-Level Orchestration
8. `dual_swarm_root`: Composes `swarm_b_science_discovery` → evaluates Compute-ROI ($T_{\text{opt}} + T_{\text{MD,old}}/S < T_{\text{MD,old}}$) → conditionally invokes `swarm_a_flame_chase` on shared `EnvPool` → optional `Outworlder` custom zero-network HTML `Face` (`review_face.html`).
9. `meta_evolution`: L3 Flow-as-Code / Skill / Hook / Nous-Routing mutation in isolated `derive_worktree()` with immutable judge lock and mandatory **AUTO-ROLLBACK** on hit-rate regression.

## Quickstart (`hmz`, Python >= 3.13 / Linux or WSL2)

```bash
uv tool install --python '>=3.13' 'hmz[tui,web]'
hmz flowverse add ./workflows

# Run decoupled Swarm B -> Compute-ROI -> conditional Swarm A + Expert Face Gate
hmz run -f dual_swarm_root \
  -a infra_first=antigravity/gemini-4-neon:xhigh \
  -a infra_second=codex/gpt-6.3-astra:max \
  -a scientist=codex/gpt-6.3-astra:high \
  -a reviewer=antigravity/gemini-4-neon:high \
  -p target_chip=ascend_910 -p natoms=3328 -p budget.cost=25 \
  "Investigate 100 ps room-temperature Br/Cl co-doping in 4x4x4 argyrodite supercell"
```
