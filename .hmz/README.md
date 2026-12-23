# EvoMatter Humanize (`hmz`) Unified Dual-RSI Flows

This directory packages **Swarm A (Cross-Chip AI Infra RSI)**, **Swarm B (EvoScientist-Inspired Material Science RSI)**, the **Dual-Swarm ROI Root Coordinator**, and **L3 Meta-Evolution** as first-class project flows for [Humanize (`hmz`)](https://github.com/humanfia/humanize).

## Flows Included

| Flow Ref | Entry Point | Purpose & Key `hmz` Primitives |
|---|---|---|
| `@local/swarm_a_infra` | `.hmz/flows/swarm_a_infra/__init__.py:swarm_a_infra` | `Permission` immutable verifier fence, `on_session_start` EvoKernel KB/Kill-Ledger hook, `on_stop` parity gate, `agent.fork()` + `derive_worktree()` parallel D1..D5 search, alternating dual-model `flame_chase`, optional `EnvPool`, read-only `Reviewer` |
| `@local/swarm_b_science` | `.hmz/flows/swarm_b_science/__init__.py:swarm_b_science` | Weight-agnostic `DecoupledEngineRegistry` routing (`engines/` physically read-only!), `on_session_start` Observation Graph + `SCI-KILL-*` hook, anti-hallucination `on_stop` CI/beta gate, `agent.fork()` hypothesis tree, read-only `PhysicsGrader`, async `ComputeDemandSignal` emission |
| `@local/evomatter_root` | `.hmz/flows/evomatter_root/__init__.py:evomatter_root` | Hierarchical `load("@local/swarm_b_science")` + conditional `load("@local/swarm_a_infra")` gated by explicit Compute-ROI ($T_{\text{opt}} + T_{\text{MD,old}}/S < T_{\text{MD,old}}$), shared `EnvPool`, and `Outworlder` + custom zero-network HTML `Face` (`review_face.html`) |
| `@local/meta_evolution` | `.hmz/flows/meta_evolution/__init__.py:meta_evolution` | L3 Flow-as-Code / Skill / Hook / Nous-Routing mutation in isolated `derive_worktree()` with immutable verifier lock and mandatory **AUTO-ROLLBACK** on hit-rate regression |

## Running with Humanize (`hmz`, Python >= 3.13 / Linux or WSL2)

```bash
# Install Humanize CLI
uv tool install --python '>=3.13' 'hmz[tui,web]'

# 1. Run decoupled Swarm B Material Science Discovery
hmz run -f @local/swarm_b_science \
  -a scientist=codex/gpt-6.3-astra:high \
  -a physics_grader=claude/claude-opus-5:high \
  -p target_chip=ascend_910 -p material_class=solid_electrolyte \
  -p budget.cost=10 "Quantify Li+ Arrhenius transport and halide doping in argyrodite electrolytes"

# 2. Run Swarm A Cross-Chip Acceleration Sprint (Fork + Flame-Chase + Review)
hmz run -f @local/swarm_a_infra \
  -a first_chaser=antigravity/gemini-4-neon:xhigh \
  -a second_chaser=codex/gpt-6.3-astra:max \
  -a reviewer=claude/claude-opus-5:high \
  -p chip=ascend_910 -p domain=infer -p target_task=ascend_infer_li6ps5cl_3328 \
  -p budget.duration=2h "Accelerate N=3,328 supercell inference below 3.0 ms/step"

# 3. Run Unified Dual-Swarm Root Coordinator (with Compute-ROI & Expert Face Gate)
hmz run -f @local/evomatter_root \
  -a infra_first=antigravity/gemini-4-neon:xhigh \
  -a infra_second=codex/gpt-6.3-astra:max \
  -a scientist=codex/gpt-6.3-astra:high \
  -a reviewer=claude/claude-opus-5:high \
  -p target_chip=ascend_910 -p natoms=3328 -p budget.cost=25 \
  "Investigate 100 ps room-temperature Br/Cl co-doping in 4x4x4 argyrodite supercell"

# 4. Run L3 Meta-Evolution Cycle (auto-rollback protected)
hmz run -f @local/meta_evolution \
  -a architect=antigravity/gemini-4-neon:xhigh \
  -a auditor=codex/gpt-6.3-astra:high \
  -p target_surface=skills_and_hooks -p budget.cost=5 \
  "Distill new stop-hook guards and fork width tuning from recent Ascend 910 traces"
```

## Offline Protocol & Behavioral Verification

All 4 flows, `hmz.toml` manifests, `Permission` verifier locks, `on_stop` anti-hallucination hooks, `agent.fork()` + `derive_worktree()` isolation, Compute-ROI gating, `Outworlder` `review_face.html` contract, and L3 Auto-Rollback are verified automatically by:

```bash
python3 tests/test_hmz_flows.py
python3 scripts/run_rsi_ablation_and_tests.py
```
