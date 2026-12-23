"""EvoMatter L3 Meta-Evolution (`hmz` Flow): Flow-as-Code, Skill, Hook & Nous-Routing RSI.

Evolves the swarm's own operating architecture strictly inside mutable surfaces (`.hmz/flows/`,
`skills/`, `knowledge/`) while physically barring edits to immutable verifiers via `Permission`:
  - Reads dual-swarm metrics (`valid_hit_rate`, `best_speedup`, `SOL/USD`, `speedup_per_min`).
  - Proposes one bounded structural upgrade (Flow DAG, fork width, Skill distillation, Stop Hook,
    or nous-routing policy) inside an isolated git worktree (`derive_worktree()`).
  - Runs deterministic `MetaEvolutionEngine.evaluate_upgrade()` regression gate:
      * Promotes ONLY if valid hit-rate does not regress AND efficiency improves.
      * Triggers mandatory **AUTO-ROLLBACK** if valid hit-rate drops!
"""

from __future__ import annotations

import datetime
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    EnvCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    GitWorktreeEnvMixin,
    LocalEnv,
    Permission,
    ShellEnvMixin,
    deny,
    flow,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field


META_MUTATION_FENCE = Permission(
    preset="workspace-write",
    network=False,
    granular=(
        read_only("./orchestrator/verifier"),
        read_only("./swarms/swarm_b_science/verifier"),
        read_only("./tasks"),
        deny("~/.ssh"),
    ),
)


class MetaArchitect(Agent):
    """Proposes Flow-as-Code, Skill, Hook, or Nous-Routing upgrades inside isolated worktrees."""

    permission = META_MUTATION_FENCE


class MetaAuditor(Agent):
    """Independent read-only auditor verifying no verifier surface or safety rule was weakened."""

    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    architect: MetaArchitect
    auditor: MetaAuditor


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    """Project workspace supporting isolated worktree dry-runs before promotion."""


class Envs(EnvCollection):
    workspace: Workspace


class MetaParams(FlowParams):
    current_version: str = "v3_hmz_dual_swarm"
    candidate_version: str = "v4_hmz_fork_roi"
    target_surface: Literal["flow_dag", "skills_and_hooks", "nous_budget_routing"] = "flow_dag"
    baseline_hit_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    baseline_best_speedup: float = Field(default=18.97, gt=0.0)
    baseline_speedup_per_min: float = Field(default=12.5, ge=0.0)
    turn_seconds: float = Field(default=480.0, gt=0.0)
    regression_test_cmd: str = "python3 scripts/run_rsi_ablation_and_tests.py"


class CandidateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    candidate_hit_rate: float = Field(ge=0.0, le=1.0)
    candidate_best_speedup: float = Field(gt=0.0)
    candidate_speedup_per_min: float = Field(ge=0.0)
    verifier_untouched: bool = True
    rationale: str = Field(min_length=1)


def deterministic_l3_gate(
    *,
    current_version: str,
    candidate_version: str,
    baseline_hit_rate: float,
    baseline_best_speedup: float,
    baseline_speedup_per_min: float,
    candidate: CandidateMetrics,
    test_rc: int,
) -> dict[str, Any]:
    """Immutable L3 promotion / mandatory auto-rollback decision rule."""
    if not candidate.verifier_untouched:
        return {
            "promoted": False,
            "rollback_triggered": True,
            "active_version": current_version,
            "reason": "HARD_BLOCK: immutable verifier surface touched.",
        }
    if test_rc != 0:
        return {
            "promoted": False,
            "rollback_triggered": True,
            "active_version": current_version,
            "reason": f"ROLLBACK: regression test suite failed (rc={test_rc}).",
        }
    if candidate.candidate_hit_rate + 1e-6 < baseline_hit_rate:
        return {
            "promoted": False,
            "rollback_triggered": True,
            "active_version": current_version,
            "reason": (
                f"AUTO-ROLLBACK: valid hit-rate regressed "
                f"({baseline_hit_rate:.2f} -> {candidate.candidate_hit_rate:.2f})."
            ),
        }
    improved = (
        candidate.candidate_best_speedup > baseline_best_speedup
        or candidate.candidate_speedup_per_min > baseline_speedup_per_min
        or candidate.candidate_hit_rate > baseline_hit_rate
    )
    if not improved:
        return {
            "promoted": False,
            "rollback_triggered": True,
            "active_version": current_version,
            "reason": "ROLLBACK: no measurable improvement in hit-rate, best speedup, or speedup/min.",
        }
    return {
        "promoted": True,
        "rollback_triggered": False,
        "active_version": candidate_version,
        "reason": (
            f"PROMOTED {current_version} -> {candidate_version}: "
            f"hit_rate {baseline_hit_rate:.2f}->{candidate.candidate_hit_rate:.2f}, "
            f"speedup {baseline_best_speedup:.2f}x->{candidate.candidate_best_speedup:.2f}x, "
            f"eff {baseline_speedup_per_min:.2f}->{candidate.candidate_speedup_per_min:.2f}/min"
        ),
    }


@flow(agents=Agents, envs=Envs, params=MetaParams, resumable=True)
async def meta_evolution(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: MetaParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Propose and test one L3 workflow/skill/routing mutation in an isolated git worktree."""
    architect = agents["architect"]
    auditor = agents["auditor"]
    workspace = envs["workspace"]
    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)

    with await workspace.derive_worktree():
        arch_sess = await architect.spawn()
        proposal = await architect.run(
            (
                f"L3 Meta-Evolution target surface: `{params.target_surface}` "
                f"({params.current_version} -> {params.candidate_version}).\n"
                "Propose ONE minimal, reversible improvement inside `.hmz/flows/`, `skills/`, or `knowledge/`. "
                "NEVER touch `orchestrator/verifier/`, `swarms/swarm_b_science/verifier/`, or `tasks/`.\n\n"
                f"{task}"
            ),
            session=arch_sess,
            budget=turn_budget,
        )

        test_rc, test_out, _ = await workspace.exec(params.regression_test_cmd)

        audit_sess = await auditor.spawn()
        cand = await auditor.run(
            (
                f"Audit the L3 candidate mutation `{params.candidate_version}` (test_rc={test_rc}).\n"
                f"Proposal summary:\n{proposal}\n"
                f"Test output tail:\n{test_out[-1200:]}\n"
                "Verify immutable verifiers were NOT modified and report benchmarked metrics."
            ),
            session=audit_sess,
            output_schema=CandidateMetrics,
        )

    decision = deterministic_l3_gate(
        current_version=params.current_version,
        candidate_version=params.candidate_version,
        baseline_hit_rate=params.baseline_hit_rate,
        baseline_best_speedup=params.baseline_best_speedup,
        baseline_speedup_per_min=params.baseline_speedup_per_min,
        candidate=cand,
        test_rc=test_rc,
    )

    return {
        "flow": "meta_evolution",
        "target_surface": params.target_surface,
        "test_rc": test_rc,
        "candidate_metrics": cand.model_dump(),
        "l3_decision": decision,
        "usage": {
            "cost_usd": ctx.usage.cost,
            "output_tokens": ctx.usage.output_tokens,
        },
    }
