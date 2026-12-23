"""EvoMatter `meta_evolution` (`hmz` Flow): L3 Flow-as-Code, Skill, Hook & Nous-Routing RSI."""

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
        read_only("./src/evomatter/judge"),
        read_only("./tasks"),
        deny("~/.ssh"),
    ),
)


class MetaArchitect(Agent):
    permission = META_MUTATION_FENCE


class MetaAuditor(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    architect: MetaArchitect
    auditor: MetaAuditor


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class MetaParams(FlowParams):
    current_version: str = "v3_kda_hmz_flowverse"
    candidate_version: str = "v4_kda_hmz_adaptive_fork"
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
    if not candidate.verifier_untouched:
        return {"promoted": False, "rollback_triggered": True, "active_version": current_version, "reason": "HARD_BLOCK: immutable judge surface touched."}
    if test_rc != 0:
        return {"promoted": False, "rollback_triggered": True, "active_version": current_version, "reason": f"ROLLBACK: regression test suite failed (rc={test_rc})."}
    if candidate.candidate_hit_rate + 1e-6 < baseline_hit_rate:
        return {
            "promoted": False,
            "rollback_triggered": True,
            "active_version": current_version,
            "reason": f"AUTO-ROLLBACK: valid hit-rate regressed ({baseline_hit_rate:.2f} -> {candidate.candidate_hit_rate:.2f}).",
        }
    improved = (
        candidate.candidate_best_speedup > baseline_best_speedup
        or candidate.candidate_speedup_per_min > baseline_speedup_per_min
        or candidate.candidate_hit_rate > baseline_hit_rate
    )
    if not improved:
        return {"promoted": False, "rollback_triggered": True, "active_version": current_version, "reason": "ROLLBACK: no measurable improvement."}
    return {
        "promoted": True,
        "rollback_triggered": False,
        "active_version": candidate_version,
        "reason": f"PROMOTED {current_version} -> {candidate_version}",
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
    architect, auditor, workspace = agents["architect"], agents["auditor"], envs["workspace"]
    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)

    with await workspace.derive_worktree():
        proposal = await architect.run(
            f"L3 Meta-Evolution target surface: `{params.target_surface}` ({params.current_version} -> {params.candidate_version}).\n"
            "Mutate ONLY `workflows/`, `skills/`, or `knowledge/`. NEVER touch `src/evomatter/judge/` or `tasks/`.\n\n"
            f"{task}",
            session=await architect.spawn(),
            budget=turn_budget,
        )
        test_rc, test_out, _ = await workspace.exec(params.regression_test_cmd)
        cand = await auditor.run(
            f"Audit L3 candidate `{params.candidate_version}` (test_rc={test_rc}):\n{proposal}\n{test_out[-1200:]}",
            session=await auditor.spawn(),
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
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
