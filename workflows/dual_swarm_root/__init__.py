"""EvoMatter `dual_swarm_root` (`hmz` Flow): Decoupled Dual-Swarm Coordinator + Compute-ROI + Outworlder Face."""

from __future__ import annotations

import datetime
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    Env,
    EnvCollection,
    EnvPool,
    EnvPoolCollection,
    Face,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    ForkAgentMixin,
    GitWorktreeEnvMixin,
    GPUEnvMixin,
    GPUEnvPoolMixin,
    LocalEnv,
    Markdown,
    Outworlder,
    OutworlderAway,
    Permission,
    ShellEnvMixin,
    Table,
    deny,
    flow,
    load,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field

from evomatter.registry.engine_contract import evaluate_compute_roi

EXPERT_FACE = Face.file("review_face.html", title="EvoMatter Expert Gate")


class InfraChaser(Agent, ForkAgentMixin):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./src/evomatter/judge"), read_only("./tasks"), deny("~/.ssh")),
    )


class ScienceWorker(Agent, ForkAgentMixin):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./engines"), read_only("./src/evomatter/judge"), read_only("./tasks"), deny("~/.ssh")),
    )


class IndependentReviewer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    infra_first: InfraChaser
    infra_second: InfraChaser
    scientist: ScienceWorker
    reviewer: IndependentReviewer
    expert: Outworlder


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class AccelNode(Env, ShellEnvMixin, FilesEnvMixin, GPUEnvMixin):
    gpu_count = 1


class ComputeFleet(EnvPool[AccelNode], GPUEnvPoolMixin):
    max_gpu_count = 4
    total_gpu_count = 8


class Pools(EnvPoolCollection):
    fleet: ComputeFleet | None = None


class RootParams(FlowParams):
    target_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    material_class: Literal["solid_electrolyte", "liquid_alloy"] = "solid_electrolyte"
    natoms: int = Field(default=3328, ge=1)
    t_act: int = Field(default=4, ge=1, le=118)
    estimated_opt_seconds: float = Field(default=900.0, gt=0.0)
    estimated_baseline_md_seconds: float = Field(default=3600.0, gt=0.0)
    swarm_a_budget_seconds: float = Field(default=1200.0, gt=0.0)
    swarm_b_budget_seconds: float = Field(default=1200.0, gt=0.0)
    ask_expert: bool = True


class ExpertVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["approve", "revise", "hold"] = "approve"
    record_as_kill_lesson: bool = False
    notes: str = ""


@flow(agents=Agents, envs=Envs, pools=Pools, params=RootParams, resumable=True)
async def dual_swarm_root(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    pools: Pools,
    params: RootParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    state = ctx.state
    assert state is not None
    workspace = envs["workspace"]
    fleet = getattr(pools, "fleet", None)
    shared_pools = {"fleet": fleet} if fleet is not None else {}

    # 1. Run decoupled Swarm B
    swarm_b_flow = load("swarm_b_science_discovery")
    science_result = await swarm_b_flow(
        task,
        agents={"scientist": agents["scientist"], "physics_grader": agents["reviewer"]},
        envs={"workspace": workspace},
        pools=shared_pools,
        params={
            "target_chip": params.target_chip,
            "material_class": params.material_class,
            "natoms": params.natoms,
            "t_act": params.t_act,
            "emit_demand_signals": True,
        },
        budget=Budget(duration=datetime.timedelta(seconds=params.swarm_b_budget_seconds)),
    )
    state["science_done"] = True

    # 2. Evaluate Compute-ROI on emitted ComputeDemandSignal(s)
    demand_signals = science_result.get("emitted_demand_signals", [])
    swarm_a_result: dict[str, Any] | None = None
    roi_summary = "No ComputeDemandSignal emitted; Swarm A remained decoupled and idle."

    if demand_signals:
        top_sig = demand_signals[0]
        profitable, _saved, roi_summary = evaluate_compute_roi(
            estimated_opt_seconds=params.estimated_opt_seconds,
            baseline_science_seconds=params.estimated_baseline_md_seconds,
            requested_speedup_factor=float(top_sig.get("requested_speedup_factor", 2.0)),
        )
        if profitable:
            swarm_a_flow = load("swarm_a_flame_chase")
            swarm_a_result = await swarm_a_flow(
                f"Respond to async ComputeDemandSignal `{top_sig['signal_id']}`: {top_sig['scientific_bottleneck']}",
                agents={
                    "first_chaser": agents["infra_first"],
                    "second_chaser": agents["infra_second"],
                    "reviewer": agents["reviewer"],
                },
                envs={"workspace": workspace},
                pools=shared_pools,
                params={
                    "chip": params.target_chip,
                    "domain": top_sig.get("domain", "infer"),
                    "target_task": f"{params.target_chip}_{top_sig.get('domain', 'infer')}_n{params.natoms}",
                    "fork_width": 2,
                    "chase_rounds": 1,
                },
                budget=Budget(duration=datetime.timedelta(seconds=params.swarm_a_budget_seconds)),
            )
            state["infra_triggered"] = True

    # 3. Optional Human-in-the-Loop Outworlder Gate with custom HTML Face
    expert_outcome: dict[str, Any] = {"decision": "unattended_auto_pass", "record_as_kill_lesson": False, "notes": ""}
    if params.ask_expert:
        expert = agents["expert"]
        asking = await expert.spawn(face=EXPERT_FACE)
        rows = (
            ("Swarm B Engine", str(science_result.get("resolved_engine", "--"))),
            ("Physics Grade Passed", str(science_result.get("physics_grade", {}).get("passed", False))),
            ("Demand Signals", str(len(demand_signals))),
            ("ROI Decision", roi_summary),
            ("Swarm A Triggered", "yes" if swarm_a_result else "no"),
        )
        try:
            verdict = await expert.run(
                "Review Dual-Swarm scientific & compute-ROI outcome before persisting to long-term memory?",
                session=asking,
                output_schema=ExpertVerdict,
                context=(
                    Markdown(title="Campaign Task", text=task),
                    Table(title="Dual-Swarm Summary", columns=("Metric", "Value"), rows=rows),
                ),
            )
            expert_outcome = verdict.model_dump()
        except OutworlderAway:
            expert_outcome = {
                "decision": "away_deferred",
                "record_as_kill_lesson": False,
                "notes": "No human operator connected; preserved verified artifacts safely.",
            }

    return {
        "flow": "dual_swarm_root",
        "roi_summary": roi_summary,
        "swarm_b_result": science_result,
        "swarm_a_result": swarm_a_result,
        "expert_verdict": expert_outcome,
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
