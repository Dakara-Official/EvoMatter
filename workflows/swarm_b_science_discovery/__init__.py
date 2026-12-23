"""Swarm B `science_discovery` (`hmz` Flow): Decoupled EvoScientist-Style Material Discovery."""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    BudgetExceeded,
    Env,
    EnvCollection,
    EnvPool,
    EnvPoolCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    ForkAgentMixin,
    GitWorktreeEnvMixin,
    GPUEnvMixin,
    GPUEnvPoolMixin,
    LocalEnv,
    Permission,
    SessionStartHookParams,
    SessionStartHookResult,
    ShellEnvMixin,
    StopHookParams,
    StopHookResult,
    deny,
    flow,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field


SCIENCE_DECOUPLED_FENCE = Permission(
    preset="workspace-write",
    network=False,
    granular=(
        read_only("./engines"),
        read_only("./src/evomatter/judge"),
        read_only("./tasks"),
        deny("~/.ssh"),
    ),
)

HYPOTHESIS_BRANCHES = {
    "solid_electrolyte": (
        "Branch A: Halide-doping barrier reduction (Li7PS6 -> Li6PS5Cl -> Li5PS4Cl2) & Van Hove hops > 2.5 A",
        "Branch B: Low-temperature (250-300 K) caged sub-diffusive crossover (beta < 0.75) & 100 ps convergence plan",
    ),
    "liquid_alloy": (
        "Branch A: 3500 K melt-quench -> 2000 K Ag25Pd75 / Ag50Pd50 / Ag75Pd25 diffusion sweep (3 seeds)",
        "Branch B: Partial RDF g_Ag-Ag / g_Ag-Pd / g_Pd-Pd short-range ordering & uncertainty audit",
    ),
}


class Scientist(Agent, ForkAgentMixin):
    permission = SCIENCE_DECOUPLED_FENCE


class PhysicsGrader(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    scientist: Scientist
    physics_grader: PhysicsGrader


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class ScienceNode(Env, ShellEnvMixin, FilesEnvMixin, GPUEnvMixin):
    gpu_count = 1


class ComputeFleet(EnvPool[ScienceNode], GPUEnvPoolMixin):
    max_gpu_count = 4
    total_gpu_count = 8


class Pools(EnvPoolCollection):
    fleet: ComputeFleet | None = None


class ScienceParams(FlowParams):
    target_chip: Literal["ascend_910", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    material_class: Literal["solid_electrolyte", "liquid_alloy"] = "solid_electrolyte"
    natoms: int = Field(default=416, ge=1)
    t_act: int = Field(default=4, ge=1, le=118)
    hypothesis_branches: int = Field(default=2, ge=1, le=2)
    turn_seconds: float = Field(default=600.0, gt=0.0)
    emit_demand_signals: bool = True


class PhysicsGradeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    passed: bool
    failed_criteria: list[str] = Field(default_factory=list)
    needs_faster_engine: bool = False
    requested_speedup_factor: float = 1.0
    summary: str = Field(min_length=1)


def load_science_memory_banner(repo_root: Path, target_chip: str, natoms: int, t_act: int) -> str:
    idx = repo_root / "knowledge" / "science_memory" / "observation_graph.json"
    lines = [
        f"[EvoMatter Swarm-B Scientific Memory | chip={target_chip} | envelope=(N={natoms}, T_act={t_act})]",
        "Decoupling Contract: NEVER modify engines/; resolve kernels via `evomatter registry`.",
        "Physics Rubric: NVE drift < 1e-3 eV/atom/ps, >=3 seeds with 95% CI, explicitly flag beta < 0.75.",
    ]
    if idx.exists():
        try:
            obs_list = json.loads(idx.read_text(encoding="utf-8")).get("observations", [])
            for k in [o for o in obs_list if o.get("memory_type") == "negative_lesson"]:
                lines.append(f"  - KILL GUARD {k.get('obs_id')}: {k.get('title')}")
            for f in [o for o in obs_list if o.get("memory_type") == "finding"][:4]:
                lines.append(f"  + OBS {f.get('obs_id')}: {f.get('title')}")
        except Exception:
            pass
    return "\n".join(lines)


def make_science_start_hook(banner: str):
    async def _on_start(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=banner)

    return _on_start


def make_antihallucination_stop_hook():
    async def _guard_science(params: StopHookParams) -> StopHookResult:
        text = (params.said or "").lower()
        has_uncertainty = any(k in text for k in ("ci", "confidence", "seed", "uncertainty"))
        has_physics = any(k in text for k in ("nve", "beta", "msd", "rdf", "arrhenius"))
        if (has_uncertainty and has_physics) or params.again >= 2:
            return StopHookResult()
        return StopHookResult(
            block=True,
            reason=(
                "Scientific integrity gate: report explicit multi-seed 95% CI AND physical regime checks "
                "(NVE drift, host/liquid MSD, and diffusive beta honesty for caged regimes)."
            ),
        )

    return _guard_science


def resolve_decoupled_engine_spec(target_chip: str, domain: str, natoms: int, t_act: int) -> dict[str, Any]:
    try:
        from evomatter.registry.engine_contract import DecoupledEngineRegistry

        spec = DecoupledEngineRegistry.default_verified_releases().resolve(
            chip=target_chip, domain=domain, natoms=natoms, t_act=t_act
        )
        if spec is not None:
            return spec.to_dict()
    except Exception:
        pass
    return {
        "engine_id": f"UNCOVERED_ENVELOPE({target_chip}/{domain}/N={natoms}/T={t_act})",
        "verified_sol_score": 0.0,
        "weight_agnostic": True,
    }


@flow(agents=Agents, envs=Envs, pools=Pools, params=ScienceParams, resumable=True)
async def swarm_b_science_discovery(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    pools: Pools,
    params: ScienceParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    state = ctx.state
    assert state is not None
    workspace = envs["workspace"]
    scientist, grader = agents["scientist"], agents["physics_grader"]

    engine_spec = resolve_decoupled_engine_spec(params.target_chip, "infer", params.natoms, params.t_act)
    banner = load_science_memory_banner(Path.cwd(), params.target_chip, params.natoms, params.t_act)
    scientist.on_session_start(make_science_start_hook(banner))
    scientist.on_stop(make_antihallucination_stop_hook())

    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)

    branch_outputs: list[str] = list(state["branch_outputs"]) if "branch_outputs" in state else []
    if not branch_outputs:
        base = await scientist.spawn()
        await scientist.run(
            f"MODE: PLAN for `{params.material_class}` on `{params.target_chip}` using weight-agnostic engine "
            f"`{engine_spec['engine_id']}` (SOL={engine_spec.get('verified_sol_score', 0.0)}).\n\n{task}",
            session=base,
            env=workspace,
            budget=turn_budget,
        )

        async def _explore_branch(hyp: str) -> str:
            fork_sess = await scientist.fork(base)
            with await workspace.derive_worktree():
                try:
                    return await scientist.run(
                        f"Execute hypothesis branch:\n{hyp}\n"
                        "Report NVE drift, host/liquid MSD, diffusive beta honesty, and 3-seed 95% CI.",
                        session=fork_sess,
                        budget=turn_budget,
                    )
                except BudgetExceeded as exc:
                    if not exc.own:
                        raise
                    return f"BUDGET_CAPPED({hyp})"

        branch_outputs = list(
            await asyncio.gather(*(_explore_branch(h) for h in HYPOTHESIS_BRANCHES[params.material_class][: params.hypothesis_branches]))
        )
        state["branch_outputs"] = branch_outputs

    pool_used = False
    fleet = pools["fleet"]
    if fleet is not None:
        async with fleet.acquire(gpu_count=1) as node:
            await node.exec("python3 -c \"print('SWARM_B_POOL_READY')\"")
            pool_used = True

    verdict = await grader.run(
        f"Grade Swarm-B `{params.material_class}` findings against P1..P6 Physics Rubric:\n" + "\n===\n".join(branch_outputs),
        session=await grader.spawn(),
        env=workspace,
        output_schema=PhysicsGradeVerdict,
    )

    emitted_signals: list[dict[str, Any]] = []
    sol_score = float(engine_spec.get("verified_sol_score", 0.0))
    if params.emit_demand_signals and (verdict.needs_faster_engine or sol_score < 0.90):
        sig = {
            "signal_id": f"CDS-HMZ-{params.target_chip.upper()}-N{params.natoms}-T{params.t_act}",
            "source_study": f"hmz:{params.material_class}",
            "target_chip": params.target_chip,
            "domain": "infer",
            "workload_envelope": {"natoms": params.natoms, "t_act": params.t_act, "material_class": params.material_class},
            "scientific_bottleneck": f"Swarm-B reflection flagged compute bottleneck on N={params.natoms}, T_act={params.t_act} (SOL={sol_score:.3f}).",
            "requested_speedup_factor": max(1.5, float(verdict.requested_speedup_factor)),
            "priority_dimension": "D1_MATH_ALGO_SYMMETRY" if params.natoms > 2000 else "D4_KERNEL_SRAM_ISA",
        }
        emitted_signals.append(sig)
        await workspace.write("evidence/compute_demand_queue.jsonl", (json.dumps(sig, ensure_ascii=False) + "\n").encode("utf-8"))

    return {
        "flow": "swarm_b_science_discovery",
        "target_chip": params.target_chip,
        "material_class": params.material_class,
        "resolved_engine": engine_spec["engine_id"],
        "branches_evaluated": len(branch_outputs),
        "pool_used": pool_used,
        "physics_grade": verdict.model_dump(),
        "emitted_demand_signals": emitted_signals,
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
