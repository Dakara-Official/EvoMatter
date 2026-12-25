"""Swarm B Outer Loop (`swarm_b_science_discovery`): Option-C Autonomous Materials Scientist.

Base solid architecture (RSI-free core first):
  - Domain-agnostic: accepts ANY materials science goal (solid electrolytes, molecular liquids,
    liquid alloys, solid-solid interfaces, or custom user tasks) — no hardcoded 2-material dict.
  - Operational Skills: actively injects `skills/swarm-b-scientific-planning/SKILL.md`,
    `skills/swarm-b-md-execution/SKILL.md`, and `skills/swarm-b-physics-triage/SKILL.md` into
    each role's session start hook.
  - Decoupled Engine Resolution: resolves BOTH verified MD/infer AND training engines from
    `DecoupledEngineRegistry` under strict `read_only("./engines")` isolation.
  - Nested 3-Way Triage Loop:
      1. `CONVERGED_VERIFIED`              -> auto-early-stop & deliver verified findings.
      2. `CALIBRATE_POTENTIAL`             -> invokes inner sub-flow `swarm_b_potential_calibration`
                                              to fix MLIP accuracy/uncertainty/bonds, then resumes.
      3. `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> stays in Outer Loop (no wasted fine-tuning!) to
                                              extend MD horizon, adjust dt/T, add seeds, or revise
                                              falsified hypotheses.
"""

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
    load,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evomatter.swarm_b.tools import (
    tool_load_role_skill,
    tool_resolve_engines,
    tool_verify_artifacts,
)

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
    target_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] = "nvidia_cuda"
    material_class: str = "solid_electrolyte"
    natoms: int = Field(default=416, ge=1)
    t_act: int = Field(default=4, ge=1, le=118)
    hypothesis_branches: int = Field(default=2, ge=1, le=4)
    max_rounds: int = Field(default=3, ge=1, le=8)
    max_calibration_iters: int = Field(default=4, ge=1, le=10)
    enable_inner_calibration: bool = True
    run_dir: str = ".runs/swarm_b"
    turn_seconds: float = Field(default=600.0, gt=0.0)
    emit_demand_signals: bool = True


class PhysicsGradeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    passed: bool
    triage_decision: Literal[
        "CONVERGED_VERIFIED",
        "CALIBRATE_POTENTIAL",
        "REVISE_EXPERIMENT_OR_HYPOTHESIS",
    ] | None = None
    failed_criteria: list[str] = Field(default_factory=list)
    revision_action: str = ""
    needs_faster_engine: bool = False
    requested_speedup_factor: float = 1.0
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _infer_triage_if_omitted(self) -> "PhysicsGradeVerdict":
        if self.triage_decision is None:
            self.triage_decision = "CONVERGED_VERIFIED" if self.passed else "REVISE_EXPERIMENT_OR_HYPOTHESIS"
        return self


def build_scientist_skill_banner(
    repo_root: Path,
    target_chip: str,
    natoms: int,
    t_act: int,
    engines: dict[str, Any],
) -> str:
    """Load operational Swarm B planning + MD execution SKILL.md handbooks (NOT souvenir cards)."""
    md_id = engines["md_engine"]["engine_id"]
    tr_id = engines["train_engine"]["engine_id"]
    planning_skill = tool_load_role_skill(repo_root, "planner")
    md_skill = tool_load_role_skill(repo_root, "experimenter")
    sections = [
        f"[EvoMatter Swarm-B Base Scientist | chip={target_chip} | envelope=(N={natoms}, T_act={t_act})]",
        f"Resolved Engines: md=`{md_id}` | train=`{tr_id}` (weight-agnostic, 0 recompiles).",
        "Decoupling Contract: NEVER modify `engines/` or `src/evomatter/judge/`; use `evomatter sb` tools.",
    ]
    if planning_skill:
        sections.append("--- OPERATIONAL SKILL: swarm-b-scientific-planning ---\n" + planning_skill)
    if md_skill:
        sections.append("--- OPERATIONAL SKILL: swarm-b-md-execution ---\n" + md_skill)
    return "\n\n".join(sections)


def build_grader_skill_banner(repo_root: Path, run_dir: str) -> str:
    triage_skill = tool_load_role_skill(repo_root, "critic")
    header = (
        f"[EvoMatter Swarm-B Physics Critic | run_dir={run_dir}]\n"
        "Run `evomatter sb check-physics` on disk artifacts; classify into "
        "CONVERGED_VERIFIED | CALIBRATE_POTENTIAL | REVISE_EXPERIMENT_OR_HYPOTHESIS."
    )
    return f"{header}\n\n{triage_skill}".strip() if triage_skill else header


def make_science_start_hook(banner: str):
    async def _on_start(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=banner)

    return _on_start


def make_antihallucination_stop_hook(run_dir: Path | None = None):
    """Verify concrete physics/uncertainty reporting AND on-disk artifacts when a run_dir is initialized."""

    async def _guard_science(params: StopHookParams) -> StopHookResult:
        text = (params.said or "").lower()
        has_uncertainty = any(k in text for k in ("ci", "confidence", "seed", "uncertainty", "sigma_f"))
        has_physics = any(k in text for k in ("nve", "beta", "msd", "rdf", "arrhenius", "intact", "f_rmse"))

        artifact_err = ""
        if run_dir is not None and (run_dir / "campaign_spec.json").is_file():
            art = tool_verify_artifacts(run_dir)
            if not art["ok"]:
                artifact_err = f" On-disk artifact check failed: {art['errors']}."

        if (has_uncertainty and has_physics and not artifact_err) or params.again >= 2:
            return StopHookResult()
        return StopHookResult(
            block=True,
            reason=(
                "Scientific integrity gate: report explicit multi-seed uncertainty (95% CI or sigma_F) "
                "AND verified physical regime checks (NVE drift, bonding/framework MSD, RDF, or diffusive beta)."
                + artifact_err
            ),
        )

    return _guard_science


def resolve_decoupled_engine_spec(target_chip: str, domain: str, natoms: int, t_act: int) -> dict[str, Any]:
    engines = tool_resolve_engines(target_chip=target_chip, natoms=natoms, t_act=t_act)
    return engines["train_engine"] if domain == "train" else engines["md_engine"]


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

    repo_root = Path.cwd()
    engines = tool_resolve_engines(target_chip=params.target_chip, natoms=params.natoms, t_act=params.t_act)
    md_spec = engines["md_engine"]
    tr_spec = engines["train_engine"]

    scientist_banner = build_scientist_skill_banner(repo_root, params.target_chip, params.natoms, params.t_act, engines)
    grader_banner = build_grader_skill_banner(repo_root, params.run_dir)
    scientist.on_session_start(make_science_start_hook(scientist_banner))
    scientist.on_stop(make_antihallucination_stop_hook(repo_root / params.run_dir))
    grader.on_session_start(make_science_start_hook(grader_banner))

    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)
    base_sess = await scientist.spawn()

    pool_used = False
    fleet = pools["fleet"]
    if fleet is not None:
        async with fleet.acquire(gpu_count=1) as node:
            await node.exec("python3 -c \"print('SWARM_B_POOL_READY')\"")
            pool_used = True

    active_checkpoint = "pretrained-dev.pt"
    rounds_trace: list[dict[str, Any]] = list(state["rounds_trace"]) if "rounds_trace" in state else []
    calibration_runs: list[dict[str, Any]] = list(state["calibration_runs"]) if "calibration_runs" in state else []
    revision_context = ""
    last_verdict: PhysicsGradeVerdict | None = None
    total_branches = 0

    for round_idx in range(len(rounds_trace) + 1, params.max_rounds + 1):
        plan_prompt = (
            f"OUTER ROUND {round_idx}/{params.max_rounds} — MODE: PLAN for domain `{params.material_class}` "
            f"on `{params.target_chip}` using md_engine=`{md_spec['engine_id']}` (SOL={md_spec.get('verified_sol_score', 0.0)}) "
            f"and train_engine=`{tr_spec['engine_id']}`, active checkpoint=`{active_checkpoint}`.\n"
            f"Use `evomatter sb init-campaign` on Round 1 to freeze `campaign_spec.json` (L >= 2*r_skin, safe dt).\n"
            + (f"Previous round triage feedback to incorporate:\n{revision_context}\n" if revision_context else "")
            + f"\nScientific Goal:\n{task}"
        )
        await scientist.run(plan_prompt, session=base_sess, env=workspace, budget=turn_budget)

        # Round 1 can fork parallel hypothesis branches; subsequent revision rounds focus on the targeted fix
        n_branches = params.hypothesis_branches if round_idx == 1 else 1

        async def _explore_branch(branch_idx: int) -> str:
            fork_sess = await scientist.fork(base_sess)
            with await workspace.derive_worktree():
                try:
                    return await scientist.run(
                        f"Execute Outer Round {round_idx} Experiment Branch {branch_idx}/{n_branches} "
                        f"(checkpoint=`{active_checkpoint}`, engine=`{md_spec['engine_id']}`).\n"
                        "Run real MD / DFT evaluation, write `metrics.json`, run `evomatter sb check-physics`, "
                        "and report NVE drift, structure/bonding integrity, uncertainty (95% CI & sigma_F), and diffusive beta.",
                        session=fork_sess,
                        budget=turn_budget,
                    )
                except BudgetExceeded as exc:
                    if not exc.own:
                        raise
                    return f"BUDGET_CAPPED(round={round_idx}, branch={branch_idx})"

        branch_outputs = list(await asyncio.gather(*(_explore_branch(i + 1) for i in range(n_branches))))
        total_branches += len(branch_outputs)

        verdict = await grader.run(
            f"Run 3-way physics triage on Outer Round {round_idx} (`{params.material_class}`, checkpoint=`{active_checkpoint}`).\n"
            "Classify strictly as CONVERGED_VERIFIED, CALIBRATE_POTENTIAL, or REVISE_EXPERIMENT_OR_HYPOTHESIS:\n"
            + "\n===\n".join(branch_outputs),
            session=await grader.spawn(),
            env=workspace,
            output_schema=PhysicsGradeVerdict,
        )
        last_verdict = verdict
        round_entry: dict[str, Any] = {
            "round": round_idx,
            "checkpoint": active_checkpoint,
            "branches_evaluated": len(branch_outputs),
            "verdict": verdict.model_dump(),
            "triggered_calibration": False,
        }

        if verdict.triage_decision == "CONVERGED_VERIFIED":
            rounds_trace.append(round_entry)
            state["rounds_trace"] = rounds_trace
            break

        if verdict.triage_decision == "CALIBRATE_POTENTIAL" and params.enable_inner_calibration:
            round_entry["triggered_calibration"] = True
            cal_flow = load("swarm_b_potential_calibration")
            cal_res = await cal_flow(
                f"Calibrate MLIP for `{params.material_class}` after Outer Round {round_idx} failures "
                f"{verdict.failed_criteria}: {verdict.summary}",
                agents={"calibrator": scientist, "physics_judge": grader},
                envs={"workspace": workspace},
                params={
                    "target_chip": params.target_chip,
                    "domain": params.material_class,
                    "natoms": params.natoms,
                    "t_act": params.t_act,
                    "max_iters": params.max_calibration_iters,
                    "run_dir": params.run_dir,
                    "initial_checkpoint": active_checkpoint,
                },
                budget=turn_budget,
            )
            calibration_runs.append(cal_res)
            active_checkpoint = str(cal_res.get("calibrated_checkpoint_id") or active_checkpoint)
            round_entry["calibration_summary"] = {
                "converged": cal_res.get("converged"),
                "iters_executed": cal_res.get("iters_executed"),
                "calibrated_checkpoint_id": active_checkpoint,
                "final_decision": cal_res.get("final_decision"),
            }
            rounds_trace.append(round_entry)
            state["rounds_trace"] = rounds_trace
            state["calibration_runs"] = calibration_runs

            if cal_res.get("converged"):
                # Inner calibration achieved ALL GREEN on both potential and MD verification!
                last_verdict = PhysicsGradeVerdict(
                    passed=True,
                    triage_decision="CONVERGED_VERIFIED",
                    failed_criteria=[],
                    needs_faster_engine=verdict.needs_faster_engine,
                    requested_speedup_factor=verdict.requested_speedup_factor,
                    summary=f"Converged via inner potential calibration ({cal_res.get('iters_executed')} iters, ckpt={active_checkpoint}).",
                )
                break

            revision_context = (
                f"Inner calibration completed with checkpoint `{active_checkpoint}` "
                f"(decision={cal_res.get('final_decision')}). Re-verify outer scientific hypothesis."
            )
            continue

        # REVISE_EXPERIMENT_OR_HYPOTHESIS -> stay in Outer Loop (NO wasteful fine-tuning!)
        rounds_trace.append(round_entry)
        state["rounds_trace"] = rounds_trace
        revision_context = (
            f"Outer triage requested REVISE_EXPERIMENT_OR_HYPOTHESIS (action={verdict.revision_action or 'revise_protocol'}, "
            f"failed={verdict.failed_criteria}): {verdict.summary}"
        )

    assert last_verdict is not None
    emitted_signals: list[dict[str, Any]] = []
    sol_score = float(md_spec.get("verified_sol_score", 0.0))
    if params.emit_demand_signals and (last_verdict.needs_faster_engine or sol_score < 0.90):
        sig = {
            "signal_id": f"CDS-HMZ-{params.target_chip.upper()}-N{params.natoms}-T{params.t_act}",
            "source_study": f"hmz:{params.material_class}",
            "target_chip": params.target_chip,
            "domain": "infer",
            "workload_envelope": {"natoms": params.natoms, "t_act": params.t_act, "material_class": params.material_class},
            "scientific_bottleneck": f"Swarm-B reflection flagged compute bottleneck on N={params.natoms}, T_act={params.t_act} (SOL={sol_score:.3f}).",
            "requested_speedup_factor": max(1.5, float(last_verdict.requested_speedup_factor)),
            "priority_dimension": "D1_MATH_ALGO_SYMMETRY" if params.natoms > 2000 else "D4_KERNEL_SRAM_ISA",
        }
        emitted_signals.append(sig)
        await workspace.write("evidence/compute_demand_queue.jsonl", (json.dumps(sig, ensure_ascii=False) + "\n").encode("utf-8"))

    return {
        "flow": "swarm_b_science_discovery",
        "target_chip": params.target_chip,
        "material_class": params.material_class,
        "resolved_engine": md_spec["engine_id"],
        "resolved_train_engine": tr_spec["engine_id"],
        "skills_loaded": ["swarm-b-scientific-planning", "swarm-b-md-execution", "swarm-b-physics-triage"],
        "outer_rounds_executed": len(rounds_trace),
        "calibration_runs_triggered": len(calibration_runs),
        "final_checkpoint": active_checkpoint,
        "branches_evaluated": total_branches,
        "pool_used": pool_used,
        "physics_grade": last_verdict.model_dump(),
        "rounds_trace": rounds_trace,
        "emitted_demand_signals": emitted_signals,
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
