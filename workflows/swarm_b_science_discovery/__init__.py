"""Swarm B Outer Loop (`swarm_b_science_discovery`): Option-C Autonomous Materials Scientist.

Built natively on real Humanize (`hmz>=0.4.5`) runtime semantics:
  - Flow-native `skills` declaration (`swarm-b-scientific-planning`, `swarm-b-md-execution`,
    `swarm-b-physics-triage`) + `SessionStart` injection.
  - Native `ReflectiveTool` bindings (`sb_init_campaign`, `sb_resolve_engines`,
    `sb_run_silicon_md`, `sb_check_physics`, `sb_verify_artifacts`, `sb_export_report`)
    so any Humanize harness calls the exact same verified GPU/NPU silicon runners & judges.
  - Exact `hmz 0.4.5` contracts: `pools.get("fleet")`, `exec([argv...])`, `derive_worktree()`
    with safe non-git fallback (`derive_subdir` / direct workspace when running outside git),
    and `async with` for `Deriving[Env]`.
  - Nested 3-Way Triage Loop:
      1. `CONVERGED_VERIFIED`              -> auto-early-stop & export evidence-bound report.
      2. `CALIBRATE_POTENTIAL`             -> loads & executes `swarm_b_potential_calibration`
                                              with `calibrator` + `physics_judge`, then resumes.
      3. `REVISE_EXPERIMENT_OR_HYPOTHESIS` -> iterates in Outer Loop (ZERO wasted fine-tuning!).
"""

from __future__ import annotations

import asyncio
import datetime
import json
from contextlib import asynccontextmanager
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

from evomatter.swarm_b.hmz_tools import build_hmz_swarm_b_tools
from evomatter.swarm_b.tools import (
    tool_load_role_skill,
    tool_resolve_engines,
    tool_verify_artifacts,
)

_HMZ_TOOLS = build_hmz_swarm_b_tools()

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
    skills = ("swarm-b-scientific-planning", "swarm-b-md-execution", "swarm-b-active-calibration")
    tools = _HMZ_TOOLS["scientist"] + tuple(
        t for t in _HMZ_TOOLS["calibrator"]
        if t.name not in {x.name for x in _HMZ_TOOLS["scientist"]}
    )


class PhysicsGrader(Agent):
    permission = Permission(preset="read-only", network=False)
    skills = ("swarm-b-physics-triage",)
    tools = _HMZ_TOOLS["critic"]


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
    calibration_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] | None = None
    material_class: str = "solid_electrolyte"
    natoms: int = Field(default=416, ge=1)
    t_act: int = Field(default=4, ge=1, le=118)
    n_replicas: int = Field(default=4, ge=1, le=64)
    hypothesis_branches: int = Field(default=2, ge=1, le=4)
    max_rounds: int = Field(default=3, ge=1, le=8)
    max_calibration_iters: int = Field(default=4, ge=1, le=10)
    pool_size: int = Field(default=240, ge=1)
    enable_inner_calibration: bool = True
    use_worktree_branches: bool = False
    run_dir: str = ".runs/swarm_b"
    initial_checkpoint: str = "pretrained-dev.pt"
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


@asynccontextmanager
async def _branch_env(workspace: Any, *, use_worktree: bool):
    """Support BOTH real `hmz 0.4.5` (`async with workspace.derive_worktree()`) and test shims."""
    if not use_worktree:
        yield workspace
        return
    try:
        deriving = workspace.derive_worktree()
        if hasattr(deriving, "__aenter__"):
            async with deriving as wt:
                yield wt
        else:
            cm = await deriving
            with cm as wt:
                yield wt
    except Exception:
        # Non-git remote scratch workspaces (e.g. Colab /content) safely fall back to workspace
        yield workspace


def build_scientist_skill_banner(
    repo_root: Path,
    target_chip: str,
    natoms: int,
    t_act: int,
    engines: dict[str, Any],
    *,
    calibration_chip: str | None = None,
) -> str:
    """Build lean runtime context banner (full SKILL.md handbooks are attached natively by `hmz` via `Agent.skills`)."""
    md_id = engines["md_engine"]["engine_id"]
    tr_id = engines["train_engine"]["engine_id"]
    cal_note = f" | cross_chip_calibrator={calibration_chip}" if calibration_chip else ""
    return (
        f"[EvoMatter Swarm-B Local-HMZ Scientist | md_chip={target_chip}{cal_note} | envelope=(N={natoms}, T_act={t_act})]\n"
        f"Resolved Engines: md=`{md_id}` | train=`{tr_id}` (weight-agnostic, 0 recompiles).\n"
        "Control-Plane / Compute-Plane Contract:\n"
        "  1. NEVER modify `engines/` or `src/evomatter/judge/`.\n"
        "  2. Inspect remote GPU/NPU via `sb_inspect_accelerator` before dispatching MD/calibration.\n"
        "  3. Freeze `campaign_spec.json` (`sb_init_campaign`), write branch-scoped `metrics.json` (`sb_run_silicon_md`),\n"
        "     rank parallel branches (`sb_compare_branches`), and apply Outer revisions via `sb_apply_protocol_revision`."
    )


def build_grader_skill_banner(repo_root: Path, run_dir: str) -> str:
    return (
        f"[EvoMatter Swarm-B Physics Critic | run_dir={run_dir}]\n"
        "Call `sb_check_physics` / `sb_compare_branches` / `sb_verify_artifacts` on disk artifacts; "
        "classify strictly as CONVERGED_VERIFIED | CALIBRATE_POTENTIAL | REVISE_EXPERIMENT_OR_HYPOTHESIS."
    )


def make_science_start_hook(banner: str):
    async def _on_start(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=banner)

    return _on_start


def make_antihallucination_stop_hook(run_dir: Path | None = None):
    """Phase-aware artifact-first scientific integrity gate (eliminates fragile keyword traps)."""

    async def _guard_science(params: StopHookParams) -> StopHookResult:
        text = (params.said or "").lower()
        # Check on-disk campaign state to infer phase reliably instead of guessing from prose words
        artifact_err = ""
        has_spec = bool(run_dir is not None and (run_dir / "campaign_spec.json").is_file())
        has_metrics = bool(run_dir is not None and any(run_dir.rglob("metrics.json")))
        if has_spec:
            phase = "execute" if has_metrics else "plan"
            art = tool_verify_artifacts(run_dir, phase=phase)  # type: ignore[arg-type]
            if not art["ok"]:
                artifact_err = f" On-disk artifact verification ({phase}) failed: {art['errors']}."
            elif phase == "plan":
                # Frozen campaign_spec.json is verified on disk -> planning phase is valid!
                return StopHookResult()

        has_uncertainty = any(k in text for k in ("ci", "confidence", "seed", "uncertainty", "sigma_f"))
        has_physics = any(k in text for k in ("nve", "beta", "msd", "rdf", "arrhenius", "intact", "f_rmse", "drift", "branch"))

        if (has_uncertainty and has_physics and not artifact_err) or params.again >= 2:
            return StopHookResult()
        return StopHookResult(
            block=True,
            reason=(
                "Scientific integrity gate: verify on-disk artifacts (`sb_init_campaign` / `sb_check_physics`) "
                "and report explicit multi-seed uncertainty (95% CI or sigma_F) plus physical checks "
                "(NVE drift, bonding/framework MSD, RDF, or diffusive beta)."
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
    engines = tool_resolve_engines(
        target_chip=params.target_chip,
        natoms=params.natoms,
        t_act=params.t_act,
        n_replicas=params.n_replicas,
    )
    md_spec = engines["md_engine"]
    tr_spec = engines["train_engine"]

    effective_cal_chip = params.calibration_chip or params.target_chip
    cal_engines = tool_resolve_engines(
        target_chip=effective_cal_chip,
        natoms=params.natoms,
        t_act=params.t_act,
        n_replicas=params.n_replicas,
    )
    cal_tr_spec = cal_engines["train_engine"]

    scientist_banner = build_scientist_skill_banner(
        repo_root,
        params.target_chip,
        params.natoms,
        params.t_act,
        engines,
        calibration_chip=params.calibration_chip,
    )
    grader_banner = build_grader_skill_banner(repo_root, params.run_dir)
    scientist.on_session_start(make_science_start_hook(scientist_banner))
    scientist.on_stop(make_antihallucination_stop_hook(Path(params.run_dir)))
    grader.on_session_start(make_science_start_hook(grader_banner))

    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)
    base_sess = await scientist.spawn()

    pool_used = False
    fleet = getattr(pools, "fleet", None)
    if fleet is not None:
        async with fleet.acquire(gpu_count=1) as node:
            await node.exec(["python3", "-c", "print('SWARM_B_POOL_READY')"])
            pool_used = True

    active_checkpoint = params.initial_checkpoint
    rounds_trace: list[dict[str, Any]] = list(state["rounds_trace"]) if "rounds_trace" in state else []
    calibration_runs: list[dict[str, Any]] = list(state["calibration_runs"]) if "calibration_runs" in state else []
    revision_context = ""
    last_verdict: PhysicsGradeVerdict | None = None
    total_branches = 0
    needs_train_engine_signal = False

    for round_idx in range(len(rounds_trace) + 1, params.max_rounds + 1):
        round_tag = f"round_{round_idx:02d}"
        plan_prompt = (
            f"OUTER ROUND {round_idx}/{params.max_rounds} ({round_tag}) — MODE: PLAN for domain `{params.material_class}` "
            f"on `{params.target_chip}` (cal_chip=`{effective_cal_chip}`) using md_engine=`{md_spec['engine_id']}` "
            f"(SOL={md_spec.get('verified_sol_score', 0.0)}) and train_engine=`{cal_tr_spec['engine_id']}`, "
            f"active checkpoint=`{active_checkpoint}`, run_dir=`{params.run_dir}`.\n"
            f"On Round 1 call `sb_inspect_accelerator`, `sb_init_campaign`, & `sb_resolve_engines` to freeze `campaign_spec.json`.\n"
            + (f"Previous round triage feedback (apply via `sb_apply_protocol_revision`):\n{revision_context}\n" if revision_context else "")
            + f"\nScientific Goal:\n{task}"
        )
        await scientist.run(plan_prompt, session=base_sess, env=workspace, budget=turn_budget)

        n_branches = params.hypothesis_branches if round_idx == 1 else 1
        use_wt = params.use_worktree_branches

        async def _explore_branch(branch_idx: int) -> str:
            fork_sess = await scientist.fork(base_sess)
            b_tag = f"branch_{branch_idx:02d}" if n_branches > 1 else ""
            async with _branch_env(workspace, use_worktree=use_wt) as b_env:
                try:
                    return await scientist.run(
                        f"Execute Outer Round {round_idx} ({round_tag}) Experiment Branch {branch_idx}/{n_branches} "
                        f"(branch_tag=`{b_tag}`, target_chip=`{params.target_chip}`, checkpoint=`{active_checkpoint}`, "
                        f"engine=`{md_spec['engine_id']}`, run_dir=`{params.run_dir}`).\n"
                        "Call `sb_run_silicon_md` (passing `branch_tag` when parallel) to run real remote MD and write "
                        "`metrics.json`, call `sb_check_physics`, and report NVE drift, structure/bonding integrity, "
                        "uncertainty (95% CI & sigma_F), and diffusive beta.",
                        session=fork_sess,
                        env=b_env,
                        budget=turn_budget,
                    )
                except BudgetExceeded as exc:
                    if not exc.own:
                        raise
                    return f"BUDGET_CAPPED(round={round_idx}, branch={branch_idx})"

        branch_outputs = list(await asyncio.gather(*(_explore_branch(i + 1) for i in range(n_branches))))
        total_branches += len(branch_outputs)

        compare_hint = (
            f"First call `sb_compare_branches(run_dir={params.run_dir!r}, round_tag={round_tag!r})` to rank all "
            f"{n_branches} parallel branches deterministically, then return PhysicsGradeVerdict for the winner.\n"
            if n_branches > 1
            else ""
        )
        verdict = await grader.run(
            f"Run 3-way physics triage (`sb_check_physics`) on Outer Round {round_idx} ({round_tag}, "
            f"`{params.material_class}`, target_chip=`{params.target_chip}`, checkpoint=`{active_checkpoint}`, "
            f"run_dir=`{params.run_dir}`).\n{compare_hint}"
            "Classify strictly as CONVERGED_VERIFIED, CALIBRATE_POTENTIAL, or REVISE_EXPERIMENT_OR_HYPOTHESIS:\n"
            + "\n===\n".join(branch_outputs),
            session=await grader.spawn(),
            env=workspace,
            output_schema=PhysicsGradeVerdict,
        )
        last_verdict = verdict
        round_entry: dict[str, Any] = {
            "round": round_idx,
            "round_tag": round_tag,
            "target_chip": params.target_chip,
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
            if str(cal_tr_spec.get("engine_id", "")).startswith("UNCOVERED_TRAIN"):
                # Neither target_chip nor calibration_chip has a verified native training engine:
                # Emit a targeted ComputeDemandSignal for Swarm A (domain="train") and halt gracefully!
                needs_train_engine_signal = True
                round_entry["calibration_blocked_missing_train_engine"] = cal_tr_spec["engine_id"]
                rounds_trace.append(round_entry)
                state["rounds_trace"] = rounds_trace
                break
            round_entry["triggered_calibration"] = True
            round_entry["calibration_chip"] = effective_cal_chip
            cal_flow = load("swarm_b_potential_calibration")
            cal_res = await cal_flow(
                f"Calibrate MLIP for `{params.material_class}` on `{effective_cal_chip}` after Outer Round {round_idx} "
                f"failures on `{params.target_chip}` {verdict.failed_criteria}: {verdict.summary}",
                agents={"calibrator": scientist, "physics_judge": grader},
                envs={"workspace": workspace},
                params={
                    "target_chip": effective_cal_chip,
                    "domain": params.material_class,
                    "natoms": params.natoms,
                    "t_act": params.t_act,
                    "max_iters": params.max_calibration_iters,
                    "pool_size": params.pool_size,
                    "run_dir": params.run_dir,
                    "round_tag": round_tag,
                    "initial_checkpoint": active_checkpoint,
                    "cross_chip_export": effective_cal_chip != params.target_chip,
                },
                budget=turn_budget,
            )
            calibration_runs.append(cal_res)
            active_checkpoint = str(
                cal_res.get("portable_checkpoint_npz")
                or cal_res.get("calibrated_checkpoint_id")
                or active_checkpoint
            )
            round_entry["calibration_summary"] = {
                "calibration_chip": effective_cal_chip,
                "converged": cal_res.get("converged"),
                "iters_executed": cal_res.get("iters_executed"),
                "calibrated_checkpoint_id": active_checkpoint,
                "final_decision": cal_res.get("final_decision"),
            }
            rounds_trace.append(round_entry)
            state["rounds_trace"] = rounds_trace
            state["calibration_runs"] = calibration_runs

            # For cross-chip workflows (e.g. L4 calibrated weights for Ascend 910B4), ALWAYS return
            # to Outer Loop to hot-swap & re-verify the calibrated portable `.npz` directly on target_chip!
            if cal_res.get("converged") and effective_cal_chip == params.target_chip:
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
                f"Inner calibration on `{effective_cal_chip}` produced checkpoint `{active_checkpoint}` "
                f"(decision={cal_res.get('final_decision')}). Hot-swap onto `{params.target_chip}` (0 recompiles) "
                "and re-verify all outer physical gates."
            )
            continue

        rounds_trace.append(round_entry)
        state["rounds_trace"] = rounds_trace
        revision_context = (
            f"Outer triage requested REVISE_EXPERIMENT_OR_HYPOTHESIS (action={verdict.revision_action or 'revise_protocol'}, "
            f"failed={verdict.failed_criteria}): {verdict.summary}"
        )

    assert last_verdict is not None
    emitted_signals: list[dict[str, Any]] = []
    sol_score = float(md_spec.get("verified_sol_score", 0.0))
    if params.emit_demand_signals and needs_train_engine_signal:
        sig_tr = {
            "signal_id": f"CDS-HMZ-{params.target_chip.upper()}-TRAIN-T{params.t_act}",
            "source_study": f"hmz:{params.material_class}",
            "target_chip": params.target_chip,
            "domain": "train",
            "workload_envelope": {"natoms": params.natoms, "t_act": params.t_act, "material_class": params.material_class},
            "scientific_bottleneck": (
                f"Swarm-B triage requested CALIBRATE_POTENTIAL on {params.target_chip}, but no active native "
                f"training engine is registered ({tr_spec.get('engine_id')})."
            ),
            "requested_speedup_factor": 5.0,
            "priority_dimension": "D4_KERNEL_SRAM_ISA",
        }
        emitted_signals.append(sig_tr)
        await workspace.write("evidence/compute_demand_queue.jsonl", (json.dumps(sig_tr, ensure_ascii=False) + "\n").encode("utf-8"))
    elif params.emit_demand_signals and (last_verdict.needs_faster_engine or sol_score < 0.90):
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
