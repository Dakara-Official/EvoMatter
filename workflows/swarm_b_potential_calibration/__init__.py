"""Swarm B Inner Sub-Loop (`swarm_b_potential_calibration`): Active MLIP Calibration & MD Convergence.

Built natively on Humanize (`hmz>=0.4.5`):
  - Exposes `ReflectiveTool`s directly on `Calibrator` & `PhysicsJudge` (`sb_plan_qbc`,
    `sb_run_silicon_calibrate`, `sb_check_physics`, `sb_verify_artifacts`).
  - Packs flow-local `skills/` (`swarm-b-active-calibration`, `swarm-b-physics-triage`) AND
    injects them on `SessionStart` so both real `hmz` CLI harnesses and SDK runners see the
    exact same operational protocol.
  - Enforces physical `read_only("./engines")` and `read_only("./src/evomatter/judge")`,
    and auto-early-stops strictly when deterministic physics triage exits `CALIBRATE_POTENTIAL`.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    EnvCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    LocalEnv,
    Permission,
    SessionStartHookParams,
    SessionStartHookResult,
    ShellEnvMixin,
    deny,
    flow,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field

from evomatter.swarm_b.hmz_tools import build_hmz_swarm_b_tools
from evomatter.swarm_b.tools import tool_load_role_skill, tool_resolve_engines

_HMZ_TOOLS = build_hmz_swarm_b_tools()

CALIBRATION_FENCE = Permission(
    preset="workspace-write",
    network=False,
    granular=(
        read_only("./engines"),
        read_only("./src/evomatter/judge"),
        read_only("./tasks"),
        deny("~/.ssh"),
    ),
)


class Calibrator(Agent):
    permission = CALIBRATION_FENCE
    skills = ("swarm-b-active-calibration",)
    tools = _HMZ_TOOLS["calibrator"]


class PhysicsJudge(Agent):
    permission = Permission(preset="read-only", network=False)
    skills = ("swarm-b-physics-triage",)
    tools = _HMZ_TOOLS["critic"]


class Agents(AgentCollection):
    calibrator: Calibrator
    physics_judge: PhysicsJudge


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class CalibrationParams(FlowParams):
    target_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] = "nvidia_cuda"
    domain: str = "solid_electrolyte"
    natoms: int = Field(default=416, ge=1)
    t_act: int = Field(default=4, ge=1, le=118)
    max_iters: int = Field(default=4, ge=1, le=10)
    pool_size: int = Field(default=600, ge=1)
    run_dir: str = ".runs/swarm_b"
    round_tag: str = "round_01"
    initial_checkpoint: str = "pretrained-dev.pt"
    cross_chip_export: bool = False
    turn_seconds: float = Field(default=600.0, gt=0.0)


class CalibrationVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    all_gates_passed: bool = False
    triage_decision: Literal[
        "CONVERGED_VERIFIED",
        "CALIBRATE_POTENTIAL",
        "REVISE_EXPERIMENT_OR_HYPOTHESIS",
    ] = "CALIBRATE_POTENTIAL"
    failed_gates: list[str] = Field(default_factory=list)
    checkpoint_id: str = "calibrated.pt"
    portable_checkpoint_npz: str = ""
    retention_r: float = 1.0
    frames_used: int = 0
    summary: str = Field(min_length=1)


def _make_skill_hook(header: str, skill_md: str):
    context = f"{header}\n\n{skill_md}".strip()

    async def _on_start(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=context)

    return _on_start


@flow(agents=Agents, envs=Envs, params=CalibrationParams, resumable=True)
async def swarm_b_potential_calibration(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: CalibrationParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Run leak-free QBC retrieval + native Swarm A fine-tuning + 0-recompile MD re-check loop."""
    state = ctx.state
    assert state is not None
    workspace = envs["workspace"]
    calibrator, judge = agents["calibrator"], agents["physics_judge"]

    engines = tool_resolve_engines(
        target_chip=params.target_chip,
        natoms=params.natoms,
        t_act=params.t_act,
    )
    md_id = engines["md_engine"]["engine_id"]
    tr_id = engines["train_engine"]["engine_id"]

    calibrator.on_session_start(
        _make_skill_hook(
            f"[Swarm B Inner Calibration | chip={params.target_chip} | train={tr_id} | md={md_id} | cross_chip_export={params.cross_chip_export}]",
            "Follow attached `swarm-b-active-calibration` skill; call `sb_run_silicon_calibrate` & `sb_check_physics`.",
        )
    )
    judge.on_session_start(
        _make_skill_hook(
            f"[Swarm B Calibration Judge | run_dir={params.run_dir} | strict deterministic check]",
            "Follow attached `swarm-b-physics-triage` skill; verify artifacts via `sb_verify_artifacts`.",
        )
    )

    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)
    cal_sess = await calibrator.spawn()
    checkpoint_id = params.initial_checkpoint
    portable_npz = ""
    history: list[dict[str, Any]] = list(state["history"]) if "history" in state else []
    last_verdict: CalibrationVerdict | None = None
    last_feedback = task

    for iter_idx in range(len(history) + 1, params.max_iters + 1):
        export_hint = (
            f" Export portable cross-chip checkpoint (`export_portable_npz` under `{params.run_dir}/portable_ckpts/`)."
            if params.cross_chip_export
            else ""
        )
        step_out = await calibrator.run(
            f"Calibration Iter {iter_idx}/{params.max_iters} for `{params.domain}` "
            f"(round={params.round_tag}, calibration_chip=`{params.target_chip}`, active checkpoint=`{checkpoint_id}`, "
            f"train_engine=`{tr_id}`, md_engine=`{md_id}`, pool_size={params.pool_size}, "
            f"run_dir=`{params.run_dir}`).\n"
            f"Diagnosis to fix:\n{last_feedback}\n\n"
            f"Use your native tools (`sb_plan_qbc`, `sb_run_silicon_calibrate`, `sb_check_physics`).{export_hint}",
            session=cal_sess,
            env=workspace,
            budget=turn_budget,
        )

        verdict = await judge.run(
            f"Call `sb_check_physics` / `sb_verify_artifacts` for Calibration Iter {iter_idx} "
            f"(run_dir=`{params.run_dir}`, round=`{params.round_tag}`) and return CalibrationVerdict:\n{step_out}",
            session=await judge.spawn(),
            env=workspace,
            output_schema=CalibrationVerdict,
        )
        last_verdict = verdict
        checkpoint_id = verdict.checkpoint_id or checkpoint_id
        if verdict.portable_checkpoint_npz:
            portable_npz = verdict.portable_checkpoint_npz
        history.append(
            {
                "iter": iter_idx,
                "checkpoint_id": checkpoint_id,
                "portable_checkpoint_npz": portable_npz,
                "verdict": verdict.model_dump(),
            }
        )
        state["history"] = history

        if verdict.all_gates_passed or verdict.triage_decision != "CALIBRATE_POTENTIAL":
            break

        last_feedback = (
            f"Iter {iter_idx} still requires calibration. Failed gates: {verdict.failed_gates}. "
            f"Judge note: {verdict.summary}"
        )

    final_v = last_verdict.model_dump() if last_verdict is not None else {
        "all_gates_passed": False,
        "triage_decision": "CALIBRATE_POTENTIAL",
        "failed_gates": ["NO_ITERATION_EXECUTED"],
        "checkpoint_id": checkpoint_id,
        "portable_checkpoint_npz": portable_npz,
        "retention_r": 0.0,
        "frames_used": 0,
        "summary": "No calibration iteration executed.",
    }
    return {
        "flow": "swarm_b_potential_calibration",
        "target_chip": params.target_chip,
        "domain": params.domain,
        "resolved_engines": engines,
        "converged": bool(final_v["all_gates_passed"]),
        "final_decision": final_v["triage_decision"],
        "iters_executed": len(history),
        "calibrated_checkpoint_id": checkpoint_id,
        "portable_checkpoint_npz": portable_npz,
        "retention_r": final_v["retention_r"],
        "final_verdict": final_v,
        "history": history,
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
