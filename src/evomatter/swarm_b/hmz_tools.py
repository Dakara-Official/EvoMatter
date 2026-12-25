"""Native Humanize (`hmz`) ReflectiveTool Definitions for Swarm B (Option C).

Exposes Swarm B's deterministic scientific tools directly as `hmz.flows.ReflectiveTool`
objects (both MCP tool mode and CLI PATH mode!) so ANY Humanize harness (Claude, Codex,
Gemini/Agy, LiteLLM, or a live silicon runner) interacts with the exact same verified
physics contracts, frozen SHA-256 campaign specs, and 3-way triage verdicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, Field

from evomatter.swarm_b.spec import PRESETS, CampaignSpec
from evomatter.swarm_b.tools import (
    tool_apply_protocol_revision,
    tool_check_physics,
    tool_compare_branches,
    tool_export_report,
    tool_init_campaign,
    tool_plan_qbc_action,
    tool_resolve_engines,
    tool_verify_artifacts,
)


class InitCampaignInput(BaseModel):
    preset: str = Field(
        default="liquid_water",
        description="Preset name (battery_electrolyte | liquid_water | liquid_alloy).",
    )
    target_chip: str = Field(
        default="nvidia_cuda",
        description="Target accelerator chip (nvidia_cuda | ascend_910 | ascend_910b4 | mtt_s5000).",
    )
    run_dir: str = Field(
        default=".runs/swarm_b",
        description="Workspace-relative run directory where frozen campaign_spec.json will be written.",
    )


class ResolveEnginesInput(BaseModel):
    target_chip: str = Field(description="Target accelerator chip.")
    natoms: int = Field(ge=1, description="Atom count of the simulated supercell.")
    t_act: int = Field(ge=1, le=118, description="Number of active chemical species.")
    n_replicas: int = Field(default=1, ge=1, description="Parallel MD replicas (>=2 prefers batched MD engine).")


class CheckPhysicsInput(BaseModel):
    run_dir: str = Field(description="Run directory holding frozen campaign_spec.json.")
    metrics_path: str = Field(description="Path to the numeric metrics.json produced by real MD/DFT.")
    current_cal_iter: int = Field(default=0, ge=0, description="Completed calibration iterations so far.")
    current_training_frames: int = Field(default=0, ge=0, description="DFT frames used so far.")
    pool_size: int = Field(default=240, ge=1, description="Total unlabeled DFT pool size.")


class PlanQbcInput(BaseModel):
    verdict_path: str = Field(description="Path to verdict.json from check_physics.")
    pool_size: int = Field(default=240, ge=1)
    current_frames: int = Field(default=0, ge=0)
    current_iter: int = Field(default=0, ge=0)


class RunDirInput(BaseModel):
    run_dir: str = Field(description="Run directory containing campaign_spec.json and round artifacts.")
    phase: str = Field(default="execute", description="Verification phase (plan | execute | final).")


class CompareBranchesInput(BaseModel):
    run_dir: str = Field(description="Run directory containing frozen campaign_spec.json.")
    round_tag: str = Field(default="round_01", description="Round directory containing branch_* subdirs.")


class ApplyProtocolRevisionInput(BaseModel):
    run_dir: str = Field(description="Run directory containing campaign_spec.json.")
    verdict_path: str = Field(description="Path to verdict.json whose experiment_action will be applied.")
    min_temp_k: float = Field(default=250.0, gt=0.0, description="Physical minimum temperature floor (K).")


class InspectAcceleratorInput(BaseModel):
    target_chip: str = Field(
        description="Remote accelerator chip to inspect live (nvidia_cuda | ascend_910b4 | ascend_910)."
    )


class RemoteExecInput(BaseModel):
    target_chip: str = Field(description="Remote accelerator chip on which to execute diagnostic command.")
    command: str = Field(description="Bounded shell diagnostic/inspection command (destructive patterns blocked).")
    timeout_s: float = Field(default=60.0, gt=0.0, le=300.0)


class SiliconRunMdInput(BaseModel):
    run_dir: str = Field(description="Run directory where round_XX/[branch_XX/]metrics.json should be saved.")
    round_tag: str = Field(default="round_01", description="Subdirectory name for this round.")
    branch_tag: str = Field(default="", description="Optional parallel branch tag (e.g. branch_01) to avoid collisions.")
    target_chip: str = Field(default="", description="Optional target chip override (ascend_910b4 | nvidia_cuda).")
    checkpoint_id: str = Field(default="pretrained-dev.pt", description="Active model checkpoint ID or portable .npz path.")
    system_name: str = Field(default="H2O_512_2x2x2", description="System or chemistry to simulate.")
    temperature_k: float = Field(default=300.0, gt=0.0, description="Simulation temperature in K.")
    dt_fs: float = Field(default=0.5, gt=0.0, description="MD integration timestep in fs.")
    md_duration_ps: float = Field(default=400.0, gt=0.0, description="Target production MD horizon in ps.")


class SiliconCalibrateInput(BaseModel):
    run_dir: str = Field(description="Run directory where cal_iter_XX/metrics.json should be saved.")
    round_tag: str = Field(default="round_01", description="Outer round directory.")
    cal_iter: int = Field(ge=1, description="1-indexed calibration iteration number.")
    calibration_chip: str = Field(default="nvidia_cuda", description="Chip executing QBC + fine-tuning.")
    checkpoint_id: str = Field(default="pretrained-dev.pt", description="Previous checkpoint ID.")
    verdict_path: str = Field(description="Path to verdict.json triggering calibration.")
    pool_size: int = Field(default=240, ge=1)
    current_frames: int = Field(default=0, ge=0)
    export_portable_npz: str = Field(default="", description="Optional local path to save portable .npz for cross-chip hot-swap.")


# Process-local silicon executor registry so live hmz flows can bind real GPU/NPU sessions cleanly
_ACTIVE_SILICON_SESSION: Any = None


def bind_silicon_session(session: Any) -> Any:
    """Bind a live GPU (`CudaLiquidWaterSession`) or NPU (`AscendPureAclSession`) runner for hmz tools."""
    global _ACTIVE_SILICON_SESSION
    prev = _ACTIVE_SILICON_SESSION
    _ACTIVE_SILICON_SESSION = session
    return prev


def get_silicon_session() -> Any:
    return _ACTIVE_SILICON_SESSION


def _safe_tool(fn):
    async def _wrapped(inp: Any) -> str:
        try:
            return await fn(inp)
        except Exception as exc:
            return json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)
    _wrapped.__name__ = fn.__name__
    return _wrapped


@_safe_tool
async def _call_init_campaign(inp: InitCampaignInput) -> str:
    if inp.preset not in PRESETS:
        raise ValueError(f"Unknown preset {inp.preset!r}; expected one of {sorted(PRESETS)}")
    spec = PRESETS[inp.preset][1](target_chip=inp.target_chip)
    res = tool_init_campaign(Path(inp.run_dir), spec)
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_resolve_engines(inp: ResolveEnginesInput) -> str:
    res = tool_resolve_engines(
        target_chip=inp.target_chip, natoms=inp.natoms, t_act=inp.t_act, n_replicas=inp.n_replicas
    )
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_check_physics(inp: CheckPhysicsInput) -> str:
    res = tool_check_physics(
        run_dir=Path(inp.run_dir),
        metrics_path=Path(inp.metrics_path),
        current_cal_iter=inp.current_cal_iter,
        current_training_frames=inp.current_training_frames,
        pool_size=inp.pool_size,
    )
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_plan_qbc(inp: PlanQbcInput) -> str:
    vpath = Path(inp.verdict_path)
    verdict = json.loads(vpath.read_text(encoding="utf-8"))
    res = tool_plan_qbc_action(
        verdict=verdict,
        pool_size=inp.pool_size,
        current_frames=inp.current_frames,
        current_iter=inp.current_iter,
    )
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_verify_artifacts(inp: RunDirInput) -> str:
    res = tool_verify_artifacts(Path(inp.run_dir), phase=inp.phase)
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_compare_branches(inp: CompareBranchesInput) -> str:
    res = tool_compare_branches(run_dir=Path(inp.run_dir), round_tag=inp.round_tag)
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_apply_protocol_revision(inp: ApplyProtocolRevisionInput) -> str:
    res = tool_apply_protocol_revision(
        run_dir=Path(inp.run_dir),
        verdict_path=Path(inp.verdict_path),
        min_temp_k=inp.min_temp_k,
    )
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_export_report(inp: RunDirInput) -> str:
    res = tool_export_report(Path(inp.run_dir))
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_inspect_accelerator(inp: InspectAcceleratorInput) -> str:
    sess = _ACTIVE_SILICON_SESSION
    if sess is None or not hasattr(sess, "inspect_accelerator"):
        return json.dumps({"ok": False, "chip": inp.target_chip, "error": "No remote accelerator dispatcher bound."})
    res = sess.inspect_accelerator(inp.target_chip)
    return json.dumps(res, ensure_ascii=False)


@_safe_tool
async def _call_remote_exec(inp: RemoteExecInput) -> str:
    sess = _ACTIVE_SILICON_SESSION
    if sess is None or not hasattr(sess, "remote_exec"):
        return json.dumps({"ok": False, "chip": inp.target_chip, "error": "No remote accelerator dispatcher bound."})
    res = sess.remote_exec(inp.target_chip, inp.command, timeout_s=inp.timeout_s)
    return json.dumps(res, ensure_ascii=False)


async def _call_silicon_run_md(inp: SiliconRunMdInput) -> str:
    try:
        sess = _ACTIVE_SILICON_SESSION
        if sess is None:
            return json.dumps({"ok": False, "error": "No live silicon session bound; call bind_silicon_session(...) first."})
        if hasattr(sess, "run_md"):
            import inspect
            sig = inspect.signature(sess.run_md)
            kw: Dict[str, Any] = {"dt_fs": inp.dt_fs}
            if "md_duration_ps" in sig.parameters:
                kw["md_duration_ps"] = inp.md_duration_ps
            if "temperature_k" in sig.parameters:
                kw["temperature_k"] = inp.temperature_k
            if "system_name" in sig.parameters:
                kw["system_name"] = inp.system_name
            if "target_chip" in sig.parameters and inp.target_chip:
                kw["target_chip"] = inp.target_chip
            metrics = sess.run_md(inp.checkpoint_id, **kw)
        elif hasattr(sess, "run_chemistry_md"):
            import inspect
            sig = inspect.signature(sess.run_chemistry_md)
            kw2: Dict[str, Any] = {
                "system_name": inp.system_name,
                "temperature_k": inp.temperature_k,
                "dt_fs": inp.dt_fs,
            }
            if "checkpoint_id" in sig.parameters:
                kw2["checkpoint_id"] = inp.checkpoint_id
            metrics = sess.run_chemistry_md(**kw2)
        else:
            return json.dumps({"ok": False, "error": f"Unsupported silicon session type: {type(sess).__name__}"})
        out_dir = Path(inp.run_dir) / inp.round_tag
        if inp.branch_tag:
            out_dir = out_dir / inp.branch_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        m_path = out_dir / "metrics.json"
        m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return json.dumps({"ok": True, "metrics_path": str(m_path), "metrics": metrics}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)


async def _call_silicon_calibrate(inp: SiliconCalibrateInput) -> str:
    try:
        sess = _ACTIVE_SILICON_SESSION
        if sess is None or not hasattr(sess, "run_calibration_step"):
            return json.dumps({"ok": False, "error": "Bound silicon session does not support native calibration."})
        verdict = json.loads(Path(inp.verdict_path).read_text(encoding="utf-8"))
        qbc_plan = tool_plan_qbc_action(
            verdict=verdict,
            pool_size=inp.pool_size,
            current_frames=inp.current_frames,
            current_iter=inp.cal_iter - 1,
        )
        import inspect
        sig = inspect.signature(sess.run_calibration_step)
        kw: Dict[str, Any] = {}
        if "calibration_chip" in sig.parameters:
            kw["calibration_chip"] = inp.calibration_chip
        if "export_local_npz" in sig.parameters and inp.export_portable_npz:
            kw["export_local_npz"] = Path(inp.export_portable_npz)
        new_ckpt, metrics = sess.run_calibration_step(inp.cal_iter, inp.checkpoint_id, qbc_plan, **kw)
        portable_exported = str(metrics.get("local_portable_npz", ""))
        if not portable_exported and inp.export_portable_npz and hasattr(sess, "export_portable_checkpoint"):
            portable_exported = str(sess.export_portable_checkpoint(new_ckpt, Path(inp.export_portable_npz)))
            metrics["local_portable_npz"] = portable_exported
        out_dir = Path(inp.run_dir) / inp.round_tag / f"cal_iter_{inp.cal_iter:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        m_path = out_dir / "metrics.json"
        m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return json.dumps(
            {
                "ok": True,
                "checkpoint_id": new_ckpt,
                "portable_checkpoint_npz": portable_exported,
                "qbc_plan": qbc_plan,
                "metrics_path": str(m_path),
                "metrics": metrics,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)


def build_hmz_swarm_b_tools() -> Dict[str, tuple[Any, ...]]:
    """Build native `hmz.flows.ReflectiveTool` tuples per role (graceful empty tuple if shim lacks ReflectiveTool)."""
    try:
        from hmz.flows import ReflectiveTool
    except ImportError:
        return {"scientist": (), "critic": (), "calibrator": ()}

    t_insp = ReflectiveTool(
        "sb_inspect_accelerator",
        "Inspect live remote GPU/NPU health, VRAM, and utilization (nvidia-smi / npu-smi) over SSH or Colab-CLI.",
        _call_inspect_accelerator,
        InspectAcceleratorInput,
    )
    t_rexec = ReflectiveTool(
        "sb_remote_exec",
        "Execute a bounded diagnostic/operational shell command on a remote GPU/NPU node via SSH or Colab-CLI.",
        _call_remote_exec,
        RemoteExecInput,
    )
    t_init = ReflectiveTool(
        "sb_init_campaign",
        "Validate hard physical setup (box >= 2*r_skin, lightest-element dt) and freeze campaign_spec.json.",
        _call_init_campaign,
        InitCampaignInput,
    )
    t_res = ReflectiveTool(
        "sb_resolve_engines",
        "Resolve weight-agnostic MD and training engines from DecoupledEngineRegistry (0 recompiles).",
        _call_resolve_engines,
        ResolveEnginesInput,
    )
    t_md = ReflectiveTool(
        "sb_run_silicon_md",
        "Run live hardware MD (NVIDIA CUDA v14/v13 or Ascend 910B4 Pure-ACL v8) and save metrics.json.",
        _call_silicon_run_md,
        SiliconRunMdInput,
    )
    t_chk = ReflectiveTool(
        "sb_check_physics",
        "Verify frozen SHA-256 campaign_spec.json and deterministically triage metrics.json into 3 scientific paths.",
        _call_check_physics,
        CheckPhysicsInput,
    )
    t_qbc = ReflectiveTool(
        "sb_plan_qbc",
        "Compute a zero-leakage Bootstrap Committee QBC frame-selection and pure-FP32 fine-tuning plan.",
        _call_plan_qbc,
        PlanQbcInput,
    )
    t_cal = ReflectiveTool(
        "sb_run_silicon_calibrate",
        "Run live Bootstrap QBC + sub-second CUDA v22 fine-tuning + 0-recompile hot-swap MD re-verification.",
        _call_silicon_calibrate,
        SiliconCalibrateInput,
    )
    t_ver = ReflectiveTool(
        "sb_verify_artifacts",
        "Verify on-disk campaign_spec.json SHA-256, metrics.json, and verdict.json provenance (phase-aware).",
        _call_verify_artifacts,
        RunDirInput,
    )
    t_cmp = ReflectiveTool(
        "sb_compare_branches",
        "Deterministically rank parallel hypothesis branches (branch_01..k) and emit branch_tournament.json.",
        _call_compare_branches,
        CompareBranchesInput,
    )
    t_rev = ReflectiveTool(
        "sb_apply_protocol_revision",
        "Deterministically apply Outer Loop experiment_action (dt/horizon/T/seeds) to protocol_state.json.",
        _call_apply_protocol_revision,
        ApplyProtocolRevisionInput,
    )
    t_rep = ReflectiveTool(
        "sb_export_report",
        "Generate evidence-bound final_report.json and summary.md strictly from verified disk artifacts.",
        _call_export_report,
        RunDirInput,
    )

    return {
        "scientist": (t_insp, t_rexec, t_init, t_res, t_md, t_chk, t_cmp, t_rev, t_ver, t_rep),
        "critic": (t_chk, t_cmp, t_ver, t_rep),
        "calibrator": (t_insp, t_res, t_qbc, t_cal, t_chk, t_ver),
    }
