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
    tool_check_physics,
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


class SiliconRunMdInput(BaseModel):
    run_dir: str = Field(description="Run directory where round_XX/metrics.json should be saved.")
    round_tag: str = Field(default="round_01", description="Subdirectory name for this round.")
    checkpoint_id: str = Field(default="pretrained-dev.pt", description="Active model checkpoint ID.")
    system_name: str = Field(default="H2O_512_2x2x2", description="System or chemistry to simulate.")
    temperature_k: float = Field(default=300.0, gt=0.0, description="Simulation temperature in K.")
    dt_fs: float = Field(default=0.5, gt=0.0, description="MD integration timestep in fs.")


class SiliconCalibrateInput(BaseModel):
    run_dir: str = Field(description="Run directory where cal_iter_XX/metrics.json should be saved.")
    round_tag: str = Field(default="round_01", description="Outer round directory.")
    cal_iter: int = Field(ge=1, description="1-indexed calibration iteration number.")
    checkpoint_id: str = Field(default="pretrained-dev.pt", description="Previous checkpoint ID.")
    verdict_path: str = Field(description="Path to verdict.json triggering calibration.")
    pool_size: int = Field(default=240, ge=1)
    current_frames: int = Field(default=0, ge=0)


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


async def _call_init_campaign(inp: InitCampaignInput) -> str:
    if inp.preset not in PRESETS:
        raise ValueError(f"Unknown preset {inp.preset!r}; expected one of {sorted(PRESETS)}")
    spec = PRESETS[inp.preset][1](target_chip=inp.target_chip)
    res = tool_init_campaign(Path(inp.run_dir), spec)
    return json.dumps(res, ensure_ascii=False)


async def _call_resolve_engines(inp: ResolveEnginesInput) -> str:
    res = tool_resolve_engines(
        target_chip=inp.target_chip, natoms=inp.natoms, t_act=inp.t_act, n_replicas=inp.n_replicas
    )
    return json.dumps(res, ensure_ascii=False)


async def _call_check_physics(inp: CheckPhysicsInput) -> str:
    res = tool_check_physics(
        run_dir=Path(inp.run_dir),
        metrics_path=Path(inp.metrics_path),
        current_cal_iter=inp.current_cal_iter,
        current_training_frames=inp.current_training_frames,
        pool_size=inp.pool_size,
    )
    return json.dumps(res, ensure_ascii=False)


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


async def _call_verify_artifacts(inp: RunDirInput) -> str:
    res = tool_verify_artifacts(Path(inp.run_dir))
    return json.dumps(res, ensure_ascii=False)


async def _call_export_report(inp: RunDirInput) -> str:
    res = tool_export_report(Path(inp.run_dir))
    return json.dumps(res, ensure_ascii=False)


async def _call_silicon_run_md(inp: SiliconRunMdInput) -> str:
    sess = _ACTIVE_SILICON_SESSION
    if sess is None:
        raise RuntimeError("No live silicon session bound; call bind_silicon_session(...) before invoking run_md.")
    if hasattr(sess, "run_md"):
        metrics = sess.run_md(inp.checkpoint_id, dt_fs=inp.dt_fs)
    elif hasattr(sess, "run_chemistry_md"):
        metrics = sess.run_chemistry_md(
            system_name=inp.system_name,
            temperature_k=inp.temperature_k,
            dt_fs=inp.dt_fs,
        )
    else:
        raise RuntimeError(f"Unsupported silicon session type: {type(sess).__name__}")
    out_dir = Path(inp.run_dir) / inp.round_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return json.dumps({"ok": True, "metrics_path": str(m_path), "metrics": metrics}, ensure_ascii=False)


async def _call_silicon_calibrate(inp: SiliconCalibrateInput) -> str:
    sess = _ACTIVE_SILICON_SESSION
    if sess is None or not hasattr(sess, "run_calibration_step"):
        raise RuntimeError("Bound silicon session does not support native CUDA calibration.")
    verdict = json.loads(Path(inp.verdict_path).read_text(encoding="utf-8"))
    qbc_plan = tool_plan_qbc_action(
        verdict=verdict,
        pool_size=inp.pool_size,
        current_frames=inp.current_frames,
        current_iter=inp.cal_iter - 1,
    )
    new_ckpt, metrics = sess.run_calibration_step(inp.cal_iter, inp.checkpoint_id, qbc_plan)
    out_dir = Path(inp.run_dir) / inp.round_tag / f"cal_iter_{inp.cal_iter:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return json.dumps(
        {
            "ok": True,
            "checkpoint_id": new_ckpt,
            "qbc_plan": qbc_plan,
            "metrics_path": str(m_path),
            "metrics": metrics,
        },
        ensure_ascii=False,
    )


def build_hmz_swarm_b_tools() -> Dict[str, tuple[Any, ...]]:
    """Build native `hmz.flows.ReflectiveTool` tuples per role (graceful empty tuple if shim lacks ReflectiveTool)."""
    try:
        from hmz.flows import ReflectiveTool
    except ImportError:
        return {"scientist": (), "critic": (), "calibrator": ()}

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
        "Verify on-disk campaign_spec.json SHA-256, metrics.json, and verdict.json provenance.",
        _call_verify_artifacts,
        RunDirInput,
    )
    t_rep = ReflectiveTool(
        "sb_export_report",
        "Generate evidence-bound final_report.json and summary.md strictly from verified disk artifacts.",
        _call_export_report,
        RunDirInput,
    )

    return {
        "scientist": (t_init, t_res, t_md, t_chk, t_ver, t_rep),
        "critic": (t_chk, t_ver, t_rep),
        "calibrator": (t_res, t_qbc, t_cal, t_chk, t_ver),
    }
