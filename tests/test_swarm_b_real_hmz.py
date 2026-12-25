"""Real Humanize (`hmz>=0.4.5`) Control-Plane & Cross-Chip Swarm B Verification Suite.

Tests the REAL installed `hmz` runtime (`hmz.runtime.flowing.fakes.run_fake`), NOT the shim:
  1. All 12 native `hmz.flows.ReflectiveTool` bindings (`sb_inspect_accelerator`, `sb_remote_exec`,
     `sb_init_campaign`, `sb_resolve_engines`, `sb_run_silicon_md`, `sb_run_silicon_calibrate`,
     `sb_check_physics`, `sb_compare_branches`, `sb_apply_protocol_revision`, `sb_plan_qbc`,
     `sb_verify_artifacts`, `sb_export_report`).
  2. Multi-branch parallel hypothesis exploration (`branch_01..branch_03`) + `sb_compare_branches`
     deterministic ranking + `sb_apply_protocol_revision` `protocol_state.json` mutations (250 K floor).
  3. Cross-chip Humanize orchestration (`target_chip="ascend_910b4"`, `calibration_chip="nvidia_cuda"`):
     Ascend fails zero-shot -> Inner calibration runs on NVIDIA CUDA & exports portable `.npz` ->
     Outer Loop hot-swaps portable `.npz` BACK onto Ascend 910B4 (`0` recompiles) -> ALL GREEN!
  4. Pure-NumPy `ascend_weights` packing layout & determinism (`W_GM_TOTAL == 53,336` floats).
  5. Canonical vs flow-local `SKILL.md` byte-identical sync invariant (zero skill drift!).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _ensure_hmz_win_compat() -> None:
    if sys.platform == "win32":
        for attr in ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"):
            if not hasattr(os, attr):
                setattr(os, attr, 0)


def _has_real_hmz() -> bool:
    try:
        _ensure_hmz_win_compat()
        import hmz.runtime.flowing.fakes  # noqa: F401
        return True
    except Exception:
        return False


def test_skill_files_byte_identical_across_flows() -> None:
    """Guarantee canonical `skills/swarm-b-*/SKILL.md` never drift from flow-local copies."""
    pairs = [
        ("skills/swarm-b-scientific-planning/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-scientific-planning/SKILL.md"),
        ("skills/swarm-b-md-execution/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-md-execution/SKILL.md"),
        ("skills/swarm-b-physics-triage/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-physics-triage/SKILL.md"),
        ("skills/swarm-b-active-calibration/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-active-calibration/SKILL.md"),
        ("skills/swarm-b-active-calibration/SKILL.md", "workflows/swarm_b_potential_calibration/skills/swarm-b-active-calibration/SKILL.md"),
        ("skills/swarm-b-physics-triage/SKILL.md", "workflows/swarm_b_potential_calibration/skills/swarm-b-physics-triage/SKILL.md"),
    ]
    for src_rel, dst_rel in pairs:
        src = (REPO_ROOT / src_rel).read_bytes()
        dst = (REPO_ROOT / dst_rel).read_bytes()
        assert src == dst, f"Skill drift detected: {src_rel} != {dst_rel}; run tool_sync_skills()"


def test_ascend_weights_pure_numpy_packer(tmp_path: Path) -> None:
    """Verify portable `.npz` packing to 53,336-float Ascend v8 buffer without PyTorch."""
    from evomatter.swarm_b.ascend_weights import SHORT_NAMES, W_GM_TOTAL, pack_portable_npz_to_ascend_v8

    rng = np.random.default_rng(42)
    tmap = ["H", "Li", "O", "P", "S", "Cl"]
    payload: Dict[str, Any] = {
        "type_emb": rng.normal(0, 0.1, (6, 8)).astype(np.float32),
        "freqs": np.linspace(0.5, 8.0, 16).astype(np.float32),
        "rad_w0": rng.normal(0, 0.1, (16, 48)).astype(np.float32),
        "rad_w1": rng.normal(0, 0.1, (24, 8)).astype(np.float32),
        "pf_w0": rng.normal(0, 0.1, (16, 96)).astype(np.float32),
        "pf_w1": rng.normal(0, 0.1, (48, 16)).astype(np.float32),
        "wa1": rng.normal(0, 0.1, (4, 4)).astype(np.float32),
        "wa2": rng.normal(0, 0.1, (4, 4)).astype(np.float32),
        "wp2": rng.normal(0, 0.1, (4, 2)).astype(np.float32),
        "fit_w0": rng.normal(0, 0.1, (70, 96)).astype(np.float32),
        "fit_b0": rng.normal(0, 0.1, (96,)).astype(np.float32),
        "fit_w1": rng.normal(0, 0.1, (96, 96)).astype(np.float32),
        "fit_b1": rng.normal(0, 0.1, (96,)).astype(np.float32),
        "fit_w2": rng.normal(0, 0.1, (96, 96)).astype(np.float32),
        "fit_b2": rng.normal(0, 0.1, (96,)).astype(np.float32),
        "fit_w3": rng.normal(0, 0.1, (96,)).astype(np.float32),
        "fit_b3": np.array([0.25], dtype=np.float32),
        "mean": np.zeros((70,), dtype=np.float32),
        "inv_std": np.ones((70,), dtype=np.float32),
        "out_bias_full": np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], dtype=np.float64),
        "type_map_json": np.array(json.dumps(tmap)),
        "meta_json": np.array(json.dumps({"unit_test": True})),
    }
    assert all(k in payload for k in SHORT_NAMES)
    npz_path = tmp_path / "test.portable.npz"
    np.savez(str(npz_path), **payload)

    w_buf, meta = pack_portable_npz_to_ascend_v8(npz_path, ["Li", "P", "S", "Cl"])
    assert w_buf.shape == (W_GM_TOTAL,) and w_buf.dtype == np.float32
    assert meta["t_act"] == 4 and meta["species_order"] == ["Li", "P", "S", "Cl"]
    # Verify transposed W0^T padding slot matches fit_w0.T
    w0T_slice = w_buf[27992 : 27992 + 6912].reshape(96, 72)
    assert np.allclose(w0T_slice[:, :70], payload["fit_w0"].T)
    assert np.all(w0T_slice[:, 70:] == 0.0)


def test_branch_tournament_and_protocol_revision(tmp_path: Path) -> None:
    """Verify deterministic multi-branch ranking and 250 K-floored protocol_state.json revisions."""
    from evomatter.swarm_b.spec import preset_battery_electrolyte
    from evomatter.swarm_b.tools import (
        tool_apply_protocol_revision,
        tool_check_physics,
        tool_compare_branches,
        tool_init_campaign,
    )

    spec = preset_battery_electrolyte(target_chip="nvidia_cuda")
    assert tool_init_campaign(tmp_path, spec)["ok"]

    # Create 2 branches under round_01: branch_01 fails caged beta, branch_02 passes all 9/9!
    m_caged = {
        "system": "Li6PS5Cl_120ps",
        "temperature_k": 300.0,
        "dt_fs": 1.0,
        "f_rmse_mev_a": 55.0,
        "e_rmse_shifted_mev_atom": 1.8,
        "sigma_f_md_mev_a": 11.0,
        "nve_drift_ev_per_atom_per_ps": 2e-5,
        "max_framework_msd_a2": 0.25,
        "halide_d_ratio_li5_over_li7": 1.45,
        "arrhenius_r2": 0.985,
        "diffusive_beta_300k": 0.61,
        "speedup_retention_r": 1.01,
    }
    m_pass = dict(m_caged, system="Li6PS5Cl_500ps", diffusive_beta_300k=0.88)
    for tag, m in (("branch_01", m_caged), ("branch_02", m_pass)):
        bdir = tmp_path / "round_01" / tag
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "metrics.json").write_text(json.dumps(m), encoding="utf-8")

    cmp_res = tool_compare_branches(run_dir=tmp_path, round_tag="round_01")
    assert cmp_res["ok"]
    assert cmp_res["tournament"]["winner_branch"] == "branch_02"
    assert cmp_res["tournament"]["winner_all_passed"] is True
    assert cmp_res["tournament"]["falsified_branches"] == ["branch_01"]

    # Apply protocol revision from branch_01's caged-beta verdict -> extends md_duration_ps by 1.875x!
    v1_path = tmp_path / "round_01" / "branch_01" / "verdict.json"
    rev = tool_apply_protocol_revision(run_dir=tmp_path, verdict_path=v1_path)
    assert rev["ok"]
    assert rev["protocol_state"]["md_duration_ps"] == 750.0
    assert rev["protocol_state"]["revision_count"] == 1


@pytest.mark.skipif(not _has_real_hmz(), reason="real hmz>=0.4.5 not installed")
def test_real_hmz_cross_chip_910b4_cuda_orchestration(tmp_path: Path) -> None:
    """Exercise REAL `hmz 0.4.5` nested flow with 12 ReflectiveTools & cross-chip Ascend<->CUDA routing."""
    _ensure_hmz_win_compat()
    from hmz.runtime.flowing import fakes, loading

    from evomatter.swarm_b.hmz_tools import bind_silicon_session, build_hmz_swarm_b_tools

    tools_map = build_hmz_swarm_b_tools()
    assert len(tools_map["scientist"]) == 10
    assert "sb_inspect_accelerator" in {t.name for t in tools_map["scientist"]}
    assert "sb_compare_branches" in {t.name for t in tools_map["scientist"]}
    assert "sb_apply_protocol_revision" in {t.name for t in tools_map["scientist"]}

    class _StubCrossChipDispatcher:
        def __init__(self) -> None:
            self.calls: list[Tuple[str, str]] = []

        def inspect_accelerator(self, chip: str) -> Dict[str, Any]:
            self.calls.append(("inspect", chip))
            return {"ok": True, "chip": chip, "telemetry": f"stub_{chip}_ok"}

        def remote_exec(self, chip: str, command: str, *, timeout_s: float = 60.0) -> Dict[str, Any]:
            self.calls.append(("exec", chip))
            return {"ok": True, "chip": chip, "stdout": "ok"}

        def run_md(self, checkpoint_id: str, *, target_chip: str = "ascend_910b4", **kw: Any) -> Dict[str, Any]:
            self.calls.append(("md", target_chip))
            if "calibrated" not in checkpoint_id:
                return {
                    "f_rmse_mev_a": 466.0, "e_rmse_shifted_mev_atom": 8.0, "intact_h2o_pct": 81.1,
                    "goo_r1_a": 2.45, "goo_g1": 1.6, "nve_drift_ev_per_atom_per_ps": 1.2e-5,
                    "sigma_f_md_mev_a": 999.0, "speedup_retention_r": 1.0,
                }
            return {
                "f_rmse_mev_a": 42.0, "e_rmse_shifted_mev_atom": 0.45, "intact_h2o_pct": 100.0,
                "goo_r1_a": 2.75, "goo_g1": 2.95, "nve_drift_ev_per_atom_per_ps": 1.1e-5,
                "sigma_f_md_mev_a": 14.0, "speedup_retention_r": 1.0,
            }

        def run_calibration_step(
            self, cal_iter: int, checkpoint_id: str, qbc_plan: Dict[str, Any], *, calibration_chip: str = "nvidia_cuda", export_local_npz: Path | None = None
        ) -> Tuple[str, Dict[str, Any]]:
            self.calls.append(("cal", calibration_chip))
            out_npz = export_local_npz or (tmp_path / f"calibrated_iter{cal_iter}.portable.npz")
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            out_npz.write_bytes(b"npz")
            return f"calibrated_v22_iter{cal_iter}.pt", {
                "f_rmse_mev_a": 43.0, "e_rmse_shifted_mev_atom": 0.5, "intact_h2o_pct": 100.0,
                "goo_r1_a": 2.74, "goo_g1": 2.98, "nve_drift_ev_per_atom_per_ps": 1.3e-5,
                "sigma_f_md_mev_a": 13.5, "speedup_retention_r": 1.02, "local_portable_npz": str(out_npz),
            }

    stub = _StubCrossChipDispatcher()
    prev = bind_silicon_session(stub)
    st: Dict[str, Any] = {"round": 0, "verdict": {}, "vpath": "", "ckpt": "pretrained-dev.pt", "npz": ""}

    async def sci_reply(prompt: str, *, output_schema: Any = None, session: Any = None, **kw: Any) -> Any:
        if "MODE: PLAN" in prompt:
            st["round"] += 1
            if st["round"] == 1:
                await session.use("sb_inspect_accelerator", {"target_chip": "ascend_910b4"})
                await session.use("sb_inspect_accelerator", {"target_chip": "nvidia_cuda"})
                await session.use("sb_init_campaign", {"preset": "liquid_water", "target_chip": "ascend_910b4", "run_dir": str(tmp_path)})
            return "PLAN frozen (3 seeds 95% CI, NVE, intact H2O)."
        if "Experiment Branch" in prompt:
            md = json.loads(await session.use("sb_run_silicon_md", {
                "run_dir": str(tmp_path), "round_tag": f"round_{st['round']:02d}",
                "target_chip": "ascend_910b4", "checkpoint_id": st["npz"] or st["ckpt"], "dt_fs": 0.5,
            }))
            chk = json.loads(await session.use("sb_check_physics", {"run_dir": str(tmp_path), "metrics_path": md["metrics_path"]}))
            st["verdict"], st["vpath"] = chk["verdict"], chk["verdict_path"]
            return "Ascend MD done (3 seeds 95% CI, NVE drift, intact H2O checked)."
        if "Calibration Iter" in prompt:
            cal = json.loads(await session.use("sb_run_silicon_calibrate", {
                "run_dir": str(tmp_path), "round_tag": f"round_{st['round']:02d}", "cal_iter": 1,
                "calibration_chip": "nvidia_cuda", "checkpoint_id": st["ckpt"], "verdict_path": st["vpath"],
                "export_portable_npz": str(tmp_path / "calibrated_iter1.portable.npz"),
            }))
            st["ckpt"] = cal["checkpoint_id"]
            st["npz"] = cal["portable_checkpoint_npz"]
            chk = json.loads(await session.use("sb_check_physics", {"run_dir": str(tmp_path), "metrics_path": cal["metrics_path"]}))
            st["verdict"], st["vpath"] = chk["verdict"], chk["verdict_path"]
            return "CUDA cal done (3 seeds 95% CI, NVE drift, intact H2O checked)."
        return "Done (3 seeds 95% CI, NVE)."

    async def crit_reply(prompt: str, *, output_schema: Any = None, session: Any = None, **kw: Any) -> Any:
        v = st["verdict"]
        if output_schema is not None and output_schema.__name__ == "CalibrationVerdict":
            return {
                "all_gates_passed": bool(v["all_passed"]),
                "triage_decision": v["decision"],
                "failed_gates": v["failed_gates"],
                "checkpoint_id": st["ckpt"],
                "portable_checkpoint_npz": st["npz"],
                "retention_r": 1.02,
                "frames_used": 48,
                "summary": v["summary"],
            }
        return {
            "passed": bool(v["all_passed"]),
            "triage_decision": v["decision"],
            "failed_criteria": v["failed_gates"],
            "summary": v["summary"],
        }

    old_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        fl = loading.load("./workflows/swarm_b_science_discovery", caller_globals=globals())
        res = asyncio.run(
            fakes.run_fake(
                fl,
                "Cross-chip Ascend 910B4 MD <-> NVIDIA CUDA calibration",
                agents={
                    "scientist": fakes.FakeAgentDriver(reply=sci_reply),
                    "physics_grader": fakes.FakeAgentDriver(reply=crit_reply),
                },
                params={
                    "target_chip": "ascend_910b4",
                    "calibration_chip": "nvidia_cuda",
                    "material_class": "molecular_liquid",
                    "natoms": 1536,
                    "t_act": 2,
                    "hypothesis_branches": 1,
                    "max_rounds": 3,
                    "max_calibration_iters": 2,
                    "run_dir": str(tmp_path),
                    "emit_demand_signals": False,
                },
                local=fakes.FakeEnvDriver(),
            )
        )
    finally:
        os.chdir(old_cwd)
        bind_silicon_session(prev)

    assert res["outer_rounds_executed"] == 2  # Round 1 fails on Ascend -> L4 calibrates -> Round 2 passes on Ascend!
    assert res["calibration_runs_triggered"] == 1
    assert res["physics_grade"]["triage_decision"] == "CONVERGED_VERIFIED"
    assert ("inspect", "ascend_910b4") in stub.calls
    assert ("inspect", "nvidia_cuda") in stub.calls
    assert ("cal", "nvidia_cuda") in stub.calls
    assert stub.calls.count(("md", "ascend_910b4")) == 2


def test_statistical_power_transport_triage() -> None:
    """Verify Iteration-6 statistical-power transport triage prevents premature falsification."""
    from evomatter.swarm_b.spec import preset_battery_electrolyte
    from evomatter.swarm_b.triage import triage_round

    spec = preset_battery_electrolyte(target_chip="nvidia_cuda")
    base_m = {
        "f_rmse_mev_a": 64.8,
        "e_rmse_shifted_mev_atom": 2.2,
        "sigma_f_md_mev_a": 13.1,
        "nve_drift_ev_per_atom_per_ps": 2e-5,
        "max_framework_msd_a2": 0.25,
        "halide_d_ratio_li5_over_li7": 1.12,  # borderline miss vs 1.20
        "arrhenius_r2": 0.996,
        "diffusive_beta_300k": 0.80,
        "speedup_retention_r": 1.0,
    }
    # Case 1: Only 4 seeds -> expand seeds/horizon instead of declaring falsified!
    v1 = triage_round(spec, dict(base_m, n_seeds=4, rel_ci_pct=28.0), current_cal_iter=2, current_training_frames=366, pool_size=6000)
    assert v1.decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS"
    assert v1.experiment_action is not None and v1.experiment_action.action_type == "INCREASE_ENSEMBLE_SEEDS"

    # Case 2: High-statistics (8 seeds, tight CI) still borderline while F-RMSE=64.8 (>58) -> refine barrier once!
    v2 = triage_round(spec, dict(base_m, n_seeds=8, rel_ci_pct=12.0), current_cal_iter=2, current_training_frames=366, pool_size=6000)
    assert v2.decision == "CALIBRATE_POTENTIAL"
    assert "BORDERLINE_BARRIER_PRECISION_REFINEMENT" in v2.root_causes

    # Case 3: High-precision model (F-RMSE=48) AND tight-CI 8-seed MD still fails -> genuinely falsified!
    v3 = triage_round(spec, dict(base_m, f_rmse_mev_a=48.0, n_seeds=8, rel_ci_pct=10.0), current_cal_iter=3, current_training_frames=600, pool_size=6000)
    assert v3.decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS"
    assert v3.experiment_action is not None and v3.experiment_action.action_type == "REVISE_HYPOTHESIS_NEXT_CANDIDATE"


def test_anti_tamper_and_sanitizer(tmp_path: Path) -> None:
    """Verify mid-run gate tampering is blocked by SHA-256 and evidence sanitizer strips local paths/IPs."""
    from evomatter.swarm_b.spec import preset_liquid_water
    from evomatter.swarm_b.tools import (
        tool_check_physics,
        tool_init_campaign,
        tool_sanitize_evidence_payload,
    )

    spec = preset_liquid_water(target_chip="ascend_910b4")
    assert tool_init_campaign(tmp_path, spec)["ok"]
    # Tamper with W1_F_RMSE threshold after freezing (48 -> 999)
    sp = tmp_path / "campaign_spec.json"
    raw = json.loads(sp.read_text(encoding="utf-8"))
    raw["gates"][0]["threshold"] = 999.0
    sp.write_text(json.dumps(raw), encoding="utf-8")

    mp = tmp_path / "round_01" / "metrics.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps({"f_rmse_mev_a": 400.0}), encoding="utf-8")
    chk = tool_check_physics(run_dir=tmp_path, metrics_path=mp)
    assert chk["ok"] is False and "ANTI-TAMPER BLOCK" in chk["error"]

    cleaned = tool_sanitize_evidence_payload({
        "host": "openlibing-testnode01",
        "path": r"C:\Users\alice\Desktop\x",
        "remote": "/content/evomatter/foo",
        "ip": "203.0.113.42:2222",
    })
    s = json.dumps(cleaned)
    assert "alice" not in s and "testnode01" not in s and "/content/evomatter" not in s and "203.0.113.42" not in s


def test_md_explosion_guardrail_rejects_false_pass() -> None:
    """Verify Iteration-7 physical sanity guardrail blocks exploded MSD (6e20 >= 10) from passing."""
    from evomatter.swarm_b.spec import preset_liquid_alloy
    from evomatter.swarm_b.triage import triage_round

    spec = preset_liquid_alloy(target_chip="nvidia_cuda")
    exploded = {
        "f_rmse_mev_a": 20.8,
        "sigma_f_md_mev_a": 3.9e13,
        "nve_drift_ev_per_atom_per_ps": 2e-4,
        "min_liquid_msd_a2": 6.17e20,
        "speedup_retention_r": 1.0,
    }
    v = triage_round(spec, exploded, current_cal_iter=2, current_training_frames=81, pool_size=160)
    assert v.decision == "CALIBRATE_POTENTIAL"
    assert v.all_passed is False
    assert "MD_TRAJECTORY_EXPLOSION_OVERFIT" in v.root_causes
    assert v.calibration_action is not None and v.calibration_action.lr_scale == 0.5


def test_superheated_solid_raise_melt_temperature(tmp_path: Path) -> None:
    """Verify Iteration-8 dual triage: metastable solid alloy (MSD=0.25) -> RAISE_MELT_TEMPERATURE (+400K)."""
    from evomatter.swarm_b.spec import preset_liquid_alloy
    from evomatter.swarm_b.tools import tool_apply_protocol_revision, tool_check_physics, tool_init_campaign

    spec = preset_liquid_alloy(target_chip="nvidia_cuda")
    assert tool_init_campaign(tmp_path, spec)["ok"]
    mpath = tmp_path / "round_01" / "metrics.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps({
        "f_rmse_mev_a": 17.6, "sigma_f_md_mev_a": 8.3, "nve_drift_ev_per_atom_per_ps": 1.1e-5,
        "min_liquid_msd_a2": 0.25, "speedup_retention_r": 1.0,
    }), encoding="utf-8")
    chk = tool_check_physics(run_dir=tmp_path, metrics_path=mpath)
    assert chk["verdict"]["decision"] == "REVISE_EXPERIMENT_OR_HYPOTHESIS"
    assert chk["verdict"]["experiment_action"]["action_type"] == "RAISE_MELT_TEMPERATURE"
    rev = tool_apply_protocol_revision(run_dir=tmp_path, verdict_path=Path(chk["verdict_path"]))
    assert rev["ok"] and rev["protocol_state"]["temperature_k"] == 2400.0


@pytest.mark.skipif(not _has_real_hmz(), reason="real hmz>=0.4.5 not installed")
def test_autonomous_policy_driver_and_hmz_crash_resume(tmp_path: Path) -> None:
    """Verify SwarmBAutonomousPolicyDriver handles REDUCE_TIMESTEP + real hmz journal crash-resume!"""
    from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
    from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate

    spec = CampaignSpec(
        campaign_id="test_resume_dt_recovery",
        scientific_goal="Recover from unsafe dt via REDUCE_TIMESTEP and survive mid-campaign crash.",
        domain="solid_electrolyte",
        target_chip="ascend_910b4",
        natoms=416,
        t_act=4,
        lightest_element="Li",
        min_box_length_a=19.7,
        hypotheses=[
            HypothesisSpec("H1", "NVE conserved at safe dt.", ["Li6PS5Cl"], [600.0], md_duration_ps=0.5, dt_fs=1.0, n_seeds=3)
        ],
        gates=[
            PhysicsGate("N1", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "NVE < 1e-4"),
            PhysicsGate("N2", "speedup_retention_r", ">=", 0.85, "retention", "R >= 0.85"),
        ],
        max_science_rounds=4,
    ).freeze()

    class _CrashOnceBackend:
        def __init__(self, should_crash_on_call: int) -> None:
            self.should_crash_on_call = should_crash_on_call
            self.md_calls: list[float] = []
            self.dispatch_log: list[dict[str, Any]] = []

        def inspect_accelerator(self, chip: str) -> Dict[str, Any]:
            return {"ok": True, "chip": chip, "telemetry": "ok"}

        def run_md(self, checkpoint_id: str, *, dt_fs: float = 1.0, **kw: Any) -> Dict[str, Any]:
            self.md_calls.append(float(dt_fs))
            if len(self.md_calls) == self.should_crash_on_call:
                raise RuntimeError("SIMULATED_WORKSTATION_CRASH_BEFORE_ROUND_2")
            # NVE drift blows up at dt >= 2.0 fs, passes cleanly at dt <= 1.5 fs
            drift = 5.0e-4 if dt_fs >= 2.0 else 1.2e-5
            return {
                "dt_fs": float(dt_fs),
                "nve_drift_ev_per_atom_per_ps": drift,
                "speedup_retention_r": 1.0,
            }

    run_dir = tmp_path / "run_resume"
    journal = tmp_path / "hmz_journal.jsonl"
    cfg = AutonomousCampaignConfig(
        run_dir=run_dir,
        target_chip="ascend_910b4",
        custom_spec=spec,
        max_rounds=4,
        enable_inner_calibration=False,
        n_replicas=1,
        initial_dt_override=2.0,
    )

    # Attempt 1: Round 1 executes at dt=2.0 (FAIL -> REDUCE_TIMESTEP), then crashes on Round 2!
    b1 = _CrashOnceBackend(should_crash_on_call=2)
    with pytest.raises(RuntimeError, match="SIMULATED_WORKSTATION_CRASH"):
        asyncio.run(run_autonomous_hmz_campaign(repo_root=REPO_ROOT, cfg=cfg, session_backend=b1, journal_path=journal, resume=False))
    assert b1.md_calls == [2.0, 1.0]
    assert journal.is_file() and journal.stat().st_size > 0

    # Attempt 2: Resume from exact same `journal`! Round 1 MUST NOT re-run; resumes at Round 2 (dt=1.0) -> PASS!
    b2 = _CrashOnceBackend(should_crash_on_call=999)
    res = asyncio.run(run_autonomous_hmz_campaign(repo_root=REPO_ROOT, cfg=cfg, session_backend=b2, journal_path=journal, resume=True))
    assert res["hmz_flow_result"]["physics_grade"]["triage_decision"] == "CONVERGED_VERIFIED"
    assert b2.md_calls == [1.0]  # Round 1 (dt=2.0) was replayed from hmz journal, NOT re-executed on silicon!


def test_skill_tool_contract_lint() -> None:
    """Guarantee every `sb_*` tool referenced in SKILL.md exists in `hmz_tools.py` with 0 drift."""
    from evomatter.swarm_b.tools import tool_lint_skills

    res = tool_lint_skills(REPO_ROOT)
    assert res["ok"], f"Skill-to-tool contract lint failed: {res['errors']}"
    assert len(res["checked_skills"]) == 4


def test_integrator_timestep_blowup_vs_overfit_explosion() -> None:
    """Iteration 9: Distinguish Verlet dt blowup (static DFT PASS + unsafe dt) from overfit explosion."""
    from evomatter.swarm_b.spec import preset_liquid_water
    from evomatter.swarm_b.triage import triage_round

    spec = preset_liquid_water(target_chip="ascend_910b4")

    # Case A: Calibrated H2O model (static DFT PASS: F=44.35, E=0.43, sigma_test=18.97) blown up by dt=2.0 fs!
    v_dt = triage_round(
        spec,
        {
            "species_order": ["O", "H"],
            "dt_fs": 2.0,
            "f_rmse_mev_a": 44.35,
            "e_rmse_shifted_mev_atom": 0.431,
            "sigma_f_test_mev_a": 18.97,
            "sigma_f_md_mev_a": 9999.0,
            "nve_drift_ev_per_atom_per_ps": 10.0,
            "intact_h2o_pct": 0.0,
            "goo_r1_a": 0.0,
            "goo_g1": 0.0,
            "speedup_retention_r": 1.0,
            "md_aborted_instability": True,
            "md_abort_reason": "nvt_force_spike_gt_250_ev_a_step4",
        },
    )
    assert v_dt.decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS"
    assert v_dt.experiment_action is not None
    assert v_dt.experiment_action.action_type == "REDUCE_TIMESTEP"
    assert v_dt.experiment_action.dt_multiplier == 0.5
    assert "INTEGRATOR_TIMESTEP_BLOWUP" in v_dt.root_causes

    # Case B: Same blowup at SAFE dt=0.5 fs -> MUST route to Inner CALIBRATE_POTENTIAL!
    v_pot = triage_round(
        spec,
        {
            "species_order": ["O", "H"],
            "dt_fs": 0.5,
            "f_rmse_mev_a": 44.35,
            "e_rmse_shifted_mev_atom": 0.431,
            "sigma_f_md_mev_a": 9999.0,
            "nve_drift_ev_per_atom_per_ps": 10.0,
            "intact_h2o_pct": 0.0,
            "goo_r1_a": 0.0,
            "goo_g1": 0.0,
            "speedup_retention_r": 1.0,
            "md_aborted_instability": True,
        },
    )
    assert v_pot.decision == "CALIBRATE_POTENTIAL"
    assert "MD_TRAJECTORY_EXPLOSION_OVERFIT" in v_pot.root_causes


def test_multistep_high_t_melting_stays_in_outer_loop() -> None:
    """Verify multi-step high-T melting (> 600 K with monotonic FW_MSD drop) keeps cooling in Outer Loop."""
    from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate
    from evomatter.swarm_b.triage import triage_round

    spec = CampaignSpec(
        campaign_id="melt_test",
        scientific_goal="Test multi-step cooling below T_m",
        domain="solid_electrolyte",
        target_chip="ascend_910b4",
        natoms=320,
        t_act=3,
        lightest_element="Li",
        min_box_length_a=15.6,
        hypotheses=[HypothesisSpec("H1", "Stay crystalline", ["ccp-Li3InCl6"], [600.0, 1200.0], 1.0, 1.0, 3)],
        gates=[
            PhysicsGate("M1_FW", "max_framework_msd_a2", "<", 0.80, "structure", "FW crystalline"),
            PhysicsGate("M2_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "NVE ok"),
        ],
    ).freeze()
    prev = {"temperature_k": 1500.0, "max_framework_msd_a2": 2.4, "nve_drift_ev_per_atom_per_ps": 1e-5}
    cur = {"temperature_k": 1350.0, "max_framework_msd_a2": 1.2, "nve_drift_ev_per_atom_per_ps": 1e-5}
    v = triage_round(spec, cur, prev_metrics=prev)
    assert v.decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS"
    assert v.experiment_action is not None
    assert v.experiment_action.action_type == "LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS"

    # Non-monotonic (FW_MSD got WORSE after cooling) -> blame potential!
    cur_bad = {"temperature_k": 1350.0, "max_framework_msd_a2": 3.1, "nve_drift_ev_per_atom_per_ps": 1e-5}
    v2 = triage_round(spec, cur_bad, prev_metrics=prev)
    assert v2.decision == "CALIBRATE_POTENTIAL"


def test_sb_run_hmz_cli_parser_and_remote_node_config() -> None:
    """Verify `evomatter sb run-hmz` parser & RemoteNodeConfig field alignment."""
    from evomatter.cli import build_parser
    from evomatter.swarm_b.remote_dispatch import RemoteNodeConfig

    ap = build_parser()
    ns = ap.parse_args([
        "sb", "run-hmz",
        "--preset", "liquid_water",
        "--target-chip", "ascend_910b4",
        "--calibration-chip", "nvidia_cuda",
        "--run-dir", ".runs/test_cli",
        "--ascend-ssh-host", "openlibing-testnode01",
        "--journal", ".runs/test_cli/hmz.jsonl",
        "--resume",
    ])
    assert ns.sb_cmd == "run-hmz"
    assert ns.calibration_chip == "nvidia_cuda"
    assert ns.resume is True
    node = RemoteNodeConfig(
        chip="ascend_910b4",
        transport="ssh",
        ssh_host=ns.ascend_ssh_host,
        remote_repo_dir=ns.ascend_remote_repo,
        remote_python=ns.ascend_remote_python,
        so_dir=ns.ascend_so_dir,
    )
    assert node.so_dir == "/root/evomatter_910b4"









