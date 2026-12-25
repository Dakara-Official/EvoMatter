"""Comprehensive Tests for Swarm B Option-C Base Foundation (Nested Dual-Loop + Atomic Tools + Core Skills).

Covers:
  1. Hard pre-flight physical setup guardrails (minimum-image box size & lightest-element dt_fs).
  2. Frozen `campaign_spec.json` SHA-256 anti-tamper protection.
  3. Option-C Path 1 (Battery Real-Evidence Replay): Outer Iter 0 fails -> dispatches Inner Calibration
     Sub-Loop -> converges ALL GREEN in 2 calibration iterations -> deterministic report export.
  4. Option-C Path 1 (Liquid Water Real-Evidence Replay): Cross-domain unseen element H -> Iter 0 fails
     with broken O-H bonds -> Inner Calibration Sub-Loop converges ALL GREEN in 4 iterations (100% H2O).
  5. Option-C Path 2 (Outer Experimental Revision — ZERO wasted fine-tuning): Accurate potential with
     300 K caged beta < 0.75 -> Outer Loop extends MD horizon to 750 ps without triggering calibration.
  6. Option-C Path 3 (Outer Hypothesis / Melting Revision): Accurate potential melts at 900 K ->
     Outer Loop lowers temperature below T_m without triggering calibration -> converges cleanly.
  7. Operational Role Skills loading (`swarm-b-scientific-planning`, `swarm-b-md-execution`,
     `swarm-b-physics-triage`, `swarm-b-active-calibration`) + `python -m evomatter sb` CLI E2E.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evomatter.swarm_b import (
    CampaignSpec,
    DualLoopScienceController,
    HypothesisSpec,
    PhysicsGate,
    ROLE_SKILL_MAP,
    preset_battery_electrolyte,
    preset_liquid_water,
    tool_check_physics,
    tool_init_campaign,
    tool_load_role_skill,
    tool_resolve_engines,
    tool_verify_artifacts,
    validate_physical_setup,
)


def test_physical_setup_guardrails() -> None:
    # 1. Valid presets pass cleanly
    assert validate_physical_setup(preset_battery_electrolyte()).ok is True
    assert validate_physical_setup(preset_liquid_water()).ok is True

    # 2. Minimum-image box violation blocked (L=10.0 < 2*6.35 = 12.7 A)
    bad_box = preset_liquid_water()
    bad_box.min_box_length_a = 10.0
    chk_box = validate_physical_setup(bad_box)
    assert chk_box.ok is False and any("Minimum-image" in v for v in chk_box.violations)

    # 3. Lightest-element timestep violation blocked (H with dt=1.0 fs > 0.5 fs limit)
    bad_dt = preset_liquid_water()
    bad_dt.hypotheses[0].dt_fs = 1.0
    chk_dt = validate_physical_setup(bad_dt)
    assert chk_dt.ok is False and any("Timestep violation" in v for v in chk_dt.violations)


def test_frozen_contract_anti_tamper(tmp_path: Path) -> None:
    spec = preset_battery_electrolyte()
    init_res = tool_init_campaign(tmp_path, spec)
    assert init_res["ok"] is True

    # Tamper with gate threshold on disk after freezing
    spec_path = tmp_path / "campaign_spec.json"
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    raw["gates"][0]["threshold"] = 999.0
    spec_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    m_path = tmp_path / "metrics.json"
    m_path.write_text(json.dumps({"f_rmse_mev_a": 200.0}), encoding="utf-8")

    chk = tool_check_physics(run_dir=tmp_path, metrics_path=m_path)
    assert chk["ok"] is False and "ANTI-TAMPER BLOCK" in chk["error"]

    ver = tool_verify_artifacts(tmp_path)
    assert ver["ok"] is False and any("frozen_sha256" in e for e in ver["errors"])


def test_option_c_path1_battery_real_evidence_replay(tmp_path: Path) -> None:
    ev_path = REPO_ROOT / "evidence" / "swarm_b_iterative_md_convergence_battery.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    iters = ev["iterations"]
    assert len(iters) >= 3

    def _extract_battery_metrics(it: dict) -> dict:
        ca = it["chemical_accuracy"]
        sig = it["on_trajectory_sigma_f_md"]
        nve_map = it["nve_drift_by_stoich"]
        md600 = it["md_600k_by_stoich"]
        arr = it["li6ps5cl_arrhenius"]
        rt = it["li6ps5cl_300k"]
        d_li5 = float(md600["Li5PS4Cl2"]["d_cm2_s"])
        d_li7 = float(md600["Li7PS6"]["d_cm2_s"])
        fw_vals = [float(rt["fw_msd_a2"])] + [
            float(v.get("fw_msd_a2", 0.0)) for v in md600.values() if isinstance(v, dict)
        ]
        sig_mean = sig.get("mean_mev_a")
        return {
            "f_rmse_mev_a": float(ca["combined_f_rmse_mev_a"]),
            "e_rmse_shifted_mev_atom": float(ca["combined_e_rmse_shifted_mev_atom"]),
            "sigma_f_md_mev_a": float(sig_mean) if sig_mean is not None else 999.0,
            "nve_drift_ev_per_atom_per_ps": max(float(v) for v in nve_map.values()),
            "max_framework_msd_a2": max(fw_vals),
            "halide_d_ratio_li5_over_li7": d_li5 / max(1e-18, d_li7),
            "arrhenius_r2": float(arr["r2"]),
            "diffusive_beta_300k": float(rt["beta_mean"]),
            "speedup_retention_r": float(it.get("weight_agnostic_retention_r") or 1.0),
            "per_system_sigma_f_mev_a": sig.get("per_tag_mev_a") or {},
        }

    spec = preset_battery_electrolyte()

    def _run_exp(outer_round: int, ckpt: str, exp_cfg: dict, engines: dict) -> dict:
        assert engines["both_resolved"] is True
        return _extract_battery_metrics(iters[0])

    def _run_cal(cal_iter: int, ckpt: str, qbc_plan: dict, engines: dict) -> tuple[str, dict]:
        assert qbc_plan["zero_test_leakage"] is True
        assert qbc_plan["bootstrap_bag_fraction"] == 0.75
        assert qbc_plan["allow_tf32"] is False
        idx = min(cal_iter, len(iters) - 1)
        return f"battery_v22_iter{idx}.pt", _extract_battery_metrics(iters[idx])

    ctrl = DualLoopScienceController(
        spec=spec,
        run_dir=tmp_path / "battery_run",
        run_experiment_fn=_run_exp,
        run_calibration_step_fn=_run_cal,
        pool_size=6000,
    )
    out = ctrl.run()
    assert out.converged is True
    assert out.final_decision == "CONVERGED_VERIFIED"
    assert out.outer_rounds_executed == 1
    assert out.calibration_runs_triggered == 1
    assert out.total_calibration_iters == 2
    assert out.final_checkpoint_id == "battery_v22_iter2.pt"
    assert out.report_path is not None and Path(out.report_path).is_file()
    assert (tmp_path / "battery_run" / "summary.md").is_file()


def test_option_c_path1_water_real_evidence_replay(tmp_path: Path) -> None:
    ev_path = REPO_ROOT / "evidence" / "swarm_b_iterative_md_convergence_water.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    iters = ev["iterations"]
    assert len(iters) >= 5

    def _extract_water_metrics(it: dict) -> dict:
        ca = it["chemical_accuracy"]
        lw = it["liquid_water_physics"]
        sig = it["on_trajectory_sigma_f_md"]
        sig_mean = sig.get("mean_mev_a")
        return {
            "f_rmse_mev_a": float(ca["f_rmse_mev_a"]),
            "e_rmse_shifted_mev_atom": float(ca["e_rmse_shifted_mev_atom"]),
            "intact_h2o_pct": float(lw["intact_h2o_pct"]),
            "goo_r1_a": float(lw["goo_r1_a"]),
            "goo_g1": float(lw["goo_g1"]),
            "nve_drift_ev_per_atom_per_ps": float(it["nve_drift_ev_atom_ps"]),
            "sigma_f_md_mev_a": float(sig_mean) if sig_mean is not None else 999.0,
            "speedup_retention_r": float(it.get("weight_agnostic_retention_r") or 1.0),
        }

    spec = preset_liquid_water()

    def _run_exp(outer_round: int, ckpt: str, exp_cfg: dict, engines: dict) -> dict:
        assert exp_cfg["dt_fs"] == 0.5
        return _extract_water_metrics(iters[0])

    def _run_cal(cal_iter: int, ckpt: str, qbc_plan: dict, engines: dict) -> tuple[str, dict]:
        idx = min(cal_iter, len(iters) - 1)
        return f"water_v22_iter{idx}.pt", _extract_water_metrics(iters[idx])

    ctrl = DualLoopScienceController(
        spec=spec,
        run_dir=tmp_path / "water_run",
        run_experiment_fn=_run_exp,
        run_calibration_step_fn=_run_cal,
        pool_size=240,
    )
    out = ctrl.run()
    assert out.converged is True
    assert out.final_decision == "CONVERGED_VERIFIED"
    assert out.calibration_runs_triggered == 1
    assert out.total_calibration_iters == 4
    assert out.final_checkpoint_id == "water_v22_iter4.pt"


def test_option_c_path2_outer_horizon_revision_without_retraining(tmp_path: Path) -> None:
    """When model accuracy & sigma_F are already clean, caged beta < 0.75 must NOT waste fine-tuning."""
    spec = preset_battery_electrolyte(campaign_id="caged_horizon_test")
    horizons_seen: list[float] = []

    def _run_exp(outer_round: int, ckpt: str, exp_cfg: dict, engines: dict) -> dict:
        horizons_seen.append(float(exp_cfg["md_duration_ps"]))
        beta = 0.54 if exp_cfg["md_duration_ps"] < 700.0 else 0.81
        return {
            "f_rmse_mev_a": 62.0,
            "e_rmse_shifted_mev_atom": 2.1,
            "sigma_f_md_mev_a": 11.5,
            "nve_drift_ev_per_atom_per_ps": 1.2e-6,
            "max_framework_msd_a2": 0.25,
            "halide_d_ratio_li5_over_li7": 1.35,
            "arrhenius_r2": 0.994,
            "diffusive_beta_300k": beta,
            "speedup_retention_r": 1.00,
        }

    def _must_not_calibrate(*args, **kwargs):
        raise AssertionError("Inner calibration must NOT be triggered when potential is already accurate!")

    ctrl = DualLoopScienceController(
        spec=spec,
        run_dir=tmp_path / "horizon_run",
        run_experiment_fn=_run_exp,
        run_calibration_step_fn=_must_not_calibrate,
    )
    out = ctrl.run()
    assert out.converged is True
    assert out.outer_rounds_executed == 2
    assert out.calibration_runs_triggered == 0
    assert horizons_seen[0] == 400.0 and horizons_seen[1] == 750.0


def test_option_c_path3_outer_melting_temperature_revision(tmp_path: Path) -> None:
    """Accurate potential detecting true melting at 900 K lowers max T below T_m in Outer Loop."""
    spec = CampaignSpec(
        campaign_id="antiperovskite_melting_revision",
        scientific_goal="Find crystalline sub-melting operating window for Li3OCl.",
        domain="solid_electrolyte",
        target_chip="nvidia_cuda",
        natoms=405,
        t_act=3,
        lightest_element="Li",
        min_box_length_a=15.6,
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_li3ocl_window",
                statement="Li3OCl remains crystalline up to target T_max.",
                candidate_systems=["Li3OCl"],
                temperatures_k=[600.0, 750.0, 900.0],
                md_duration_ps=200.0,
                dt_fs=1.0,
                n_seeds=3,
            )
        ],
        gates=[
            PhysicsGate("G1_F", "f_rmse_mev_a", "<", 75.0, "chemical_accuracy", "F-RMSE < 75"),
            PhysicsGate("G2_SIG", "sigma_f_md_mev_a", "<", 18.0, "uncertainty", "sigma_F < 18"),
            PhysicsGate("G3_FW", "max_framework_msd_a2", "<", 0.8, "structure", "Crystalline FW < 0.8 A^2"),
            PhysicsGate("G4_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "NVE < 1e-4"),
        ],
    ).freeze()

    max_temps_tested: list[float] = []

    def _run_exp(outer_round: int, ckpt: str, exp_cfg: dict, engines: dict) -> dict:
        t_max = max(exp_cfg["temperatures_k"])
        max_temps_tested.append(t_max)
        return {
            "temperature_k": t_max,
            "f_rmse_mev_a": 55.0,
            "sigma_f_md_mev_a": 10.2,
            "max_framework_msd_a2": 4.8 if t_max >= 850.0 else 0.32,
            "nve_drift_ev_per_atom_per_ps": 8.0e-6,
        }

    def _must_not_calibrate(*args, **kwargs):
        raise AssertionError("Melting at 900 K with accurate potential should revise T_max, not retrain!")

    out = DualLoopScienceController(
        spec=spec,
        run_dir=tmp_path / "melt_run",
        run_experiment_fn=_run_exp,
        run_calibration_step_fn=_must_not_calibrate,
    ).run()
    assert out.converged is True
    assert out.outer_rounds_executed == 2
    assert out.calibration_runs_triggered == 0
    assert max_temps_tested == [900.0, 750.0]


def test_iter2_empirical_fixes_batched_resolution_and_untrained_fw_triage(tmp_path: Path) -> None:
    """Regression tests from Iteration-1 live PRO 6000 & Ascend 910B4 findings."""
    # 1. Replica-aware engine routing selects batched MD engine (v14_batch_md) when n_replicas >= 2!
    eng_single = tool_resolve_engines(target_chip="nvidia_cuda", natoms=1536, t_act=2, n_replicas=1)
    eng_batch = tool_resolve_engines(target_chip="nvidia_cuda", natoms=1536, t_act=2, n_replicas=4)
    assert "v13" in eng_single["md_engine"]["engine_id"]
    assert "v14_batch_md" in eng_batch["md_engine"]["engine_id"]

    # 2. Untrained/synthetic weights causing framework collapse must trigger CALIBRATE_POTENTIAL,
    #    NEVER cryogenic cooling loop (600 -> 450 -> 300 -> 150 K)!
    spec = preset_battery_electrolyte(campaign_id="ascend_untrained_check", target_chip="ascend_910b4")
    tool_init_campaign(tmp_path, spec)
    m_path = tmp_path / "round_01" / "metrics.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(
        json.dumps({
            "temperature_k": 600.0,
            "synthetic_or_untrained_weights": True,
            "f_rmse_mev_a": 0.01,
            "e_rmse_shifted_mev_atom": 0.1,
            "sigma_f_md_mev_a": 0.0,
            "nve_drift_ev_per_atom_per_ps": 1.9e-7,
            "max_framework_msd_a2": 27.25,
            "halide_d_ratio_li5_over_li7": 1.3,
            "arrhenius_r2": 0.99,
            "diffusive_beta_300k": 0.85,
            "speedup_retention_r": 1.0,
        }),
        encoding="utf-8",
    )
    res = tool_check_physics(run_dir=tmp_path, metrics_path=m_path)
    assert res["ok"] is True
    assert res["verdict"]["decision"] == "CALIBRATE_POTENTIAL"
    assert "FRAMEWORK_INSTABILITY_EVEN_AT_LOW_T_NEEDS_CALIBRATION" in res["verdict"]["root_causes"]


def test_operational_skills_and_atomic_cli_e2e(tmp_path: Path) -> None:
    # All 4 operational Swarm B skills exist & load cleanly
    for role in ("planner", "experimenter", "critic", "calibrator"):
        txt = tool_load_role_skill(REPO_ROOT, role)
        assert len(txt) > 400 and "evomatter sb" in txt, f"Skill missing/incomplete for role={role}"

    # Engine resolution returns BOTH MD and train engines on nvidia_cuda
    eng = tool_resolve_engines(target_chip="nvidia_cuda", natoms=416, t_act=4)
    assert eng["both_resolved"] is True and eng["zero_recompile_ready"] is True

    # End-to-end CLI invocation: init-campaign -> check-physics -> plan-qbc -> verify-artifacts -> export-report
    run_dir = tmp_path / "cli_run"

    def _cli(*cli_args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "evomatter", "sb", *cli_args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    init_out = _cli("init-campaign", "--preset", "liquid_water", "--run-dir", str(run_dir))
    assert init_out["ok"] is True

    eng_out = _cli("resolve-engines", "--chip", "nvidia_cuda", "--natoms", "1536", "--t-act", "2")
    assert eng_out["both_resolved"] is True

    m_path = run_dir / "round_01" / "metrics.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(
        json.dumps({
            "f_rmse_mev_a": 466.9,
            "e_rmse_shifted_mev_atom": 2.44,
            "intact_h2o_pct": 81.25,
            "goo_r1_a": 2.425,
            "goo_g1": 3.58,
            "nve_drift_ev_per_atom_per_ps": 4.0e-5,
            "sigma_f_md_mev_a": 42.7,
            "speedup_retention_r": 1.0,
        }),
        encoding="utf-8",
    )
    chk_out = _cli("check-physics", "--run-dir", str(run_dir), "--metrics", str(m_path))
    assert chk_out["ok"] is True and chk_out["verdict"]["decision"] == "CALIBRATE_POTENTIAL"

    qbc_out = _cli(
        "plan-qbc",
        "--verdict",
        chk_out["verdict_path"],
        "--pool-size",
        "240",
        "--current-frames",
        "0",
        "--current-iter",
        "0",
    )
    assert qbc_out["zero_test_leakage"] is True and qbc_out["bootstrap_bag_fraction"] == 0.75

    ver_out = _cli("verify-artifacts", "--run-dir", str(run_dir))
    assert ver_out["ok"] is True

    rep_out = _cli("export-report", "--run-dir", str(run_dir))
    assert rep_out["ok"] is True and Path(rep_out["report_json"]).is_file()
