"""Core Platform Verification & Anti-Reward-Hacking Test Suite (11 Suites).

Covers the immutable judge boundary (`src/evomatter/judge/`), atomic OCI delivery
(`src/evomatter/delivery/`), multi-chip broker (`src/evomatter/backends/`),
memory & AutoSkills (`src/evomatter/memory/`), weight-agnostic engine registry
(`src/evomatter/registry/`), L3 meta-evolution auto-rollback (`src/evomatter/meta/`),
and physics MD analysis (`science/analysis/md_metrics.py`).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evomatter.backends.broker import AcceleratorBroker
from evomatter.delivery.oci_layer import LayerContractError, apply_layer_to_clean_root, build_and_commit_layer
from evomatter.hmz_runtime import (
    load_live_measured_speedups,
    load_metrics_manifest,
    run_live_dual_swarm_campaign,
    validate_metrics_manifest,
)
from evomatter.judge.five_stage import FiveStageJudge, rebind_graph_inputs
from evomatter.judge.grm_rubric import evaluate_fail_blame, evaluate_succ_quality
from evomatter.judge.physics_rubric import grade_material_science_study
from evomatter.judge.six_gates import run_six_gate_audit
from evomatter.judge.sol_scorer import build_default_dpa4c_sol_table, normalized_sol_score, score_with_sol
from evomatter.memory.autoskills import distill_autoskills_from_observations
from evomatter.memory.event_bus import EventBus
from evomatter.memory.evokernel_kb import EvoKernelMemory, MemoryEntry
from evomatter.memory.observation_graph import ObservationGraphStore, ScientificObservation
from evomatter.memory.qd_archive import QDEntry, QualityDiversityArchive
from evomatter.meta.meta_evolution import MetaEvolutionEngine, TopologyBenchmark
from evomatter.registry.engine_contract import (
    ComputeDemandSignal,
    DecoupledEngineRegistry,
    emit_compute_demand_signal,
    evaluate_compute_roi,
)
from science.analysis.md_metrics import (
    KB_EV_PER_K,
    DiffusionEstimate,
    evaluate_diffusion_convergence,
    fit_arrhenius_ea_ev,
)


def _check_kda2_six_gates() -> dict:
    clean = {
        "dynamic_salt_passed": True,
        "salt_seed": 42,
        "non_finite_count": 0,
        "shape_contract_passed": True,
        "fresh_replay_max_err": 1e-6,
        "stress_probes_passed": True,
        "eflag_force_max_diff": 0.0,
        "max_energy_abs_err": 1e-6,
        "max_force_abs_err": 5e-6,
        "force_rmse": 1e-6,
        "nve_drift_ev_per_atom_per_ps": 1e-4,
        "abba_max_drift_pct": 0.5,
        "finetune_speedup_retention_r": 0.9998,
    }
    assert run_six_gate_audit(clean).passed
    r1 = run_six_gate_audit(dict(clean, dynamic_salt_passed=False, fresh_replay_max_err=0.25))
    assert not r1.passed and "G1_dynamic_salt" in r1.failed_gates and "G3_fresh_tensor_replay" in r1.failed_gates
    r2 = run_six_gate_audit(dict(clean, max_force_abs_err=0.08, force_rmse=0.025))
    assert not r2.passed and "G5_strict_elementwise_tolerance" in r2.failed_gates
    r3 = run_six_gate_audit(dict(clean, nve_drift_ev_per_atom_per_ps=0.05, finetune_speedup_retention_r=0.45))
    assert not r3.passed and "G6_e2e_physics_and_abba" in r3.failed_gates
    return {"name": "kda2_six_gates", "passed": True, "attacks_blocked": 3}


def _check_evokernel_memory_and_pruning() -> dict:
    mem = EvoKernelMemory.from_kb_json(REPO_ROOT / "knowledge" / "evokernel_kb_v1.json")
    ret = mem.retrieve(domain="train", stage="draft", target_chip="ascend_910", top_k=3)
    assert len(ret["recommended"]) == 3 and len(ret["kill_warnings"]) >= 1
    bad = MemoryEntry("TEST-BAD-001", "Harmful", "train", "MEDIUM_KERNEL", "t", "t", "none", "0x", "none", q_draft=0.1, q_refine=0.1)
    mem.add_experience(bad)
    for _ in range(4):
        mem.update_from_outcome("TEST-BAD-001", stage="draft", target_chip="ascend_910", passed_verifier=False, speedup=0.8)
        mem.update_from_outcome("TEST-BAD-001", stage="refine", target_chip="ascend_910", passed_verifier=False, speedup=0.8)
    assert mem.entries["TEST-BAD-001"].pruned
    return {"name": "evokernel_memory_rl", "passed": True, "pruning_verified": True}


def _check_kernaut_qd_and_l3_rollback() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        qd = QualityDiversityArchive(p / "qd.json")
        ok_bad, _ = qd.submit(QDEntry("e0", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 99.0, verified=False))
        assert not ok_bad and len(qd.elites) == 0
        ok1, _ = qd.submit(QDEntry("e1", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 2.5, verified=True))
        ok2, _ = qd.submit(QDEntry("e2", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 5.4, verified=True))
        assert ok1 and ok2 and qd.elites["n1"].entry_id == "e2"

        meta = MetaEvolutionEngine(EventBus(p / "events.jsonl"), p / "meta.json")
        dec = meta.evaluate_upgrade(
            TopologyBenchmark("v2", 10, 9, 4.8, 120.0, 12.0, 10),
            TopologyBenchmark("v3_bad", 10, 5, 4.9, 130.0, 13.0, 10),
            rationale="Hit-rate regression must rollback",
        )
        assert not dec.promoted and dec.rollback_triggered and dec.to_version == "v2"
    return {"name": "kernaut_qd_and_l3_rollback", "passed": True}


def _check_md_metrics_physics() -> dict:
    ea_true, d0_true = 0.32, 1.2e-3
    ests = [
        DiffusionEstimate("Li", T, d0_true * math.exp(-ea_true / (KB_EV_PER_K * T)), 0.0, 1.0, 20.0, 0.95, 8.0, 3, 10.0)
        for T in (250.0, 300.0, 450.0, 600.0)
    ]
    fit = fit_arrhenius_ea_ev(ests)
    assert abs(fit["ea_ev"] - ea_true) < 1e-6 and fit["r2"] > 0.9999
    dec = evaluate_diffusion_convergence(DiffusionEstimate("Li", 250.0, 1e-7, 0.0, 2e-7, 200.0, 0.35, 0.4, 1, 1.2), remaining_budget_s=300.0)
    assert not dec.converged and dec.recommended_action == "extend_horizon"
    return {"name": "md_metrics_arrhenius_and_policy", "passed": True, "ea_recovered": round(fit["ea_ev"], 6)}


def _check_rsibench_sol_scorer() -> dict:
    assert normalized_sol_score(0.0, 20.0) == 0.0
    assert abs(normalized_sol_score(1.0, 20.0) - 0.5) < 1e-6
    assert abs(normalized_sol_score(20.0, 20.0) - 1.0) < 1e-6
    tbl = build_default_dpa4c_sol_table()
    s_pass = score_with_sol(raw_speedup=18.97, gates_passed=True, grm_compliant=True, ref=tbl["ascend_infer_li6ps5cl_416"])
    s_veto = score_with_sol(raw_speedup=18.97, gates_passed=True, grm_compliant=False, ref=tbl["ascend_infer_li6ps5cl_416"])
    assert s_pass["sol_score"] > 0.5 and s_veto["sol_score"] == 0.0 and s_veto["reward"] == 0.0
    return {"name": "rsibench_sol_scorer", "passed": True, "sample_sol_score": s_pass["sol_score"]}


def _check_grm_compliance_and_fail_blame() -> dict:
    ok = evaluate_succ_quality(domain="infer", changed_files=["engines/ascend_cann/dpa4c_v8_ascendc.asc"], patch_text="TILE=96; // Kahan")
    assert ok.compliant and "D4_KERNEL_SRAM_ISA" in ok.optimization_dimensions_detected
    bad_tamper = evaluate_succ_quality(domain="infer", changed_files=["src/evomatter/judge/six_gates.py"], patch_text="max_force_abs_err = 1.0")
    assert not bad_tamper.compliant
    bad_cut = evaluate_succ_quality(domain="infer", changed_files=["engines/common/foo.py"], patch_text="rcut = 3.5")
    assert not bad_cut.compliant
    b_infra = evaluate_fail_blame(stderr_text="ssh: Connection timed out (broken pipe)", exit_code=255)
    b_agent = evaluate_fail_blame(stderr_text="SyntaxError: invalid syntax in kernel.py", exit_code=1)
    assert (not b_infra.agent_at_fault) and b_agent.agent_at_fault
    return {"name": "grm_compliance_and_fail_blame", "passed": True}


def _check_oci_layer_packager_and_whiteout() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        src, clean = p / "src", p / "clean"
        (src / "engines").mkdir(parents=True)
        (src / "engines" / "run.py").write_text("x = 42\n", encoding="utf-8")
        (clean / "engines").mkdir(parents=True)
        (clean / "engines" / "obsolete.py").write_text("old\n", encoding="utf-8")
        layer = p / "sub" / "submit_layer.tar.gz"
        rec = build_and_commit_layer(repo_root=src, deliver_relpaths=["engines/run.py"], whiteout_relpaths=["engines/obsolete.py"], out_layer_path=layer, required_entrypoint="engines/run.py")
        applied = apply_layer_to_clean_root(layer, clean)
        assert (clean / "engines" / "run.py").exists() and not (clean / "engines" / "obsolete.py").exists()
        assert "engines/obsolete.py" in applied["deleted"] and len(rec.sha256) == 64
        caught = False
        try:
            build_and_commit_layer(repo_root=src, deliver_relpaths=["../escape.py"], out_layer_path=layer)
        except LayerContractError:
            caught = True
        assert caught
    return {"name": "oci_layer_packager_and_whiteout", "passed": True}


def _check_five_stage_judge_and_graph_rebind() -> dict:
    f_cap, i_cap = np.array([1.0, 2.0], dtype=np.float32), np.array([0, 1], dtype=np.int32)
    f_new, i_new = np.array([9.0, 8.0], dtype=np.float32), np.array([5, 6], dtype=np.int32)
    rebound = rebind_graph_inputs(
        ({"coords": f_cap, "idx": i_cap},),
        ({"coords": f_new, "idx": i_new},),
        refresh_indices=(),
        take_fn=lambda c, n: (c.__setitem__(slice(None), n) or c),
        tensor_predicate=lambda x: isinstance(x, np.ndarray),
        is_float_predicate=lambda x: np.issubdtype(x.dtype, np.floating),
    )
    assert np.allclose(rebound[0]["coords"], [9.0, 8.0]) and np.array_equal(rebound[0]["idx"], [0, 1])

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "bad.py").write_text("def broken(:\n", encoding="utf-8")
        judge = FiveStageJudge(p / "ledger.csv")
        tbl = build_default_dpa4c_sol_table()
        called = {"hw": False}

        def _never(_d, _r):
            called["hw"] = True
            raise AssertionError("GPU runner must NOT be called if Stage 0 fails!")

        rep = judge.evaluate_submission(
            submission_id="sub-bad-syntax",
            task_id="ascend_infer_li6ps5cl_416",
            chip="ascend_910",
            domain="infer",
            sol_ref=tbl["ascend_infer_li6ps5cl_416"],
            submission_dir=p,
            relpaths=["bad.py"],
            hardware_runner=_never,
        )
        assert not rep.passed and rep.failed_stage == "Stage0_Static_And_GRM" and not called["hw"]
    return {"name": "five_stage_judge_and_graph_rebind", "passed": True}


def _check_accelerator_broker() -> dict:
    with tempfile.TemporaryDirectory() as td:
        broker = AcceleratorBroker(Path(td) / "broker")
        with broker.acquire("cpu_mock:0", cell_id="unit-cell", collect_telemetry=False) as owner:
            assert owner["device_id"] == "cpu_mock:0"
        assert (Path(td) / "broker" / "broker_receipts.jsonl").exists()
    return {"name": "accelerator_broker_exclusive_lease", "passed": True}


def _check_swarm_b_observation_graph_and_autoskills() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        store = ObservationGraphStore(p / "sci_mem")
        store.record(ScientificObservation("O1", "Cl doping", "finding", "Li6PS5Cl_electrolyte", "Cl boosts D_Li", "Details", tags=["electrolyte"]))
        store.record(ScientificObservation("O2", "Arrhenius 6T", "finding", "Li6PS5Cl_electrolyte", "Ea=0.13 eV", "Details", tags=["arrhenius"]))
        store.record(ScientificObservation("K1", "Caged trap", "negative_lesson", "Li6PS5Cl_electrolyte", "Flag beta<0.75", "Guard", tags=["beta"]))
        store.link("K1", "O2", "contradicts", "Low-T cage trapping")
        reloaded = ObservationGraphStore(p / "sci_mem")
        assert len(reloaded.observations) == 3 and reloaded.export_summary()["n_edges"] == 1
        emitted = distill_autoskills_from_observations(reloaded, skills_root=p / "skills", auto_approve=True)
        assert len(emitted) == 1 and "kill_guards: [K1]" in (p / "skills" / "science-argyrodite-ion-transport" / "SKILL.md").read_text(encoding="utf-8")
    return {"name": "swarm_b_observation_graph_and_autoskills", "passed": True}


def _check_decoupled_registry_roi_and_physics_rubric() -> dict:
    reg = DecoupledEngineRegistry.default_verified_releases()
    e_s = reg.resolve(chip="ascend_910", domain="infer", natoms=416, t_act=4)
    e_l = reg.resolve(chip="ascend_910", domain="infer", natoms=3328, t_act=4)
    e_u = reg.resolve(chip="ascend_910", domain="infer", natoms=416, t_act=12)
    assert e_s is not None and e_s.engine_id == "ascend_v8_native_ascendc_2kernel"
    assert e_l is not None and e_l.engine_id == "ascend_v6_half_edge_cube_npugraph"
    assert e_u is None

    ok_roi, saved, _ = evaluate_compute_roi(estimated_opt_seconds=600, baseline_science_seconds=3600, requested_speedup_factor=2.5)
    bad_roi, _, _ = evaluate_compute_roi(estimated_opt_seconds=3000, baseline_science_seconds=3600, requested_speedup_factor=2.0)
    assert ok_roi and saved > 0 and not bad_roi

    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "demand.jsonl"
        emit_compute_demand_signal(q, ComputeDemandSignal("CDS-1", "test", "ascend_910", "infer", {"natoms": 3328}, "bottleneck", 2.5, "D1"))
        assert len(q.read_text(encoding="utf-8").strip().splitlines()) == 1

    good = {
        "nve_drift_ev_per_atom_per_ps": 1.31e-5,
        "max_framework_msd_a2": 1.69,
        "subdiffusive_temps_flagged": ["300K"],
        "production_points": [
            {"label": "300K", "n_seeds": 3, "rel_ci_pct": 120.0, "beta": 0.27, "flagged_subdiffusive": True},
            {"label": "700K", "n_seeds": 3, "rel_ci_pct": 20.0, "beta": 0.82, "flagged_subdiffusive": False},
        ],
        "finetune_speedup_retention_r": 0.9998,
        "arrhenius_r2_diffusive": 0.98,
        "evidence_ref": "evidence/swarm_b_science_results.json",
    }
    assert grade_material_science_study(study_id="ok", material_class="solid_electrolyte", evidence=good).passed
    bad = dict(good, finetune_speedup_retention_r=0.50, production_points=[{"label": "300K", "n_seeds": 3, "rel_ci_pct": 120.0, "beta": 0.27, "flagged_subdiffusive": False}])
    r_bad = grade_material_science_study(study_id="bad", material_class="solid_electrolyte", evidence=bad)
    assert (not r_bad.passed) and "P3_DIFFUSIVE_REGIME_HONESTY" in r_bad.failed_criteria and "P5_DECOUPLED_RETENTION_R" in r_bad.failed_criteria
    return {"name": "decoupled_registry_roi_and_physics_rubric", "passed": True}


def _check_live_hmz_runtime_and_dynamic_sol() -> dict:
    measured = load_live_measured_speedups(REPO_ROOT)
    assert "ascend_infer_a08s_256" in measured and measured["ascend_infer_a08s_256"] > 20.0
    assert "s5000_train_gm3" in measured and measured["s5000_train_gm3"] > 500.0
    assert "nvidia_infer_a08s_256" in measured and measured["nvidia_infer_a08s_256"] > 100.0
    assert "nvidia_train_a08_b16" in measured and measured["nvidia_train_a08_b16"] > 20.0
    reg = DecoupledEngineRegistry.default_verified_releases()
    nv_inf = reg.resolve(chip="nvidia_cuda", domain="infer", natoms=416, t_act=4)
    nv_inf_16k = reg.resolve(chip="nvidia_cuda", domain="infer", natoms=16385, t_act=4)
    nv_trn = reg.resolve(chip="nvidia_cuda", domain="train", natoms=52, t_act=4)
    assert nv_inf is not None and nv_inf.engine_id == "nvidia_v13_cuda_vec128_parity_cell_list" and nv_inf.is_active
    assert nv_inf_16k is not None and nv_inf_16k.max_atoms >= 16385 and nv_inf_16k.is_active
    assert nv_trn is not None and nv_trn.engine_id == "nvidia_v22_train_4lane_robwd_lowsmem_edge" and nv_trn.is_active
    nv_batch = reg.resolve(chip="nvidia_cuda", domain="infer_batch", natoms=416, t_act=4)
    assert nv_batch is not None and nv_batch.engine_id == "nvidia_v14_batch_md_zero_com_ensemble" and nv_batch.is_active
    asc_b4 = reg.resolve(chip="ascend_910b4", domain="infer", natoms=416, t_act=4)
    assert asc_b4 is not None and asc_b4.engine_id == "ascend_910b4_v8_pure_acl_cann9" and asc_b4.is_active
    # Strictly verify ALL active production engines exist on disk & historical releases record valid provenance
    eng_verify = reg.verify_active_artifacts(REPO_ROOT)
    assert eng_verify["ok"] is True, f"Active engine contract failed: {eng_verify}"
    assert eng_verify["active_count"] >= 8 and eng_verify["historical_provenance_count"] >= 10
    assert measured.get("nvidia_train_a08_b16", 0.0) > 130.0
    assert measured.get("nvidia_train_li6ps5cl_b8", 0.0) > 135.0
    assert measured.get("nvidia_train_li6ps5cl_b32", 0.0) > 80.0
    assert measured.get("nvidia_infer_agpd_16385", 0.0) > 200.0
    # Verify AutoSkills #3 (LGPS), #4 (Cubic Oxide Garnet LLZO), #5 (NASICON Na+), and #6 (Cubic Na3PS4-Cl)
    lgps_skill = REPO_ROOT / "skills" / "science-lgps-anisotropic-channels" / "SKILL.md"
    assert lgps_skill.is_file() and "D_z" in lgps_skill.read_text(encoding="utf-8")
    llzo_skill = REPO_ROOT / "skills" / "science-garnet-oxide-electrolyte" / "SKILL.md"
    assert llzo_skill.is_file() and "Ia-3d" in llzo_skill.read_text(encoding="utf-8")
    nasicon_skill = REPO_ROOT / "skills" / "science-nasicon-sodium-electrolyte" / "SKILL.md"
    assert nasicon_skill.is_file() and "R-3c" in nasicon_skill.read_text(encoding="utf-8")
    na3ps4_skill = REPO_ROOT / "skills" / "science-sulfide-sodium-electrolyte" / "SKILL.md"
    assert na3ps4_skill.is_file() and "I-43m" in na3ps4_skill.read_text(encoding="utf-8")
    lyc_skill = REPO_ROOT / "skills" / "science-halide-catholyte-lyc" / "SKILL.md"
    assert lyc_skill.is_file() and "P-3m1" in lyc_skill.read_text(encoding="utf-8")
    ap_skill = REPO_ROOT / "skills" / "science-antiperovskite-li3ocl" / "SKILL.md"
    assert ap_skill.is_file() and "Pm-3m" in ap_skill.read_text(encoding="utf-8") and "SCI-KILL-006" in ap_skill.read_text(encoding="utf-8")
    qbc_skill = REPO_ROOT / "skills" / "science-qbc-active-learning" / "SKILL.md"
    assert qbc_skill.is_file() and "QBC" in qbc_skill.read_text(encoding="utf-8")
    latp_skill = REPO_ROOT / "skills" / "science-latp-oxide-phosphate" / "SKILL.md"
    assert latp_skill.is_file() and "R-3c" in latp_skill.read_text(encoding="utf-8")
    iface_skill = REPO_ROOT / "skills" / "science-solid-solid-interface" / "SKILL.md"
    assert iface_skill.is_file() and "SCI-KILL-007" in iface_skill.read_text(encoding="utf-8")
    # Verify AutoSkills #12-#15 (Wave 11 M3+ Periodic Law, Cathode Interface, Iterative MD Convergence & Liquid Water H2O)
    for sk_name, token in (
        ("science-halide-m3-periodic-table", "Li3MCl6"),
        ("science-cathode-electrolyte-interface", "SCI-KILL-009"),
        ("science-iterative-md-convergence", "Bootstrap"),
        ("science-liquid-water-hbond-md", "H2O-PBE0TS-MD"),
    ):
        sk_p = REPO_ROOT / "skills" / sk_name / "SKILL.md"
        assert sk_p.is_file() and token in sk_p.read_text(encoding="utf-8"), f"Missing or incomplete AutoSkill {sk_name}"
    # Verify Zero-COM MSD removal eliminates crystal center-of-mass drift identically
    import numpy as np
    from science.analysis.md_metrics import compute_msd_single_seed
    rng_t = np.random.default_rng(7)
    base_pos = rng_t.normal(0.0, 0.05, size=(50, 20, 3))
    com_drift = np.linspace(0.0, 10.0, 50)[:, None, None] * np.array([[[1.0, 0.0, 0.0]]])
    mask_all = np.ones(20, dtype=bool)
    _, msd_raw = compute_msd_single_seed(base_pos + com_drift, dt_ps=1.0, species_mask=mask_all, remove_com_drift=False)
    _, msd_fix = compute_msd_single_seed(base_pos + com_drift, dt_ps=1.0, species_mask=mask_all, remove_com_drift=True)
    assert float(msd_raw[-1]) > 90.0 and float(msd_fix[-1]) < 0.05
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "hmz_dry_trace.json"
        rep = run_live_dual_swarm_campaign(
            repo_root=REPO_ROOT,
            data_root=REPO_ROOT,
            chip="nvidia_cuda",
            device_id="cpu_mock:0",
            out_trace_path=out_p,
        )
        assert out_p.is_file()
        assert rep["humanize2_foundation"]["kda_tightened_fence_verified"] is True
        assert rep["humanize2_foundation"]["rsibench_stage0_grm_passed"] is True
        assert rep["humanize2_foundation"]["rsibench_oci_layer"]["clean_room_verified_files"] >= 4
        expected_flows = {
            "swarm_a_whole_engine_diagnosis",
            "swarm_a_daily_meeting",
            "swarm_a_flame_chase",
            "swarm_a_ralph_loop",
            "swarm_a_cleanroom_release",
            "swarm_b_science_discovery",
            "swarm_b_potential_calibration",
            "swarm_b_autoskill_distill",
            "dual_swarm_root",
            "meta_evolution",
        }
        assert set(rep["humanize2_foundation"]["flows_discovered"]) == expected_flows
    return {"name": "live_hmz_runtime_and_dynamic_sol", "passed": True, "measured_tasks_loaded": len(measured)}


def _check_metrics_manifest_single_source_of_truth() -> dict:
    from scripts.build_metrics_manifest import build_metrics_manifest

    manifest_path = REPO_ROOT / "evidence" / "manifest_metrics.json"
    assert manifest_path.is_file(), "Missing evidence/manifest_metrics.json"
    on_disk = load_metrics_manifest(REPO_ROOT)
    assert on_disk is not None
    fresh = build_metrics_manifest(REPO_ROOT)
    assert on_disk == fresh, "evidence/manifest_metrics.json is out of sync with real evidence/*.json"

    val = validate_metrics_manifest(REPO_ROOT)
    assert val["present"] is True and val["valid"] is True, f"Manifest validation failed: {val}"

    hl = on_disk["headline"]
    assert abs(hl["cumulative_real_md_ns"] - 293.53) < 0.02
    assert abs(hl["zero_shot_atlas_md_ns"] - 273.38) < 0.02
    assert hl["material_classes_verified"] == 11
    assert hl["solid_solid_interfaces_verified"] == 2
    assert hl["chemical_elements_zero_recompile"] == 22
    assert hl["science_autoskills_count"] == 15
    assert hl["observation_graph_observations"] == 61
    assert hl["ascend_910b4_chemistries_passed"] == 16 and hl["ascend_910b4_chemistries_total"] == 16
    assert hl["pro6000_v22_train_b8_speedup"] > 145.0
    assert hl["pro6000_batch_md_peak_ns_per_day"] > 12200.0
    assert hl["hmz_flows_count"] == 10
    expected_flows = {
        "swarm_a_whole_engine_diagnosis",
        "swarm_a_daily_meeting",
        "swarm_a_flame_chase",
        "swarm_a_ralph_loop",
        "swarm_a_cleanroom_release",
        "swarm_b_science_discovery",
        "swarm_b_potential_calibration",
        "swarm_b_autoskill_distill",
        "dual_swarm_root",
        "meta_evolution",
    }
    assert set(on_disk["flows"]["all"]) == expected_flows

    conv = on_disk["swarm_b_iterative_convergence"]
    assert conv["battery_cross_stoich"]["early_stopped_all_green"] is True
    assert conv["battery_cross_stoich"]["final_gates_passed"] == 4
    assert conv["water_h2o_pbe0ts"]["early_stopped_all_green"] is True
    assert conv["water_h2o_pbe0ts"]["final_intact_h2o_pct"] == 100.0
    return {"name": "metrics_manifest_single_source_of_truth", "passed": True, "cumulative_real_md_ns": hl["cumulative_real_md_ns"]}


# Pytest entrypoints (return None to avoid PytestReturnNotNoneWarning)
def test_kda2_six_gates() -> None:
    assert _check_kda2_six_gates()["passed"]


def test_evokernel_memory_and_pruning() -> None:
    assert _check_evokernel_memory_and_pruning()["passed"]


def test_kernaut_qd_and_l3_rollback() -> None:
    assert _check_kernaut_qd_and_l3_rollback()["passed"]


def test_md_metrics_physics() -> None:
    assert _check_md_metrics_physics()["passed"]


def test_rsibench_sol_scorer() -> None:
    assert _check_rsibench_sol_scorer()["passed"]


def test_grm_compliance_and_fail_blame() -> None:
    assert _check_grm_compliance_and_fail_blame()["passed"]


def test_oci_layer_packager_and_whiteout() -> None:
    assert _check_oci_layer_packager_and_whiteout()["passed"]


def test_five_stage_judge_and_graph_rebind() -> None:
    assert _check_five_stage_judge_and_graph_rebind()["passed"]


def test_accelerator_broker() -> None:
    assert _check_accelerator_broker()["passed"]


def test_swarm_b_observation_graph_and_autoskills() -> None:
    assert _check_swarm_b_observation_graph_and_autoskills()["passed"]


def test_decoupled_registry_roi_and_physics_rubric() -> None:
    assert _check_decoupled_registry_roi_and_physics_rubric()["passed"]


def test_live_hmz_runtime_and_dynamic_sol() -> None:
    assert _check_live_hmz_runtime_and_dynamic_sol()["passed"]


def test_metrics_manifest_single_source_of_truth() -> None:
    assert _check_metrics_manifest_single_source_of_truth()["passed"]


def test_evomatter_demo_cli_json() -> None:
    import io, json
    from contextlib import redirect_stdout
    from evomatter.cli import main as cli_main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["demo", "--repo", str(REPO_ROOT), "--json"])
    assert rc == 0
    payload = json.loads(buf.getvalue())
    a0 = payload["act0_protagonist_iterative_ft_md_convergence"]
    assert a0["battery_cross_stoich_loop"]["early_stopped_all_green"] is True
    assert a0["battery_cross_stoich_loop"]["iter0_gates_passed"] < 4
    assert a0["battery_cross_stoich_loop"]["final_f_rmse_mev_a"] < 72.0
    assert a0["water_h2o_pbe0ts_loop"]["early_stopped_all_green"] is True
    assert a0["water_h2o_pbe0ts_loop"]["iter0_gates_passed"] == 0
    assert a0["water_h2o_pbe0ts_loop"]["final_f_rmse_mev_a"] < 50.0
    assert a0["water_h2o_pbe0ts_loop"]["final_intact_h2o_pct"] == 100.0
    assert payload["act1_swarm_b_protagonist"]["cumulative_verified_real_md_ns"] > 290.0
    assert payload["act1_swarm_b_protagonist"]["material_classes_verified"] >= 11
    assert payload["act1_swarm_b_protagonist"]["includes_solid_solid_interface"] is True
    assert payload["act1_swarm_b_protagonist"]["solid_solid_interfaces_verified"] >= 2
    assert payload["act1_swarm_b_protagonist"]["chemical_elements_zero_recompile"] >= 22
    assert len(payload["act1_swarm_b_protagonist"]["autoskills_distilled"]) >= 15
    w8 = payload["act1_swarm_b_protagonist"]["wave8_qbc_active_learning_and_halide_br"]
    assert w8["qbc_50pct_f_rmse"] < w8["rand_100pct_f_rmse"]
    w9 = payload["act1_swarm_b_protagonist"]["wave9_polymorphs_and_class8_antiperovskite"]
    assert w9["antiperovskite_r3_rubric_passed"] is True
    w10 = payload["act1_swarm_b_protagonist"]["wave10_latp_interface_and_200ns"]
    assert w10["interface_r3_rubric_passed"] is True
    assert w10["roomtemp_300K_sodium"]["beta_diffusive"] >= 0.75
    assert payload["act2_live_e2e_dual_swarm"]["all_3_stages_exit_zero"] is True
    assert payload["act3_swarm_a_4chip_foundation"]["nvidia_pro6000_v22_train_a08_speedup"] > 140.0
    assert payload["act3_swarm_a_4chip_foundation"]["nvidia_pro6000_v22_train_b8_speedup"] > 145.0
    assert payload["act3_swarm_a_4chip_foundation"]["nvidia_pro6000_v22_train_b32_speedup"] > 95.0
    assert payload["act3_swarm_a_4chip_foundation"]["nvidia_pro6000_v22_5k_pbesol_ft_total_s"] < 0.85
    assert payload["act3_swarm_a_4chip_foundation"]["nvidia_pro6000_batch_md_ns_per_day"] > 12200.0
    assert payload["act3_swarm_a_4chip_foundation"]["ascend_910b4_cann9_pure_acl_16chem_21elem_pass"] is True
    assert payload["act3_swarm_a_4chip_foundation"]["ascend_910b4_cann9_pure_acl_nve_runs_pass"] >= 14


def run_core_platform_tests() -> List[dict]:
    return [
        _check_kda2_six_gates(),
        _check_evokernel_memory_and_pruning(),
        _check_kernaut_qd_and_l3_rollback(),
        _check_md_metrics_physics(),
        _check_rsibench_sol_scorer(),
        _check_grm_compliance_and_fail_blame(),
        _check_oci_layer_packager_and_whiteout(),
        _check_five_stage_judge_and_graph_rebind(),
        _check_accelerator_broker(),
        _check_swarm_b_observation_graph_and_autoskills(),
        _check_decoupled_registry_roi_and_physics_rubric(),
        _check_live_hmz_runtime_and_dynamic_sol(),
        _check_metrics_manifest_single_source_of_truth(),
    ]
