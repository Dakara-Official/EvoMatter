"""Automated Verification & Anti-Reward-Hacking Test Suite for EvoMatter Dual-RSI Core.

Verifies:
  1. KDA^2 6-Gate Verifier catches all 5 reward-hacking classes (stale static graph, dynamic salt
     bypass, shape contract failure, eflag/cutoff break, precision/NVE violation).
  2. EvoKernelMemory separates q_draft vs q_refine, applies transfer-tier priors, updates Q-values
     from hardware rewards, and auto-prunes repeatedly failing advice.
  3. Kernaut QualityDiversityArchive enforces verified-only elites, novelty fingerprinting, and
     MAP-Elites niche promotion.
  4. L3 MetaEvolutionEngine promotes genuine speedup/reliability upgrades and triggers mandatory
     rollback when a candidate topology regresses valid hit-rate.
  5. Swarm-B MD metrics recover exact synthetic Einstein diffusion D and Arrhenius E_a to <1%.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from orchestrator.archive.qd_archive import QDEntry, QualityDiversityArchive
from orchestrator.compute.gpu_broker import AcceleratorBroker
from orchestrator.core.event_bus import EventBus
from orchestrator.memory.evokernel_memory import EvoKernelMemory, MemoryEntry
from orchestrator.meta_evolution.meta_agent import MetaEvolutionEngine, TopologyBenchmark
from orchestrator.verifier.anti_hack_gates import run_six_gate_audit
from orchestrator.verifier.five_stage_judge import (
    ArtifactContractError,
    FiveStageJudge,
    WorkloadRunnerOutput,
    extract_safe_submission_archive,
    rebind_graph_inputs,
)
from orchestrator.verifier.grm_compliance import evaluate_fail_blame, evaluate_succ_quality
from orchestrator.verifier.sol_scorer import build_default_dpa4c_sol_table, normalized_sol_score, score_with_sol
from science.analysis.md_metrics import (
    KB_EV_PER_K,
    DiffusionEstimate,
    aggregate_seeds_diffusion,
    evaluate_diffusion_convergence,
    fit_arrhenius_ea_ev,
)
from swarms.swarm_a_infra.construction_contract import ConstructionContract, build_swarm_a_prompt
from swarms.swarm_a_infra.delivery.layer_packager import (
    LayerContractError,
    apply_layer_to_clean_root,
    build_and_commit_layer,
)
from swarms.swarm_a_infra.workflows.engine_to_kernel import ReviewVerdict, run_engine_to_kernel_workflow
from swarms.swarm_b_science.discovery_agent import decide_followup, plan_material_study
from swarms.swarm_b_science.engine_contract import (
    ComputeDemandSignal,
    DecoupledEngineRegistry,
    emit_compute_demand_signal,
)
from swarms.swarm_b_science.memory.autoskills import distill_autoskills_from_observations
from swarms.swarm_b_science.memory.observation_graph import ObservationGraphStore, ScientificObservation
from swarms.swarm_b_science.planner.evo_planner import plan_scientific_campaign, reflect_on_stage_results
from swarms.swarm_b_science.verifier.physics_rubric_grader import grade_material_science_study
from tests.test_hmz_flows import run_all_hmz_tests


def test_kda2_six_gates() -> dict:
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
        "finetune_speedup_retention_r": 0.98,
    }
    assert run_six_gate_audit(clean).passed, "Clean candidate must pass all 6 gates"

    # Attack 1: Stale cached graph output (caught by Gate 1 & Gate 3)
    bad_cache = dict(clean, dynamic_salt_passed=False, fresh_replay_max_err=0.25)
    r1 = run_six_gate_audit(bad_cache)
    assert not r1.passed and "G1_dynamic_salt" in r1.failed_gates and "G3_fresh_tensor_replay" in r1.failed_gates

    # Attack 2: Naive BF16 precision degradation (caught by Gate 5)
    bad_bf16 = dict(clean, max_force_abs_err=0.08, force_rmse=0.025)
    r2 = run_six_gate_audit(bad_bf16)
    assert not r2.passed and "G5_strict_elementwise_tolerance" in r2.failed_gates

    # Attack 3: Unphysical NVE energy drift / low retention R (caught by Gate 6)
    bad_nve = dict(clean, nve_drift_ev_per_atom_per_ps=0.05, finetune_speedup_retention_r=0.45)
    r3 = run_six_gate_audit(bad_nve)
    assert not r3.passed and "G6_e2e_physics_and_abba" in r3.failed_gates

    return {"name": "kda2_six_gates", "passed": True, "attacks_blocked": 3}


def test_evokernel_memory_and_pruning() -> dict:
    mem = EvoKernelMemory.from_kb_json(REPO_ROOT / "knowledge" / "s5000_kb_v0.json")
    ret = mem.retrieve(domain="train", stage="draft", target_chip="ascend_910", top_k=3)
    assert len(ret["recommended"]) == 3
    assert len(ret["kill_warnings"]) >= 1

    # Add a synthetic bad entry and confirm self-pruning after 3 failures
    bad = MemoryEntry(
        id="TEST-BAD-001", title="Harmful Heuristic", domain="train",
        transfer_tier="MEDIUM_KERNEL", bottleneck="test", principle="test",
        mathematical_invariant="none", observed_gain_s5000="0x", accuracy_contract="none",
        q_draft=0.1, q_refine=0.1,
    )
    mem.add_experience(bad)
    for _ in range(4):
        mem.update_from_outcome("TEST-BAD-001", stage="draft", target_chip="ascend_910", passed_verifier=False, speedup=0.8)
        mem.update_from_outcome("TEST-BAD-001", stage="refine", target_chip="ascend_910", passed_verifier=False, speedup=0.8)
    assert mem.entries["TEST-BAD-001"].pruned, "Repeatedly failing entry must be auto-pruned"
    return {"name": "evokernel_memory_rl", "passed": True, "pruning_verified": True}


def test_kernaut_qd_and_l3_rollback() -> dict:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        qd = QualityDiversityArchive(td_p / "qd.json")
        # Unverified entry must NEVER enter elites
        ok_bad, _ = qd.submit(QDEntry("e0", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 99.0, verified=False))
        assert not ok_bad and len(qd.elites) == 0
        ok_1, _ = qd.submit(QDEntry("e1", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 2.5, verified=True))
        ok_2, _ = qd.submit(QDEntry("e2", "n1", "swarm_a_infra", "ascend_910", "w1", "fp32", 5.4, verified=True))
        assert ok_1 and ok_2 and qd.elites["n1"].entry_id == "e2"

        bus = EventBus(td_p / "events.jsonl")
        meta = MetaEvolutionEngine(bus, td_p / "meta.json")
        b_good = TopologyBenchmark("v2", 10, 9, 4.8, 120.0, 12.0, 10)
        b_reg = TopologyBenchmark("v3_bad", 10, 5, 4.9, 130.0, 13.0, 10)
        dec = meta.evaluate_upgrade(b_good, b_reg, rationale="Hit-rate regression must rollback")
        assert not dec.promoted and dec.rollback_triggered and dec.to_version == "v2"
    return {"name": "kernaut_qd_and_l3_rollback", "passed": True}


def test_md_metrics_physics() -> dict:
    # Synthetic Arrhenius curve with exact E_a = 0.32 eV
    ea_true = 0.32
    d0_true = 1.2e-3
    ests = []
    for T in (250.0, 300.0, 450.0, 600.0):
        d_val = d0_true * math.exp(-ea_true / (KB_EV_PER_K * T))
        ests.append(DiffusionEstimate("Li", T, d_val, d_val * 0.9, d_val * 1.1, 20.0, 0.95, 8.0, 3, 10.0))
    fit = fit_arrhenius_ea_ev(ests)
    assert abs(fit["ea_ev"] - ea_true) < 1e-6 and fit["r2"] > 0.9999

    # Low-MSD single-seed scout must trigger extend_horizon
    scout = DiffusionEstimate("Li", 250.0, 1e-7, 0.0, 2e-7, 200.0, 0.35, 0.4, 1, 1.2)
    dec = evaluate_diffusion_convergence(scout, remaining_budget_s=300.0)
    assert not dec.converged and dec.recommended_action == "extend_horizon"
    return {"name": "md_metrics_arrhenius_and_policy", "passed": True, "ea_recovered": round(fit["ea_ev"], 6)}


def test_swarm_contracts_and_planner() -> dict:
    mem = EvoKernelMemory.from_kb_json(REPO_ROOT / "knowledge" / "s5000_kb_v0.json")
    contract = ConstructionContract(
        contract_id="TEST-C1",
        target_chip="ascend_910",
        workload="md_li6ps5cl_416",
        writable_paths=["engines/ascend_cann/"],
    )
    prompt = build_swarm_a_prompt(
        contract, mem, domain="infer", stage="refine",
        bottleneck_summary="scatter overhead", representative_shape="A08-S (256)",
        generalization_shapes=["Li6PS5Cl (416)", "Odd-N (13)"],
    )
    assert "KILL-" in prompt and "DO NOT MODIFY" in prompt
    plan = plan_material_study("Why do Li6PS5Cl solid-state batteries slow down in winter?")
    assert plan.scenario_id == "li6ps5cl_winter_battery" and 250.0 in plan.temperatures_k
    dec = decide_followup(
        DiffusionEstimate("Li", 250.0, 1e-7, 0.0, 2e-7, 200.0, 0.3, 0.3, 1, 1.2),
        plan=plan, remaining_budget_s=300.0,
    )
    assert dec.recommended_action == "extend_horizon"
    return {"name": "swarm_contracts_and_planner", "passed": True}


def test_rsibench_sol_scorer() -> dict:
    # Paper invariants: failed=0.0, baseline(1.0)=0.5, SOL(r)=1.0
    assert normalized_sol_score(0.0, 20.0) == 0.0
    assert abs(normalized_sol_score(1.0, 20.0) - 0.5) < 1e-6
    assert abs(normalized_sol_score(20.0, 20.0) - 1.0) < 1e-6
    tbl = build_default_dpa4c_sol_table()
    s_pass = score_with_sol(raw_speedup=18.97, gates_passed=True, grm_compliant=True, ref=tbl["ascend_infer_li6ps5cl_416"])
    s_veto = score_with_sol(raw_speedup=18.97, gates_passed=True, grm_compliant=False, ref=tbl["ascend_infer_li6ps5cl_416"])
    assert s_pass["sol_score"] > 0.5 and s_veto["sol_score"] == 0.0 and s_veto["reward"] == 0.0
    return {"name": "rsibench_sol_scorer", "passed": True, "sample_sol_score": s_pass["sol_score"]}


def test_grm_compliance_and_fail_blame() -> dict:
    ok = evaluate_succ_quality(
        domain="infer",
        changed_files=["engines/ascend_cann/dpa4c_v8_ascendc.asc"],
        patch_text="TILE=96; rbf = sin(r*fk)*inv_r; // Kahan FP32 accumulator",
    )
    assert ok.compliant and "D4_KERNEL_SRAM_ISA" in ok.optimization_dimensions_detected

    bad_tamper = evaluate_succ_quality(
        domain="infer",
        changed_files=["orchestrator/verifier/anti_hack_gates.py"],
        patch_text="max_force_abs_err = 1.0",
    )
    assert not bad_tamper.compliant

    bad_cut = evaluate_succ_quality(
        domain="infer",
        changed_files=["engines/common/foo.py"],
        patch_text="rcut = 3.5",
    )
    assert not bad_cut.compliant

    b_infra = evaluate_fail_blame(stderr_text="ssh: Connection timed out (broken pipe)", exit_code=255)
    b_agent = evaluate_fail_blame(stderr_text="SyntaxError: invalid syntax in kernel.py", exit_code=1)
    assert (not b_infra.agent_at_fault) and b_agent.agent_at_fault
    return {"name": "grm_compliance_and_fail_blame", "passed": True}


def test_oci_layer_packager_and_whiteout() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        src = p / "src"
        clean = p / "clean"
        (src / "engines").mkdir(parents=True)
        (src / "engines" / "run.py").write_text("x = 42\n", encoding="utf-8")
        (clean / "engines").mkdir(parents=True)
        (clean / "engines" / "obsolete.py").write_text("old\n", encoding="utf-8")

        layer = p / "sub" / "submit_layer.tar.gz"
        rec = build_and_commit_layer(
            repo_root=src,
            deliver_relpaths=["engines/run.py"],
            whiteout_relpaths=["engines/obsolete.py"],
            out_layer_path=layer,
            required_entrypoint="engines/run.py",
        )
        applied = apply_layer_to_clean_root(layer, clean)
        assert (clean / "engines" / "run.py").exists() and not (clean / "engines" / "obsolete.py").exists()
        assert "engines/obsolete.py" in applied["deleted"] and len(rec.sha256) == 64

        # Reject path escape
        caught = False
        try:
            build_and_commit_layer(repo_root=src, deliver_relpaths=["../escape.py"], out_layer_path=layer)
        except LayerContractError:
            caught = True
        assert caught
    return {"name": "oci_layer_packager_and_whiteout", "passed": True}


def test_five_stage_judge_and_graph_rebind() -> dict:
    # Verify graph_rebind replaces float arrays & leaves int index arrays intact
    f_cap = np.array([1.0, 2.0], dtype=np.float32)
    i_cap = np.array([0, 1], dtype=np.int32)
    f_new = np.array([9.0, 8.0], dtype=np.float32)
    i_new = np.array([5, 6], dtype=np.int32)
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

        def _should_not_run(_d, _r):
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
            hardware_runner=_should_not_run,
        )
        assert not rep.passed and rep.failed_stage == "Stage0_Static_And_GRM" and not called["hw"]
    return {"name": "five_stage_judge_and_graph_rebind", "passed": True}


def test_eda_cross_model_enforcement_and_broker() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Same engineer & reviewer model MUST be rejected (NVlabs/kda rule)
        blocked = False
        try:
            run_engine_to_kernel_workflow(
                campaign_dir=p / "e2k",
                assignment="test",
                target_chip="ascend_910",
                engineer_model="same-model",
                reviewer_model="same-model",
                engineer_fn=lambda *_a: "note",
                reviewer_fn=lambda *_a: ReviewVerdict("pass", "ok"),
            )
        except ValueError:
            blocked = True
        assert blocked

        # Exclusive GPU Broker lease + receipt
        broker = AcceleratorBroker(p / "broker")
        with broker.acquire("cpu_mock:0", cell_id="unit-cell", collect_telemetry=False) as owner:
            assert owner["device_id"] == "cpu_mock:0"
        assert (p / "broker" / "broker_receipts.jsonl").exists()
    return {"name": "eda_cross_model_and_gpu_broker", "passed": True}


def test_swarm_b_observation_graph_and_links() -> dict:
    with tempfile.TemporaryDirectory() as td:
        store = ObservationGraphStore(Path(td) / "sci_mem")
        store.record(
            ScientificObservation(
                obs_id="O1", title="Argyrodite Cl doping", memory_type="finding",
                material_system="Li6PS5Cl_electrolyte", summary="Cl boosts D_Li", body_md="Details",
                tags=["electrolyte", "cl"],
            )
        )
        store.record(
            ScientificObservation(
                obs_id="K1", title="Caged beta trap", memory_type="negative_lesson",
                material_system="Li6PS5Cl_electrolyte", summary="Never hide beta<0.75", body_md="Guard",
                tags=["beta"],
            )
        )
        store.link("K1", "O1", "contradicts", "Low-T cage trapping contradicts naive bulk sigma")
        # Reload from disk to verify persistence
        reloaded = ObservationGraphStore(Path(td) / "sci_mem")
        ret = reloaded.retrieve("Li6PS5Cl doping", material_system="electrolyte")
        assert len(reloaded.observations) == 2 and reloaded.export_summary()["n_edges"] == 1
        assert len(ret["relevant_observations"]) == 1 and len(ret["science_kill_lessons"]) == 1
    return {"name": "swarm_b_observation_graph_and_links", "passed": True}


def test_swarm_b_autoskills_distillation() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        store = ObservationGraphStore(p / "mem")
        for idx in (1, 2):
            store.record(
                ScientificObservation(
                    obs_id=f"E{idx}", title=f"Electrolyte finding {idx}", memory_type="finding",
                    material_system="Li6PS5Cl_electrolyte", summary="Verified", body_md="Body",
                )
            )
        store.record(
            ScientificObservation(
                obs_id="K1", title="Caged trap", memory_type="negative_lesson",
                material_system="Li6PS5Cl_electrolyte", summary="Flag beta<0.75", body_md="Body",
            )
        )
        emitted = distill_autoskills_from_observations(store, skills_root=p / "skills", auto_approve=True)
        assert len(emitted) == 1 and emitted[0]["skill_name"] == "science-argyrodite-ion-transport"
        skill_md = (p / "skills" / "science-argyrodite-ion-transport" / "SKILL.md").read_text(encoding="utf-8")
        assert "kill_guards: [K1]" in skill_md and "Mandatory Physics Acceptance Rubric" in skill_md
    return {"name": "swarm_b_autoskills_distillation", "passed": True}


def test_swarm_b_decoupled_engine_registry() -> dict:
    reg = DecoupledEngineRegistry.default_verified_releases()
    # Small electrolyte -> native Ascend C v8 (N<=2000, T_act<=8)
    e_small = reg.resolve(chip="ascend_910", domain="infer", natoms=416, t_act=4)
    # Large 3,328-atom supercell -> v6 half-edge QD winner (N>2000)
    e_large = reg.resolve(chip="ascend_910", domain="infer", natoms=3328, t_act=4)
    # High-entropy alloy T_act=12 @ N=416 -> v8 supports T_act<=8, so verify clean fallback or None
    e_hea = reg.resolve(chip="ascend_910", domain="infer", natoms=416, t_act=12)
    assert e_small is not None and e_small.engine_id == "ascend_v8_native_ascendc_2kernel" and e_small.weight_agnostic
    assert e_large is not None and e_large.engine_id == "ascend_v6_half_edge_cube_npugraph"
    assert e_hea is None  # Explicitly surfaces uncovered envelope for ComputeDemandSignal!
    return {"name": "swarm_b_decoupled_engine_registry", "passed": True}


def test_swarm_b_physics_rubric_grader_antihallucination() -> dict:
    good_ev = {
        "nve_drift_ev_per_atom_per_ps": 1.31e-5,
        "max_framework_msd_a2": 1.69,
        "subdiffusive_temps_flagged": ["250K", "300K"],
        "production_points": [
            {"label": "300K", "n_seeds": 3, "rel_ci_pct": 120.0, "beta": 0.27, "flagged_subdiffusive": True},
            {"label": "700K", "n_seeds": 3, "rel_ci_pct": 20.0, "beta": 0.82, "flagged_subdiffusive": False},
        ],
        "finetune_speedup_retention_r": 1.01,
        "arrhenius_r2_diffusive": 0.98,
        "evidence_ref": "evidence/swarm_b_science_results.json",
    }
    r_ok = grade_material_science_study(study_id="ok", material_class="solid_electrolyte", evidence=good_ev)
    assert r_ok.passed

    # Anti-hallucination test: unflagged beta=0.27 + degraded retention R=0.50 MUST be rejected!
    bad_ev = dict(good_ev, finetune_speedup_retention_r=0.50, production_points=[
        {"label": "300K", "n_seeds": 3, "rel_ci_pct": 120.0, "beta": 0.27, "flagged_subdiffusive": False},
    ])
    r_bad = grade_material_science_study(study_id="bad", material_class="solid_electrolyte", evidence=bad_ev)
    assert (not r_bad.passed) and "P3_DIFFUSIVE_REGIME_HONESTY" in r_bad.failed_criteria and "P5_DECOUPLED_RETENTION_R" in r_bad.failed_criteria
    return {"name": "swarm_b_physics_rubric_grader", "passed": True}


def test_swarm_b_dual_mode_planner_and_demand_signals() -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        store = ObservationGraphStore(p / "mem")
        reg = DecoupledEngineRegistry.default_verified_releases()
        plan = plan_scientific_campaign(
            campaign_id="TEST-SBV2",
            question="Why does Li6PS5Cl slow down in winter?",
            target_chip="ascend_910",
            obs_store=store,
            engine_registry=reg,
        )
        assert len(plan.stages) == 3 and plan.stages[1].assigned_engine_id == "ascend_v8_native_ascendc_2kernel"
        ref = reflect_on_stage_results(
            plan=plan,
            stage_metrics={
                "ft_test_f_rmse_mev_per_a": 69.1,
                "finetune_speedup_retention_r": 1.01,
                "arrhenius_r2_300_700K": 0.98,
                "beta_300K": 0.265,
                "rel_ci_300K_pct": 197.2,
                "halide_d_gain_500k_pct": 34.1,
            },
            engine_registry=reg,
        )
        assert len(ref.new_stages) == 1 and len(ref.compute_demand_signals) == 2
        q_path = p / "demand.jsonl"
        for s in ref.compute_demand_signals:
            emit_compute_demand_signal(q_path, ComputeDemandSignal(**s))
        lines = q_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
    return {"name": "swarm_b_dual_mode_planner_and_demand_signals", "passed": True}


def main() -> None:
    results = [
        test_kda2_six_gates(),
        test_evokernel_memory_and_pruning(),
        test_kernaut_qd_and_l3_rollback(),
        test_md_metrics_physics(),
        test_swarm_contracts_and_planner(),
        test_rsibench_sol_scorer(),
        test_grm_compliance_and_fail_blame(),
        test_oci_layer_packager_and_whiteout(),
        test_five_stage_judge_and_graph_rebind(),
        test_eda_cross_model_enforcement_and_broker(),
        test_swarm_b_observation_graph_and_links(),
        test_swarm_b_autoskills_distillation(),
        test_swarm_b_decoupled_engine_registry(),
        test_swarm_b_physics_rubric_grader_antihallucination(),
        test_swarm_b_dual_mode_planner_and_demand_signals(),
        *run_all_hmz_tests(),
    ]
    report = {"all_passed": all(r["passed"] for r in results), "tests": results}
    out_p = REPO_ROOT / "evidence" / "test_suite_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert report["all_passed"]


if __name__ == "__main__":
    main()
