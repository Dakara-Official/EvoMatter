"""Deterministic Physics Gate Evaluator and 3-Way Scientific Triage Engine (Option C).

Separates three fundamentally distinct scientific failure modes so Swarm B never wastes
fine-tuning when the simulation protocol is at fault, and never accepts broken physics:
  1. CONVERGED_VERIFIED               -> All gates green; auto-early-stop & report.
  2. CALIBRATE_POTENTIAL              -> Model/potential unreliable (F/E-RMSE, sigma_F, broken bonds,
                                         collapsed RDF) -> dispatch Inner Calibration Sub-Loop!
  3. REVISE_EXPERIMENT_OR_HYPOTHESIS  -> Model trustworthy, but MD protocol or hypothesis failed
                                         (caged beta < 0.75, high-T melting, NVE dt too large,
                                         low seed count, or falsified scientific hypothesis)
                                         -> iterate in Outer Science Loop!
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

from evomatter.swarm_b.spec import CampaignSpec, PhysicsGate

TriageDecision = Literal[
    "CONVERGED_VERIFIED",
    "CALIBRATE_POTENTIAL",
    "REVISE_EXPERIMENT_OR_HYPOTHESIS",
]


@dataclass
class GateResult:
    gate_id: str
    category: str
    metric_key: str
    observed: Optional[float]
    passed: bool
    detail: str
    required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationAction:
    """Action plan handed to Inner Loop (`swarm_b_potential_calibration`)."""

    qbc_frames_to_add: int
    train_steps: int
    pref_f_scale: float = 1.0
    pref_e_scale: float = 1.0
    bootstrap_bag_fraction: float = 0.75
    head_prior_std: float = 0.05
    calibrate_out_bias: bool = True
    focus_systems: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentRevisionAction:
    """Action plan handed back to Outer Loop (`swarm_b_science_discovery`)."""

    action_type: Literal[
        "EXTEND_MD_HORIZON",
        "LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS",
        "REDUCE_TIMESTEP",
        "INCREASE_ENSEMBLE_SEEDS",
        "REVISE_HYPOTHESIS_NEXT_CANDIDATE",
        "AUDIT_ENGINE_DISPATCH",
    ]
    md_duration_multiplier: float = 1.0
    dt_multiplier: float = 1.0
    temperature_delta_k: float = 0.0
    min_seeds: int = 3
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TriageVerdict:
    campaign_id: str
    decision: TriageDecision
    all_passed: bool
    gates_passed: int
    gates_total: int
    failed_gates: List[str]
    root_causes: List[str]
    gate_results: List[GateResult]
    calibration_action: Optional[CalibrationAction] = None
    experiment_action: Optional[ExperimentRevisionAction] = None
    needs_faster_engine: bool = False
    requested_speedup_factor: float = 1.0
    metrics_sha256: str = ""
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "decision": self.decision,
            "all_passed": self.all_passed,
            "gates_passed": self.gates_passed,
            "gates_total": self.gates_total,
            "failed_gates": self.failed_gates,
            "root_causes": self.root_causes,
            "gate_results": [g.to_dict() for g in self.gate_results],
            "calibration_action": self.calibration_action.to_dict() if self.calibration_action else None,
            "experiment_action": self.experiment_action.to_dict() if self.experiment_action else None,
            "needs_faster_engine": self.needs_faster_engine,
            "requested_speedup_factor": self.requested_speedup_factor,
            "metrics_sha256": self.metrics_sha256,
            "summary": self.summary,
        }


def _check_single_gate(gate: PhysicsGate, metrics: Dict[str, Any]) -> GateResult:
    raw = metrics.get(gate.metric_key)
    if raw is None:
        return GateResult(
            gate_id=gate.gate_id,
            category=gate.category,
            metric_key=gate.metric_key,
            observed=None,
            passed=False,
            detail=f"MISSING metric '{gate.metric_key}' ({gate.description})",
            required=gate.required,
        )

    val = float(raw)
    if gate.op == "<":
        ok = val < gate.threshold
        bound = f"< {gate.threshold}"
    elif gate.op == "<=":
        ok = val <= gate.threshold
        bound = f"<= {gate.threshold}"
    elif gate.op == ">":
        ok = val > gate.threshold
        bound = f"> {gate.threshold}"
    elif gate.op == ">=":
        ok = val >= gate.threshold
        bound = f">= {gate.threshold}"
    elif gate.op == "between":
        hi = gate.threshold_hi if gate.threshold_hi is not None else gate.threshold
        ok = gate.threshold <= val <= hi
        bound = f"in [{gate.threshold}, {hi}]"
    else:  # eq
        ok = abs(val - gate.threshold) <= 1e-9
        bound = f"== {gate.threshold}"

    status = "PASS" if ok else "FAIL"
    return GateResult(
        gate_id=gate.gate_id,
        category=gate.category,
        metric_key=gate.metric_key,
        observed=val,
        passed=ok,
        detail=f"{status}: {gate.metric_key}={val:.6g} (target {bound}; {gate.description})",
        required=gate.required,
    )


def evaluate_gates(spec: CampaignSpec, metrics: Dict[str, Any]) -> List[GateResult]:
    """Deterministically evaluate every PhysicsGate in `spec` against numeric `metrics`."""
    return [_check_single_gate(gate, metrics) for gate in spec.gates]


def _metrics_hash(metrics: Dict[str, Any]) -> str:
    raw = json.dumps(metrics, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def triage_round(
    spec: CampaignSpec,
    metrics: Dict[str, Any],
    *,
    current_cal_iter: int = 0,
    current_training_frames: int = 0,
    pool_size: int = 600,
    prev_metrics: Optional[Dict[str, Any]] = None,
) -> TriageVerdict:
    """Classify simulation results into the exact 3-way Option-C scientific decision."""
    results = evaluate_gates(spec, metrics)
    req_results = [r for r in results if r.required]
    failed = [r for r in req_results if not r.passed]
    passed_cnt = sum(1 for r in req_results if r.passed)
    total_cnt = len(req_results)
    m_hash = _metrics_hash(metrics)

    if not failed:
        return TriageVerdict(
            campaign_id=spec.campaign_id,
            decision="CONVERGED_VERIFIED",
            all_passed=True,
            gates_passed=passed_cnt,
            gates_total=total_cnt,
            failed_gates=[],
            root_causes=[],
            gate_results=results,
            metrics_sha256=m_hash,
            summary=f"ALL {passed_cnt}/{total_cnt} physics & accuracy gates GREEN; ready to auto-early-stop and deliver.",
        )

    failed_ids = [r.gate_id for r in failed]
    failed_cats = {r.category for r in failed}
    failed_keys = {r.metric_key for r in failed}
    root_causes: List[str] = []

    # Model reliability indicators (trigger Inner Calibration Sub-Loop)
    acc_failed = "chemical_accuracy" in failed_cats
    unc_failed = "uncertainty" in failed_cats
    bond_or_rdf_failed = bool(failed_keys & {"intact_h2o_pct", "goo_r1_a", "goo_g1", "broken_bond_pct"})
    # Framework melting can be high-T physics (T >= T_m) OR unphysical/untrained weights!
    fw_melted = "max_framework_msd_a2" in failed_keys
    nve_failed = "conservation" in failed_cats
    beta_caged = any("beta" in k for k in failed_keys)
    retention_failed = "retention" in failed_cats
    transport_failed = "transport" in failed_cats

    # Distinguish real high-T melting from unphysical/untrained potential:
    # 1. If weights are explicitly flagged untrained/synthetic, OR
    # 2. If framework ALREADY melts below 350 K (or kept melting despite cooling from a previous round),
    # then cooling further is physically nonsensical -> classify as POTENTIAL/WEIGHTS UNCALIBRATED!
    cur_temp = float(metrics.get("temperature_k", 600.0) or 600.0)
    untrained_weights = bool(metrics.get("synthetic_or_untrained_weights", False))
    prev_fw_melted = bool(
        prev_metrics is not None
        and float(prev_metrics.get("max_framework_msd_a2", 0.0) or 0.0) >= 0.8
        and float(prev_metrics.get("temperature_k", 9999.0) or 9999.0) > cur_temp
    )
    fw_requires_calibration = fw_melted and (untrained_weights or cur_temp <= 350.0 or prev_fw_melted)

    # Priority 1: Potential reliability is broken -> MUST calibrate MLIP in Inner Sub-Loop!
    if acc_failed or unc_failed or bond_or_rdf_failed or fw_requires_calibration:
        if acc_failed:
            root_causes.append("POTENTIAL_ACCURACY_INSUFFICIENT")
        if unc_failed:
            root_causes.append("ON_TRAJECTORY_UNCERTAINTY_HIGH")
        if bond_or_rdf_failed:
            root_causes.append("COVALENT_BOND_OR_STRUCTURE_COLLAPSE")
        if fw_requires_calibration:
            root_causes.append("FRAMEWORK_INSTABILITY_EVEN_AT_LOW_T_NEEDS_CALIBRATION")

        # Determine targeted systems with worst live uncertainty / error if reported
        per_sys = metrics.get("per_system_sigma_f_mev_a") or {}

        def _sig_val(v: Any) -> float:
            if isinstance(v, dict):
                return float(v.get("mean_mev_a") or v.get("p95_mev_a") or 0.0)
            return float(v or 0.0)

        focus_systems = [
            k for k, _v in sorted(per_sys.items(), key=lambda kv: -_sig_val(kv[1]))[:2]
        ] if isinstance(per_sys, dict) and per_sys else []

        # Adaptive QBC frame increment + hyperparameter adjustment (empirical PRO 6000 tuning):
        # Cold-start needs >=24 balanced frames (16 caused 888 meV/A committee spike on Iter 1);
        # subsequent QBC rounds add 25-35% of remaining unlabeled pool with smoothly scaled steps.
        if current_training_frames <= 0:
            add_frames = max(24, min(96, int(pool_size * 0.12)))
        else:
            add_frames = max(48, min(270, int(max(pool_size - current_training_frames, 0) * 0.30) or 60))

        train_steps = 4000 if current_cal_iter == 0 else min(12000, 6000 + 2500 * current_cal_iter)
        pref_f_scale = 2.0 if bond_or_rdf_failed else (1.5 if acc_failed else 1.0)
        pref_e_scale = 1.5 if ("e_rmse_shifted_mev_atom" in failed_keys) else 1.0

        cal_act = CalibrationAction(
            qbc_frames_to_add=add_frames,
            train_steps=train_steps,
            pref_f_scale=pref_f_scale,
            pref_e_scale=pref_e_scale,
            bootstrap_bag_fraction=0.75,
            head_prior_std=0.04,
            calibrate_out_bias=True,
            focus_systems=focus_systems,
            reason=(
                f"Dispatch Inner Potential Calibration: failed {failed_ids}; "
                f"run unsupervised QBC (+{add_frames} real DFT frames, 0 test leakage) + "
                f"Bootstrap committee fine-tuning ({train_steps} steps, pref_f x{pref_f_scale:.1f})."
            ),
        )
        return TriageVerdict(
            campaign_id=spec.campaign_id,
            decision="CALIBRATE_POTENTIAL",
            all_passed=False,
            gates_passed=passed_cnt,
            gates_total=total_cnt,
            failed_gates=failed_ids,
            root_causes=root_causes,
            gate_results=results,
            calibration_action=cal_act,
            metrics_sha256=m_hash,
            summary=cal_act.reason,
        )

    # Priority 2: Potential IS trustworthy (accuracy/uncertainty/bonds OK),
    # so the issue is EXPERIMENTAL PROTOCOL or SCIENTIFIC HYPOTHESIS -> Outer Loop revision!
    needs_faster = False
    req_speedup = 1.0

    if retention_failed:
        root_causes.append("ENGINE_RETENTION_DEGRADED")
        exp_act = ExperimentRevisionAction(
            action_type="AUDIT_ENGINE_DISPATCH",
            reason=f"Weight-agnostic speedup retention failed ({failed_ids}); audit shape/species dispatch.",
        )
        needs_faster = True
        req_speedup = 2.0
    elif nve_failed:
        root_causes.append("NVE_INTEGRATION_DRIFT_EXCESSIVE")
        exp_act = ExperimentRevisionAction(
            action_type="REDUCE_TIMESTEP",
            dt_multiplier=0.5,
            reason="Potential accuracy passed, but NVE drift exceeded limit; halve timestep dt_fs and re-verify.",
        )
    elif fw_melted:
        root_causes.append("HOST_FRAMEWORK_MELTING_AT_TARGET_T")
        exp_act = ExperimentRevisionAction(
            action_type="LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS",
            temperature_delta_k=-150.0,
            reason=(
                "Potential accuracy & uncertainty passed, but host framework melted (FW_MSD exceeded limit). "
                "Lower maximum temperature below T_m and revise stability hypothesis in Outer Science Loop."
            ),
        )
    elif beta_caged:
        root_causes.append("SUBDIFFUSIVE_CAGED_SAMPLING_TOO_SHORT")
        exp_act = ExperimentRevisionAction(
            action_type="EXTEND_MD_HORIZON",
            md_duration_multiplier=1.875,
            reason=(
                "Potential is calibrated, but low-T diffusive exponent beta < 0.75 (caged regime). "
                "Extend MD sampling horizon by 1.875x (e.g., 400 -> 750 ps) without wasteful retraining."
            ),
        )
        needs_faster = float(metrics.get("md_wall_seconds", 0.0) or 0.0) > 120.0
        req_speedup = 2.0 if needs_faster else 1.0
    elif transport_failed:
        root_causes.append("HYPOTHESIS_TREND_OR_CONVERGENCE_NOT_MET")
        if int(metrics.get("n_seeds", 3) or 3) < 3 or float(metrics.get("rel_ci_pct", 0.0) or 0.0) > 35.0:
            exp_act = ExperimentRevisionAction(
                action_type="INCREASE_ENSEMBLE_SEEDS",
                min_seeds=max(5, int(metrics.get("n_seeds", 3) or 3) + 2),
                reason="Transport gate failed with noisy statistics; expand independent Boltzmann seeds & extend MD.",
            )
        else:
            exp_act = ExperimentRevisionAction(
                action_type="REVISE_HYPOTHESIS_NEXT_CANDIDATE",
                reason=(
                    f"Potential is accurate and conserved, yet transport/property gate {failed_ids} failed. "
                    "Treat current hypothesis as falsified or incomplete; propose next candidate or control condition."
                ),
            )
    else:
        root_causes.append("UNCLASSIFIED_EXPERIMENTAL_FAILURE")
        exp_act = ExperimentRevisionAction(
            action_type="REVISE_HYPOTHESIS_NEXT_CANDIDATE",
            reason=f"Revise outer experiment/hypothesis to address {failed_ids}.",
        )

    return TriageVerdict(
        campaign_id=spec.campaign_id,
        decision="REVISE_EXPERIMENT_OR_HYPOTHESIS",
        all_passed=False,
        gates_passed=passed_cnt,
        gates_total=total_cnt,
        failed_gates=failed_ids,
        root_causes=root_causes,
        gate_results=results,
        experiment_action=exp_act,
        needs_faster_engine=needs_faster,
        requested_speedup_factor=req_speedup,
        metrics_sha256=m_hash,
        summary=exp_act.reason,
    )
