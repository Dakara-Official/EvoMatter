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
    lr_scale: float = 1.0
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
        "RAISE_MELT_TEMPERATURE",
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

    # Hard physical sanity check (Iterations 7 & 9 empirical catches from live L4 AgPd & Ascend 910B4 H2O):
    # An exploded MD trajectory (NaN/Inf, MSD > 1e4 A^2, sigma_F > 5000 meV/A, NVE > 1.0, or fast-fail abort)
    # MUST NEVER falsely satisfy a `>=` threshold like `min_liquid_msd_a2 >= 10.0`!
    # Crucially, distinguish:
    #   (A) INTEGRATOR_TIMESTEP_BLOWUP: static held-out DFT accuracy PASSED & dt_fs exceeds mass-scaled
    #       Verlet Nyquist stability limit (e.g. >0.55 fs for H-bearing systems) -> Outer REDUCE_TIMESTEP!
    #   (B) MD_TRAJECTORY_EXPLOSION_OVERFIT: static accuracy FAILED or dt_fs already safe -> Inner CALIBRATE_POTENTIAL!
    import math
    explosion_reasons: List[str] = []
    if bool(metrics.get("md_aborted_instability", False)):
        explosion_reasons.append(f"md_aborted:{metrics.get('md_abort_reason', 'instability')}")
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
            explosion_reasons.append(f"{k}=nonfinite")
    if float(metrics.get("min_liquid_msd_a2", 0.0) or 0.0) > 1e4 or float(metrics.get("mean_liquid_msd_a2", 0.0) or 0.0) > 1e4:
        explosion_reasons.append("liquid_msd>1e4_A2")
    if float(metrics.get("max_framework_msd_a2", 0.0) or 0.0) > 1e4:
        explosion_reasons.append("fw_msd>1e4_A2")
    if float(metrics.get("sigma_f_md_mev_a", 0.0) or 0.0) > 5000.0:
        explosion_reasons.append("sigma_f>5000_meV_A")
    if float(metrics.get("nve_drift_ev_per_atom_per_ps", 0.0) or 0.0) > 1.0:
        explosion_reasons.append("nve_drift>1.0")

    if explosion_reasons:
        static_acc_ok = not any(r.category == "chemical_accuracy" for r in failed)
        sig_test = metrics.get("sigma_f_test_mev_a")
        static_unc_ok = (sig_test is None) or (float(sig_test) <= 60.0)
        cur_dt = float(metrics.get("dt_fs", 0.0) or 0.0)
        sp_list = [str(s) for s in (metrics.get("species_order") or [])]
        if "H" in sp_list or spec.domain == "molecular_liquid":
            safe_dt_fs = 0.55
        elif any(s in {"Li", "Be", "B", "C", "N", "O", "F"} for s in sp_list) or spec.domain == "solid_electrolyte":
            safe_dt_fs = 1.5
        else:
            safe_dt_fs = 2.5

        if static_acc_ok and static_unc_ok and cur_dt > safe_dt_fs:
            exp_act = ExperimentRevisionAction(
                action_type="REDUCE_TIMESTEP",
                dt_multiplier=0.5,
                reason=(
                    f"INTEGRATOR_TIMESTEP_BLOWUP ({explosion_reasons}): static DFT accuracy PASSED "
                    f"(sigma_f_test={sig_test}) while dt_fs={cur_dt:.3g} exceeds mass-scaled Verlet "
                    f"stability bound ({safe_dt_fs:.2f} fs). Halve dt_fs in Outer Loop with ZERO retraining."
                ),
            )
            return TriageVerdict(
                campaign_id=spec.campaign_id,
                decision="REVISE_EXPERIMENT_OR_HYPOTHESIS",
                all_passed=False,
                gates_passed=passed_cnt,
                gates_total=total_cnt,
                failed_gates=list(dict.fromkeys([r.gate_id for r in failed] + ["INTEGRATOR_TIMESTEP_BLOWUP"])),
                root_causes=["INTEGRATOR_TIMESTEP_BLOWUP"],
                gate_results=results,
                experiment_action=exp_act,
                metrics_sha256=m_hash,
                summary=exp_act.reason,
            )

        add_frames = max(24, min(120, int(max(pool_size - current_training_frames, 0) * 0.25) or 32))
        safe_steps = max(1500, min(3500, int(max(1, current_training_frames + add_frames) * 35)))
        cal_act = CalibrationAction(
            qbc_frames_to_add=add_frames,
            train_steps=safe_steps,
            pref_f_scale=1.5,
            pref_e_scale=1.0,
            lr_scale=0.5,
            bootstrap_bag_fraction=0.85,
            head_prior_std=0.02,
            calibrate_out_bias=True,
            reason=(
                f"MD_TRAJECTORY_EXPLOSION_OVERFIT ({explosion_reasons}): reject exploded MD, "
                f"halve lr_scale=0.5, cap train_steps={safe_steps} proportional to pool, and add +{add_frames} QBC frames."
            ),
        )
        return TriageVerdict(
            campaign_id=spec.campaign_id,
            decision="CALIBRATE_POTENTIAL",
            all_passed=False,
            gates_passed=0,
            gates_total=total_cnt,
            failed_gates=list(dict.fromkeys([r.gate_id for r in failed] + ["PHYSICAL_SANITY_EXPLOSION"])),
            root_causes=["MD_TRAJECTORY_EXPLOSION_OVERFIT"],
            gate_results=results,
            calibration_action=cal_act,
            metrics_sha256=m_hash,
            summary=cal_act.reason,
        )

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
    cur_fw_msd = float(metrics.get("max_framework_msd_a2", 0.0) or 0.0)
    prev_fw_msd = float(prev_metrics.get("max_framework_msd_a2", 0.0) or 0.0) if prev_metrics is not None else 0.0
    prev_temp = float(prev_metrics.get("temperature_k", 9999.0) or 9999.0) if prev_metrics is not None else 9999.0
    # Only blame the potential for persistent melting after cooling if T is already moderate (<= 600 K)
    # OR if cooling failed to reduce FW_MSD at all (unphysical non-monotonic instability).
    prev_fw_melted_unphysical = bool(
        prev_metrics is not None
        and prev_fw_msd >= 0.8
        and prev_temp > cur_temp
        and (cur_temp <= 600.0 or cur_fw_msd >= prev_fw_msd)
    )
    fw_requires_calibration = fw_melted and (untrained_weights or cur_temp <= 350.0 or prev_fw_melted_unphysical)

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
    elif "min_liquid_msd_a2" in failed_keys:
        obs_msd = float(metrics.get("min_liquid_msd_a2", 0.0) or 0.0)
        if obs_msd < 1.5:
            root_causes.append("SUPERHEATED_SOLID_METASTABLE_NOT_MELTED")
            exp_act = ExperimentRevisionAction(
                action_type="RAISE_MELT_TEMPERATURE",
                temperature_delta_k=400.0,
                md_duration_multiplier=1.5,
                reason=(
                    f"Potential is accurate and NVE-conserved, but min_liquid_msd_a2={obs_msd:.3f} A^2 (<1.5) "
                    "indicates a metastable superheated solid lattice. Raise melt/production temperature by +400 K "
                    "in Outer Loop (ZERO extra fine-tuning)."
                ),
            )
        else:
            root_causes.append("LIQUID_DIFFUSION_WINDOW_TOO_SHORT")
            exp_act = ExperimentRevisionAction(
                action_type="EXTEND_MD_HORIZON",
                md_duration_multiplier=2.0,
                reason=(
                    f"System is already melted (min_liquid_msd_a2={obs_msd:.2f} A^2) but below target threshold. "
                    "Double production MD window in Outer Loop without retraining."
                ),
            )
    elif transport_failed:
        root_causes.append("HYPOTHESIS_TREND_OR_CONVERGENCE_NOT_MET")
        n_seeds_obs = int(metrics.get("n_seeds", 0) or 0)
        rel_ci_obs = float(metrics.get("rel_ci_pct", 0.0) or 0.0)
        prev_was_transport = bool(
            prev_metrics is not None
            and float(prev_metrics.get("n_seeds", 0) or 0) >= 8
        )
        # Statistical-power discipline (Iteration 6 empirical fix from live L4 Battery run):
        # Never declare a scientific hypothesis falsified on short/low-seed transport sampling!
        # First expand seeds & sampling horizon; only if high-statistics MD still misses a subtle
        # barrier trend while F-RMSE > 58 meV/A, trigger one precision-refinement calibration!
        if (n_seeds_obs < 8 or rel_ci_obs > 20.0) and not prev_was_transport:
            exp_act = ExperimentRevisionAction(
                action_type="INCREASE_ENSEMBLE_SEEDS",
                md_duration_multiplier=2.0,
                min_seeds=max(8, n_seeds_obs + 4),
                reason=(
                    f"Transport gate {failed_ids} missed on limited statistical sampling "
                    f"(n_seeds={n_seeds_obs or 'unspecified'}, rel_ci_pct={rel_ci_obs:.1f}%). "
                    "Double production sampling window and expand independent Boltzmann seeds before falsifying."
                ),
            )
        elif (
            float(metrics.get("f_rmse_mev_a", 0.0) or 0.0) > 58.0
            and current_cal_iter < 3
            and current_training_frames < int(pool_size * 0.5)
        ):
            root_causes.append("BORDERLINE_BARRIER_PRECISION_REFINEMENT")
            add_frames = max(120, min(270, int(max(pool_size - current_training_frames, 0) * 0.20) or 120))
            cal_act = CalibrationAction(
                qbc_frames_to_add=add_frames,
                train_steps=min(12000, 5000 + 1500 * current_cal_iter),
                pref_f_scale=1.5,
                pref_e_scale=1.5,
                bootstrap_bag_fraction=0.75,
                head_prior_std=0.04,
                calibrate_out_bias=True,
                reason=(
                    f"High-statistics transport gate {failed_ids} still borderline while F-RMSE="
                    f"{metrics.get('f_rmse_mev_a')} meV/A (>58). Trigger targeted QBC barrier refinement "
                    f"(+{add_frames} frames) before declaring hypothesis falsified."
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
        else:
            exp_act = ExperimentRevisionAction(
                action_type="REVISE_HYPOTHESIS_NEXT_CANDIDATE",
                reason=(
                    f"Potential is high-precision and high-statistics MD converged, yet transport gate {failed_ids} failed. "
                    "Record falsified hypothesis honestly and propose next candidate or control condition."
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
