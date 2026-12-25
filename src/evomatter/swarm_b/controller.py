"""Nested Dual-Loop State Machine Controller for Swarm B (Option C).

Outer Loop (Materials Discovery & Hypothesis Iteration):
  Executes planned MD/property experiments and applies 3-way deterministic physics triage.
Inner Sub-Loop (Potential Calibration):
  Invoked ONLY when the potential fails accuracy, on-trajectory uncertainty, or bonding/structure
  gates — runs QBC retrieval + sub-second fine-tuning + 0-recompile hot-swap until ALL calibration
  gates turn GREEN, then hands the trusted checkpoint back to the Outer Loop.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evomatter.swarm_b.spec import CampaignSpec
from evomatter.swarm_b.tools import (
    tool_check_physics,
    tool_export_report,
    tool_init_campaign,
    tool_plan_qbc_action,
    tool_resolve_engines,
)
from evomatter.swarm_b.triage import CalibrationAction, ExperimentRevisionAction


@dataclass
class IterationRecord:
    outer_round: int
    cal_iter: int
    qbc_plan: Dict[str, Any]
    checkpoint_id: str
    verdict: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoundRecord:
    outer_round: int
    checkpoint_id: str
    experiment_config: Dict[str, Any]
    verdict: Dict[str, Any]
    calibration_iters_run: List[IterationRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "outer_round": self.outer_round,
            "checkpoint_id": self.checkpoint_id,
            "experiment_config": self.experiment_config,
            "verdict": self.verdict,
            "calibration_iters_run": [c.to_dict() for c in self.calibration_iters_run],
        }


@dataclass
class DualLoopOutcome:
    campaign_id: str
    converged: bool
    final_decision: str
    outer_rounds_executed: int
    calibration_runs_triggered: int
    total_calibration_iters: int
    final_checkpoint_id: str
    resolved_engines: Dict[str, Any]
    rounds: List[RoundRecord] = field(default_factory=list)
    report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "converged": self.converged,
            "final_decision": self.final_decision,
            "outer_rounds_executed": self.outer_rounds_executed,
            "calibration_runs_triggered": self.calibration_runs_triggered,
            "total_calibration_iters": self.total_calibration_iters,
            "final_checkpoint_id": self.final_checkpoint_id,
            "resolved_engines": self.resolved_engines,
            "rounds": [r.to_dict() for r in self.rounds],
            "report_path": self.report_path,
        }


# Callback signatures for real GPU runners or deterministic test harnesses:
#   run_experiment_fn(outer_round, checkpoint_id, exp_config, engines) -> metrics dict
#   run_calibration_step_fn(cal_iter, checkpoint_id, qbc_plan, engines) -> (new_checkpoint_id, metrics dict)
ExperimentFn = Callable[[int, str, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
CalibrationStepFn = Callable[[int, str, Dict[str, Any], Dict[str, Any]], tuple[str, Dict[str, Any]]]


class DualLoopScienceController:
    """Executes the Option-C nested Outer Science + Inner Calibration loops with disk provenance."""

    def __init__(
        self,
        *,
        spec: CampaignSpec,
        run_dir: Path,
        run_experiment_fn: ExperimentFn,
        run_calibration_step_fn: CalibrationStepFn,
        pool_size: int = 600,
        initial_checkpoint_id: str = "pretrained-dev.pt",
    ) -> None:
        self.spec = spec
        self.run_dir = Path(run_dir)
        self.run_experiment_fn = run_experiment_fn
        self.run_calibration_step_fn = run_calibration_step_fn
        self.pool_size = pool_size
        self.initial_checkpoint_id = initial_checkpoint_id

    def _apply_experiment_revision(
        self, exp_cfg: Dict[str, Any], rev: Dict[str, Any]
    ) -> Dict[str, Any]:
        updated = dict(exp_cfg)
        act = rev.get("action_type", "")
        if act == "EXTEND_MD_HORIZON":
            mult = float(rev.get("md_duration_multiplier", 1.875))
            updated["md_duration_ps"] = round(float(updated["md_duration_ps"]) * mult, 2)
        elif act == "REDUCE_TIMESTEP":
            mult = float(rev.get("dt_multiplier", 0.5))
            updated["dt_fs"] = round(float(updated["dt_fs"]) * mult, 4)
        elif act == "LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS":
            delta = float(rev.get("temperature_delta_k", -150.0))
            temps = [float(t) for t in updated["temperatures_k"]]
            if temps:
                mx = max(temps)
                # Guard physical temperature floor (>= 250 K); do not blindly cool to cryogenic T!
                new_t = max(250.0, round(mx + delta, 1))
                updated["temperatures_k"] = [new_t if t == mx else t for t in temps]
            updated["hypothesis_revision"] = int(updated.get("hypothesis_revision", 0)) + 1
        elif act == "INCREASE_ENSEMBLE_SEEDS":
            updated["n_seeds"] = max(int(updated["n_seeds"]), int(rev.get("min_seeds", 5)))
        elif act == "REVISE_HYPOTHESIS_NEXT_CANDIDATE":
            updated["hypothesis_revision"] = int(updated.get("hypothesis_revision", 0)) + 1
        updated["last_revision_action"] = act
        return updated

    def run(self) -> DualLoopOutcome:
        init_res = tool_init_campaign(self.run_dir, self.spec)
        if not init_res["ok"]:
            raise ValueError(f"Campaign physical setup check failed: {init_res['setup_check']['violations']}")

        engines = tool_resolve_engines(
            target_chip=self.spec.target_chip,
            natoms=self.spec.natoms,
            t_act=self.spec.t_act,
        )

        hyp0 = self.spec.hypotheses[0]
        exp_cfg: Dict[str, Any] = {
            "hypothesis_id": hyp0.hypothesis_id,
            "candidate_systems": list(hyp0.candidate_systems),
            "temperatures_k": list(hyp0.temperatures_k),
            "md_duration_ps": hyp0.md_duration_ps,
            "dt_fs": hyp0.dt_fs,
            "n_seeds": hyp0.n_seeds,
            "hypothesis_revision": 0,
        }
        checkpoint_id = self.initial_checkpoint_id
        current_frames = 0
        cal_runs = 0
        total_cal_iters = 0
        rounds: List[RoundRecord] = []
        final_decision = "REVISE_EXPERIMENT_OR_HYPOTHESIS"
        converged = False

        for outer_round in range(1, self.spec.max_science_rounds + 1):
            r_dir = self.run_dir / f"round_{outer_round:02d}"
            r_dir.mkdir(parents=True, exist_ok=True)

            metrics = self.run_experiment_fn(outer_round, checkpoint_id, dict(exp_cfg), engines)
            m_path = r_dir / "metrics.json"
            m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            checked = tool_check_physics(
                run_dir=self.run_dir,
                metrics_path=m_path,
                out_verdict_path=r_dir / "verdict.json",
                current_cal_iter=total_cal_iters,
                current_training_frames=current_frames,
                pool_size=self.pool_size,
            )
            if not checked["ok"]:
                raise RuntimeError(f"Physics checker error: {checked.get('error')}")
            verdict = checked["verdict"]
            decision = verdict["decision"]
            rec = RoundRecord(
                outer_round=outer_round,
                checkpoint_id=checkpoint_id,
                experiment_config=dict(exp_cfg),
                verdict=verdict,
            )

            if decision == "CONVERGED_VERIFIED":
                rounds.append(rec)
                final_decision = decision
                converged = True
                break

            if decision == "CALIBRATE_POTENTIAL":
                cal_runs += 1
                cal_verdict = verdict
                for cal_iter in range(1, self.spec.max_calibration_iters + 1):
                    qbc_plan = tool_plan_qbc_action(
                        verdict=cal_verdict,
                        pool_size=self.pool_size,
                        current_frames=current_frames,
                        current_iter=total_cal_iters,
                    )
                    total_cal_iters += 1
                    current_frames = int(qbc_plan["new_total_frames"])

                    checkpoint_id, cal_metrics = self.run_calibration_step_fn(
                        cal_iter, checkpoint_id, qbc_plan, engines
                    )
                    c_dir = r_dir / f"cal_iter_{cal_iter:02d}"
                    c_dir.mkdir(parents=True, exist_ok=True)
                    cm_path = c_dir / "metrics.json"
                    cm_path.write_text(
                        json.dumps(cal_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    c_checked = tool_check_physics(
                        run_dir=self.run_dir,
                        metrics_path=cm_path,
                        out_verdict_path=c_dir / "verdict.json",
                        current_cal_iter=total_cal_iters,
                        current_training_frames=current_frames,
                        pool_size=self.pool_size,
                    )
                    if not c_checked["ok"]:
                        raise RuntimeError(f"Calibration physics checker error: {c_checked.get('error')}")
                    cal_verdict = c_checked["verdict"]
                    rec.calibration_iters_run.append(
                        IterationRecord(
                            outer_round=outer_round,
                            cal_iter=cal_iter,
                            qbc_plan=qbc_plan,
                            checkpoint_id=checkpoint_id,
                            verdict=cal_verdict,
                        )
                    )
                    # Stop inner calibration as soon as potential reliability gates pass
                    # (either ALL GREEN or only outer experiment/hypothesis gates remain)
                    if cal_verdict["decision"] != "CALIBRATE_POTENTIAL":
                        break

                rounds.append(rec)
                final_decision = cal_verdict["decision"]
                if final_decision == "CONVERGED_VERIFIED":
                    converged = True
                    break
                if final_decision == "REVISE_EXPERIMENT_OR_HYPOTHESIS" and cal_verdict.get("experiment_action"):
                    exp_cfg = self._apply_experiment_revision(exp_cfg, cal_verdict["experiment_action"])
                continue

            # REVISE_EXPERIMENT_OR_HYPOTHESIS -> stay in Outer Loop without wasting fine-tuning!
            rounds.append(rec)
            final_decision = decision
            if verdict.get("experiment_action"):
                exp_cfg = self._apply_experiment_revision(exp_cfg, verdict["experiment_action"])

        exported = tool_export_report(self.run_dir)
        return DualLoopOutcome(
            campaign_id=self.spec.campaign_id,
            converged=converged,
            final_decision=final_decision,
            outer_rounds_executed=len(rounds),
            calibration_runs_triggered=cal_runs,
            total_calibration_iters=total_cal_iters,
            final_checkpoint_id=checkpoint_id,
            resolved_engines=engines,
            rounds=rounds,
            report_path=exported.get("report_json") if exported.get("ok") else None,
        )
