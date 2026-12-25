"""Composable Atomic Tool Layer for Swarm B (JSON-in / JSON-out, CLI & Python callable).

Replaces ad-hoc monolithic scripts and keyword-regex hooks with explicit, verifiable,
artifact-backed scientific tools that any Humanize agent or Python runner can invoke cleanly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evomatter.registry.engine_contract import DecoupledEngineRegistry
from evomatter.swarm_b.spec import (
    CampaignSpec,
    validate_physical_setup,
)
from evomatter.swarm_b.triage import triage_round

ROLE_SKILL_MAP: Dict[str, str] = {
    "planner": "swarm-b-scientific-planning",
    "experimenter": "swarm-b-md-execution",
    "scientist": "swarm-b-md-execution",
    "critic": "swarm-b-physics-triage",
    "physics_grader": "swarm-b-physics-triage",
    "physics_judge": "swarm-b-physics-triage",
    "calibrator": "swarm-b-active-calibration",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tool_load_role_skill(repo_root: Path, role: str) -> str:
    """Load the operational SKILL.md handbook bound to a Swarm B workflow role."""
    skill_name = ROLE_SKILL_MAP.get(role)
    if not skill_name:
        return ""
    skill_path = Path(repo_root) / "skills" / skill_name / "SKILL.md"
    if not skill_path.is_file():
        return ""
    return skill_path.read_text(encoding="utf-8").strip()


def tool_init_campaign(run_dir: Path, spec: CampaignSpec) -> Dict[str, Any]:
    """Validate hard physical setup invariants and freeze `campaign_spec.json` on disk."""
    check = validate_physical_setup(spec)
    if not check.ok:
        return {
            "ok": False,
            "campaign_id": spec.campaign_id,
            "setup_check": check.to_dict(),
            "spec_path": None,
        }

    spec.freeze()
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    spec_path = run_path / "campaign_spec.json"
    spec_path.write_text(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "campaign_id": spec.campaign_id,
        "frozen_sha256": spec.frozen_sha256,
        "setup_check": check.to_dict(),
        "spec_path": str(spec_path),
    }


def tool_resolve_engines(
    *,
    target_chip: str,
    natoms: int,
    t_act: int,
    n_replicas: int = 1,
    train_natoms: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve verified MD/infer (single-replica + batched ensemble) AND training engines."""
    reg = DecoupledEngineRegistry.default_verified_releases()
    md_spec = reg.resolve(chip=target_chip, domain="infer", natoms=natoms, t_act=t_act)
    batch_spec = None
    if n_replicas >= 2:
        # Prefer explicit batched MD engine (domain="infer_batch" or "batch" in engine_id) for multi-seed ensembles!
        batch_spec = reg.resolve(chip=target_chip, domain="infer_batch", natoms=natoms, t_act=t_act)
        if batch_spec is None:
            for r in reg.active_releases():
                if (
                    r.chip == target_chip
                    and r.domain in ("infer", "infer_batch")
                    and "batch" in r.engine_id.lower()
                    and r.min_atoms <= natoms <= r.max_atoms
                    and t_act <= r.max_active_species
                ):
                    batch_spec = r
                    break
    tr_spec = reg.resolve(
        chip=target_chip,
        domain="train",
        natoms=train_natoms if train_natoms is not None else min(natoms, 512),
        t_act=t_act,
    )
    selected_md = batch_spec if batch_spec is not None else md_spec
    return {
        "target_chip": target_chip,
        "envelope": {"natoms": natoms, "t_act": t_act, "n_replicas": n_replicas},
        "md_engine": selected_md.to_dict() if selected_md is not None else {
            "engine_id": f"UNCOVERED_MD({target_chip}/N={natoms}/T={t_act})",
            "verified_sol_score": 0.0,
            "weight_agnostic": True,
        },
        "single_replica_engine": md_spec.to_dict() if md_spec is not None else None,
        "train_engine": tr_spec.to_dict() if tr_spec is not None else {
            "engine_id": f"UNCOVERED_TRAIN({target_chip}/T={t_act})",
            "verified_sol_score": 0.0,
            "weight_agnostic": True,
        },
        "both_resolved": (selected_md is not None) and (tr_spec is not None),
        "zero_recompile_ready": bool(selected_md is not None and selected_md.weight_agnostic),
    }


def tool_check_physics(
    *,
    run_dir: Path,
    metrics_path: Path,
    out_verdict_path: Optional[Path] = None,
    current_cal_iter: int = 0,
    current_training_frames: int = 0,
    pool_size: int = 600,
) -> Dict[str, Any]:
    """Deterministically verify frozen spec integrity, grade metrics, and emit `verdict.json`."""
    run_path = Path(run_dir)
    spec_path = run_path / "campaign_spec.json"
    if not spec_path.is_file():
        return {"ok": False, "error": f"Missing frozen campaign_spec.json in {run_path}"}

    spec = CampaignSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    if not spec.verify_integrity():
        return {
            "ok": False,
            "error": (
                "ANTI-TAMPER BLOCK: campaign_spec.json frozen_sha256 mismatch! "
                "Acceptance gates or dataset split cannot be modified mid-campaign."
            ),
        }

    mpath = Path(metrics_path)
    if not mpath.is_file():
        return {"ok": False, "error": f"Missing metrics file: {mpath}"}

    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    # Detect previous round's metrics (if any) so triage can spot non-convergence / melting-despite-cooling
    prev_metrics: Optional[Dict[str, Any]] = None
    all_m = sorted(p for p in run_path.rglob("metrics.json") if p.resolve() != mpath.resolve())
    if all_m:
        try:
            prev_metrics = json.loads(all_m[-1].read_text(encoding="utf-8"))
        except Exception:
            prev_metrics = None

    verdict = triage_round(
        spec,
        metrics,
        current_cal_iter=current_cal_iter,
        current_training_frames=current_training_frames,
        pool_size=pool_size,
        prev_metrics=prev_metrics,
    )
    vpath = Path(out_verdict_path) if out_verdict_path is not None else (mpath.parent / "verdict.json")
    vpath.parent.mkdir(parents=True, exist_ok=True)
    payload = verdict.to_dict()
    payload["checked_at_utc"] = _utc_now()
    payload["metrics_path"] = str(mpath)
    vpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "verdict_path": str(vpath), "verdict": payload}


def tool_plan_qbc_action(
    *,
    verdict: Dict[str, Any],
    pool_size: int,
    current_frames: int,
    current_iter: int,
) -> Dict[str, Any]:
    """Return an explicit, zero-leakage QBC + Bootstrap ensemble training recipe."""
    cal = verdict.get("calibration_action") or {}
    remaining = max(0, pool_size - current_frames)
    requested = int(cal.get("qbc_frames_to_add", max(12, min(120, remaining))))
    actual_add = min(requested, remaining)
    return {
        "iter": current_iter + 1,
        "selection_method": "unsupervised_bootstrap_committee_qbc",
        "zero_test_leakage": True,
        "frames_to_add": actual_add,
        "new_total_frames": current_frames + actual_add,
        "pool_coverage_pct": round(100.0 * (current_frames + actual_add) / max(1, pool_size), 2),
        "committee_members": 2,
        "bootstrap_bag_fraction": float(cal.get("bootstrap_bag_fraction", 0.75)),
        "head_prior_std": float(cal.get("head_prior_std", 0.05)),
        "calibrate_out_bias": bool(cal.get("calibrate_out_bias", True)),
        "allow_tf32": False,
        "train_steps": int(cal.get("train_steps", 6000)),
        "pref_f_scale": float(cal.get("pref_f_scale", 1.0)),
        "pref_e_scale": float(cal.get("pref_e_scale", 1.0)),
        "focus_systems": list(cal.get("focus_systems", [])),
    }


def tool_verify_artifacts(run_dir: Path) -> Dict[str, Any]:
    """Artifact-backed anti-hallucination gate replacing fragile keyword regex hooks."""
    run_path = Path(run_dir)
    errors: List[str] = []

    spec_path = run_path / "campaign_spec.json"
    if not spec_path.is_file():
        errors.append("Missing campaign_spec.json")
    else:
        spec = CampaignSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
        if not spec.verify_integrity():
            errors.append("campaign_spec.json frozen_sha256 integrity check FAILED")

    metrics_files = sorted(run_path.rglob("metrics.json"))
    verdict_files = sorted(run_path.rglob("verdict.json"))
    if not metrics_files:
        errors.append("No real metrics.json artifact found on disk")
    if not verdict_files:
        errors.append("No deterministic verdict.json artifact found on disk")

    latest_verdict: Optional[Dict[str, Any]] = None
    if verdict_files:
        latest_verdict = json.loads(verdict_files[-1].read_text(encoding="utf-8"))
        if "decision" not in latest_verdict or "metrics_sha256" not in latest_verdict:
            errors.append("Latest verdict.json is missing required decision/metrics_sha256 fields")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "metrics_count": len(metrics_files),
        "verdict_count": len(verdict_files),
        "latest_decision": (latest_verdict or {}).get("decision"),
        "latest_all_passed": (latest_verdict or {}).get("all_passed"),
    }


def tool_export_report(run_dir: Path) -> Dict[str, Any]:
    """Synthesize deterministic, evidence-bound final_report.json & summary.md from disk."""
    run_path = Path(run_dir)
    check = tool_verify_artifacts(run_path)
    if not check["ok"]:
        return {"ok": False, "verification": check}

    spec = CampaignSpec.from_dict(json.loads((run_path / "campaign_spec.json").read_text(encoding="utf-8")))
    verdicts = [
        {"path": str(p.relative_to(run_path)), **json.loads(p.read_text(encoding="utf-8"))}
        for p in sorted(run_path.rglob("verdict.json"))
    ]
    latest = verdicts[-1]
    report = {
        "schema_version": "evomatter.swarm_b_report.v1",
        "generated_at_utc": _utc_now(),
        "campaign_id": spec.campaign_id,
        "domain": spec.domain,
        "scientific_goal": spec.scientific_goal,
        "frozen_spec_sha256": spec.frozen_sha256,
        "converged": bool(latest.get("all_passed", False)),
        "final_decision": latest.get("decision"),
        "final_gates_passed": latest.get("gates_passed"),
        "final_gates_total": latest.get("gates_total"),
        "verdict_history": verdicts,
    }
    out_json = run_path / "final_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# Swarm B Campaign Report: `{spec.campaign_id}`",
        "",
        f"- **Scientific Goal**: {spec.scientific_goal}",
        f"- **Domain**: `{spec.domain}` | **Target Chip**: `{spec.target_chip}`",
        f"- **Frozen Contract SHA-256**: `{spec.frozen_sha256[:16]}`",
        f"- **Final Decision**: **{report['final_decision']}** (`{report['final_gates_passed']}/{report['final_gates_total']}` gates)",
        "",
        "## Gate Verification Ledger (Final)",
    ]
    for g in latest.get("gate_results", []):
        lines.append(f"- `{g['gate_id']}`: {g['detail']}")
    out_md = run_path / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"ok": True, "report_json": str(out_json), "summary_md": str(out_md), "report": report}
