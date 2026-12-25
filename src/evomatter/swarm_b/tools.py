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
        "lr_scale": float(cal.get("lr_scale", 1.0)),
        "pref_f_scale": float(cal.get("pref_f_scale", 1.0)),
        "pref_e_scale": float(cal.get("pref_e_scale", 1.0)),
        "focus_systems": list(cal.get("focus_systems", [])),
    }


def tool_verify_artifacts(run_dir: Path, *, phase: str = "execute") -> Dict[str, Any]:
    """Phase-aware artifact-backed anti-hallucination gate replacing fragile keyword regex hooks.

    Phases:
      - `plan`: verifies frozen `campaign_spec.json` SHA-256 integrity only.
      - `execute` / `final`: also requires real `metrics.json` and deterministic `verdict.json`.
    """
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
    if phase != "plan":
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
        "phase": phase,
        "errors": errors,
        "metrics_count": len(metrics_files),
        "verdict_count": len(verdict_files),
        "latest_decision": (latest_verdict or {}).get("decision"),
        "latest_all_passed": (latest_verdict or {}).get("all_passed"),
    }


def tool_apply_protocol_revision(
    *,
    run_dir: Path,
    verdict_path: Path,
    min_temp_k: float = 250.0,
) -> Dict[str, Any]:
    """Deterministically apply an Outer Loop `experiment_action` to `<run_dir>/protocol_state.json`.

    Prevents prompt drift across multi-round scientific experiments by keeping exact numeric
    simulation parameters (`md_duration_ps`, `dt_fs`, `temperature_k`, `n_seeds`) on disk.
    """
    run_path = Path(run_dir)
    spec_path = run_path / "campaign_spec.json"
    if not spec_path.is_file():
        return {"ok": False, "error": f"Missing campaign_spec.json in {run_path}"}
    vpath = Path(verdict_path)
    if not vpath.is_file():
        return {"ok": False, "error": f"Missing verdict.json at {vpath}"}

    spec = CampaignSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    verdict = json.loads(vpath.read_text(encoding="utf-8"))
    state_path = run_path / "protocol_state.json"

    if state_path.is_file():
        pstate = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        h0 = spec.hypotheses[0]
        pstate = {
            "campaign_id": spec.campaign_id,
            "active_hypothesis_id": h0.hypothesis_id,
            "candidate_systems": list(h0.candidate_systems),
            "temperature_k": float(max(h0.temperatures_k)),
            "temperatures_k": [float(t) for t in h0.temperatures_k],
            "md_duration_ps": float(h0.md_duration_ps),
            "dt_fs": float(h0.dt_fs),
            "n_seeds": int(h0.n_seeds),
            "revision_count": 0,
            "history": [],
        }

    exp_act = verdict.get("experiment_action") or {}
    action_type = str(exp_act.get("action_type", ""))
    verdict_key = f"{vpath.name}:{verdict.get('metrics_sha256', '')}:{action_type}"
    if any(h.get("verdict_key") == verdict_key for h in pstate.get("history", [])):
        return {"ok": True, "already_applied": True, "protocol_state_path": str(state_path), "protocol_state": pstate}
    before = {
        "temperature_k": pstate["temperature_k"],
        "md_duration_ps": pstate["md_duration_ps"],
        "dt_fs": pstate["dt_fs"],
        "n_seeds": pstate["n_seeds"],
    }

    if action_type == "EXTEND_MD_HORIZON":
        mult = float(exp_act.get("md_duration_multiplier", 1.875))
        pstate["md_duration_ps"] = round(float(pstate["md_duration_ps"]) * mult, 2)
    elif action_type == "REDUCE_TIMESTEP":
        mult = float(exp_act.get("dt_multiplier", 0.5))
        pstate["dt_fs"] = round(max(0.1, float(pstate["dt_fs"]) * mult), 4)
    elif action_type == "LOWER_TEMPERATURE_OR_REVISE_HYPOTHESIS":
        delta = float(exp_act.get("temperature_delta_k", -150.0))
        new_t = round(max(float(min_temp_k), float(pstate["temperature_k"]) + delta), 1)
        pstate["temperature_k"] = new_t
        prev_temps = pstate.get("temperatures_k") or [before["temperature_k"]]
        pstate["temperatures_k"] = [
            round(max(float(min_temp_k), min(float(t), new_t)), 1) for t in prev_temps
        ]
    elif action_type == "RAISE_MELT_TEMPERATURE":
        delta = float(exp_act.get("temperature_delta_k", 400.0))
        mult = float(exp_act.get("md_duration_multiplier", 1.5))
        new_t = round(min(4500.0, float(pstate["temperature_k"]) + abs(delta)), 1)
        pstate["temperature_k"] = new_t
        pstate["temperatures_k"] = [new_t]
        pstate["md_duration_ps"] = round(float(pstate["md_duration_ps"]) * mult, 2)
    elif action_type == "INCREASE_ENSEMBLE_SEEDS":
        pstate["n_seeds"] = max(int(pstate["n_seeds"]), int(exp_act.get("min_seeds", 5)))
    elif action_type == "REVISE_HYPOTHESIS_NEXT_CANDIDATE":
        if len(spec.hypotheses) > 1:
            ids = [h.hypothesis_id for h in spec.hypotheses]
            cur_idx = ids.index(pstate["active_hypothesis_id"]) if pstate["active_hypothesis_id"] in ids else 0
            nxt = spec.hypotheses[(cur_idx + 1) % len(spec.hypotheses)]
            pstate["active_hypothesis_id"] = nxt.hypothesis_id
            pstate["candidate_systems"] = list(nxt.candidate_systems)
            pstate["temperature_k"] = float(max(nxt.temperatures_k))
            pstate["temperatures_k"] = [float(t) for t in nxt.temperatures_k]
            pstate["md_duration_ps"] = float(nxt.md_duration_ps)
            pstate["dt_fs"] = float(nxt.dt_fs)

    pstate["revision_count"] = int(pstate.get("revision_count", 0)) + 1
    pstate["history"].append(
        {
            "applied_at_utc": _utc_now(),
            "verdict_key": verdict_key,
            "action_type": action_type or "NO_OP",
            "reason": str(exp_act.get("reason", verdict.get("summary", ""))),
            "before": before,
            "after": {
                "temperature_k": pstate["temperature_k"],
                "md_duration_ps": pstate["md_duration_ps"],
                "dt_fs": pstate["dt_fs"],
                "n_seeds": pstate["n_seeds"],
            },
        }
    )
    state_path.write_text(json.dumps(pstate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "protocol_state_path": str(state_path), "protocol_state": pstate}


def tool_compare_branches(*, run_dir: Path, round_tag: str = "round_01") -> Dict[str, Any]:
    """Deterministically rank parallel hypothesis branches under `<run_dir>/<round_tag>/branch_*`.

    Evaluates any ungraded branch `metrics.json` automatically via `tool_check_physics`, ranks
    all branches by `(all_passed, gates_passed/total, -sigma_f, -f_rmse, -nve_drift)`, and writes
    `<run_dir>/<round_tag>/branch_tournament.json`.
    """
    run_path = Path(run_dir)
    rdir = run_path / round_tag
    if not rdir.is_dir():
        return {"ok": False, "error": f"Round directory not found: {rdir}"}

    branch_dirs = sorted(p for p in rdir.glob("branch_*") if p.is_dir() and (p / "metrics.json").is_file())
    if not branch_dirs:
        return {"ok": False, "error": f"No branch_*/metrics.json found under {rdir}"}

    entries: List[Dict[str, Any]] = []
    for bdir in branch_dirs:
        mpath = bdir / "metrics.json"
        vpath = bdir / "verdict.json"
        if not vpath.is_file():
            chk = tool_check_physics(run_dir=run_path, metrics_path=mpath, out_verdict_path=vpath)
            if not chk.get("ok"):
                return {"ok": False, "error": f"Branch {bdir.name} check failed: {chk.get('error')}"}
            verdict = chk["verdict"]
        else:
            verdict = json.loads(vpath.read_text(encoding="utf-8"))
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        entries.append(
            {
                "branch": bdir.name,
                "system": metrics.get("system", bdir.name),
                "temperature_k": metrics.get("temperature_k"),
                "dt_fs": metrics.get("dt_fs"),
                "all_passed": bool(verdict.get("all_passed", False)),
                "decision": verdict.get("decision"),
                "gates_passed": int(verdict.get("gates_passed", 0)),
                "gates_total": int(verdict.get("gates_total", 1)),
                "pass_ratio": round(
                    int(verdict.get("gates_passed", 0)) / max(1, int(verdict.get("gates_total", 1))), 4
                ),
                "failed_gates": list(verdict.get("failed_gates", [])),
                "f_rmse_mev_a": float(metrics.get("f_rmse_mev_a", 1e9) or 1e9),
                "sigma_f_md_mev_a": float(metrics.get("sigma_f_md_mev_a", 1e9) or 1e9),
                "nve_drift_ev_per_atom_per_ps": float(metrics.get("nve_drift_ev_per_atom_per_ps", 1e9) or 1e9),
                "metrics_path": str(mpath),
                "verdict_path": str(vpath),
                "verdict": verdict,
            }
        )

    # Tie-break ONLY on metrics present across ALL branches (prevents optional metrics biasing rank!)
    all_have_f = all(e["f_rmse_mev_a"] < 1e8 for e in entries)
    all_have_sig = all(e["sigma_f_md_mev_a"] < 1e8 for e in entries)
    ranked = sorted(
        entries,
        key=lambda e: (
            0 if e["all_passed"] else 1,
            -e["pass_ratio"],
            e["sigma_f_md_mev_a"] if all_have_sig else 0.0,
            e["f_rmse_mev_a"] if all_have_f else 0.0,
            e["nve_drift_ev_per_atom_per_ps"],
        ),
    )
    winner = ranked[0]
    tournament = {
        "round_tag": round_tag,
        "evaluated_at_utc": _utc_now(),
        "branches_count": len(ranked),
        "winner_branch": winner["branch"],
        "winner_decision": winner["decision"],
        "winner_all_passed": winner["all_passed"],
        "winner_verdict_path": winner["verdict_path"],
        "falsified_branches": [e["branch"] for e in ranked if not e["all_passed"]],
        "ranking": [{k: v for k, v in e.items() if k != "verdict"} for e in ranked],
    }
    out_path = rdir / "branch_tournament.json"
    out_path.write_text(json.dumps(tournament, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "tournament_path": str(out_path),
        "tournament": tournament,
        "winner_verdict": winner["verdict"],
    }


def tool_sync_skills(repo_root: Path) -> Dict[str, Any]:
    """Keep flow-local `workflows/swarm_b_*/skills/` byte-identical to canonical `skills/swarm-b-*`."""
    root = Path(repo_root)
    targets = {
        "workflows/swarm_b_science_discovery/skills": [
            "swarm-b-scientific-planning",
            "swarm-b-md-execution",
            "swarm-b-physics-triage",
            "swarm-b-active-calibration",
        ],
        "workflows/swarm_b_potential_calibration/skills": [
            "swarm-b-active-calibration",
            "swarm-b-physics-triage",
        ],
    }
    updated: List[str] = []
    for rel_dir, names in targets.items():
        for name in names:
            src = root / "skills" / name / "SKILL.md"
            dst = root / rel_dir / name / "SKILL.md"
            if not src.is_file():
                continue
            src_bytes = src.read_bytes()
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file() or dst.read_bytes() != src_bytes:
                dst.write_bytes(src_bytes)
                updated.append(str(dst.relative_to(root)).replace("\\", "/"))
    return {"ok": True, "updated_files": updated}


def tool_lint_skills(repo_root: Path) -> Dict[str, Any]:
    """Verify every `sb_*` tool referenced in canonical `skills/swarm-b-*/SKILL.md` exists in `hmz_tools.py`,
    and every flow-local skill copy is byte-identical to its canonical source."""
    import re
    from evomatter.swarm_b.hmz_tools import build_hmz_swarm_b_tools

    root = Path(repo_root)
    tools_by_role = build_hmz_swarm_b_tools()
    known_tools = {t.name for grp in tools_by_role.values() for t in grp}
    errors: List[str] = []
    checked_skills: List[str] = []
    referenced_tools: Dict[str, List[str]] = {}

    for skill_name in sorted(set(ROLE_SKILL_MAP.values())):
        sp = root / "skills" / skill_name / "SKILL.md"
        if not sp.is_file():
            errors.append(f"Missing canonical skill: {sp}")
            continue
        checked_skills.append(skill_name)
        txt = sp.read_text(encoding="utf-8")
        refs = sorted(set(re.findall(r"`(sb_[a-z][a-z0-9_]*)`", txt)))
        referenced_tools[skill_name] = refs
        if known_tools:
            for r in refs:
                if r not in known_tools:
                    errors.append(f"Skill '{skill_name}' references unregistered tool '{r}'")

    # Check flow-local byte parity
    sync_pairs = [
        ("skills/swarm-b-scientific-planning/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-scientific-planning/SKILL.md"),
        ("skills/swarm-b-md-execution/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-md-execution/SKILL.md"),
        ("skills/swarm-b-physics-triage/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-physics-triage/SKILL.md"),
        ("skills/swarm-b-active-calibration/SKILL.md", "workflows/swarm_b_science_discovery/skills/swarm-b-active-calibration/SKILL.md"),
        ("skills/swarm-b-active-calibration/SKILL.md", "workflows/swarm_b_potential_calibration/skills/swarm-b-active-calibration/SKILL.md"),
        ("skills/swarm-b-physics-triage/SKILL.md", "workflows/swarm_b_potential_calibration/skills/swarm-b-physics-triage/SKILL.md"),
    ]
    for srel, drel in sync_pairs:
        sp, dp = root / srel, root / drel
        if not dp.is_file() or sp.read_bytes() != dp.read_bytes():
            errors.append(f"Skill drift: {srel} != {drel}")

    return {
        "ok": len(errors) == 0,
        "checked_skills": checked_skills,
        "known_tools": sorted(known_tools),
        "referenced_tools": referenced_tools,
        "errors": errors,
    }


def tool_sanitize_evidence_payload(obj: Any) -> Any:
    """Recursively strip machine-local paths/hostnames/IPs before saving receipts under `evidence/`."""
    import re

    def _clean_str(s: str) -> str:
        s = re.sub(r"[A-Za-z]:\\Users\\[^\\\"\s]+", "<HOST_HOME>", s)
        s = re.sub(r"/Users/[^/\"\s]+", "<HOST_HOME>", s)
        s = re.sub(r"/home/[^/\"\s]+", "<HOST_HOME>", s)
        s = re.sub(r"/content/evomatter[^\s\"']*", "<REMOTE_CUDA_WORKDIR>", s)
        s = re.sub(r"/root/evomatter[^\s\"']*", "<REMOTE_ASCEND_WORKDIR>", s)
        s = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<REDACTED_IP>", s)
        s = re.sub(r"openlibing-[A-Za-z0-9_-]+", "ascend-910b4-ssh-node", s)
        s = re.sub(r"Warning: Permanently added[^\n]*\n?", "", s)
        return s

    if isinstance(obj, str):
        return _clean_str(obj)
    if isinstance(obj, list):
        return [tool_sanitize_evidence_payload(x) for x in obj]
    if isinstance(obj, dict):
        return {k: tool_sanitize_evidence_payload(v) for k, v in obj.items()}
    return obj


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
