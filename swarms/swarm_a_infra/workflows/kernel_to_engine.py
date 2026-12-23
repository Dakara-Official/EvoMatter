"""EDA `kernel_to_engine` Integration & E2E Verification Workflow (NVlabs/kda `kernel_to_engine`).

Bridges a Judge-accepted whitebox submission layer back into the full production MD / Training engine:
  1. `intake`  (100% static/offline): matches `submission_id` & `artifact_sha256` against the
               authoritative Judge `ledger.csv`, inspects dispatch sites, fallback & rollback plans.
  2. `pilot`   (clean-room apply behind default-off flag): applies `submit_layer.tar.gz` to a clean
               directory, verifies dispatch hits, authorized fallbacks, Graph Rebind parity, and state.
  3. `compare` (paired fresh E2E benchmark vs stock): measures real E2E MD/Training speedup,
               Finetuned Speedup Retention R >= 0.85, NVE energy conservation, and SOL delta, then
               emits `REPORT.md` + flow-owned `NEXT_STEPS.md`.

Enforces NVlabs/kda invariants:
  - `engineer_model != reviewer_model`
  - Every phase writes structured JSON (`INTAKE.json`, `PILOT.json`, `COMPARE.json`) verified
    mechanically before independent read-only review; signed chain recorded in `k2e-review/`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from orchestrator.core.event_bus import EventBus
from swarms.swarm_a_infra.delivery.layer_packager import apply_layer_to_clean_root, verify_layer_archive
from swarms.swarm_a_infra.workflows.engine_to_kernel import ReviewVerdict

K2EPhase = Literal["intake", "pilot", "compare"]
K2E_PHASES: tuple[K2EPhase, ...] = ("intake", "pilot", "compare")


def lookup_trusted_ledger_submission(ledger_csv: Path, submission_id: str) -> Dict[str, Any]:
    """Mechanical Stage-1 check: confirm candidate exists in immutable Judge CSV ledger and PASSED."""
    if not ledger_csv.exists():
        raise ValueError(f"Trusted Judge ledger missing: {ledger_csv}")
    with ledger_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("submission_id") == submission_id:
                if row.get("passed") != "1" or row.get("grm_compliant") != "1":
                    raise ValueError(
                        f"Submission {submission_id!r} did not pass Judge+GRM in ledger (passed={row.get('passed')}, grm={row.get('grm_compliant')})"
                    )
                return dict(row)
    raise ValueError(f"Submission {submission_id!r} not found in trusted Judge ledger {ledger_csv}")


def run_kernel_to_engine_workflow(
    *,
    campaign_dir: Path,
    submission_id: str,
    layer_path: Path,
    ledger_csv: Path,
    engineer_model: str,
    reviewer_model: str,
    pilot_check_fn: Callable[[Path], Dict[str, Any]],
    compare_bench_fn: Callable[[Path], Dict[str, Any]],
    reviewer_fn: Callable[[K2EPhase, Dict[str, Any], Path], ReviewVerdict],
    event_bus: Optional[EventBus] = None,
) -> Dict[str, Any]:
    """Execute Intake -> Pilot (clean-room layer apply) -> Compare -> NEXT_STEPS.md."""
    if engineer_model.strip() == reviewer_model.strip():
        raise ValueError("NVlabs/kda rule violation: engineer_model must differ from reviewer_model")

    campaign_dir = Path(campaign_dir).resolve()
    rev_dir = campaign_dir / "k2e-review"
    clean_room = campaign_dir / "clean_patched_engine"
    rev_dir.mkdir(parents=True, exist_ok=True)

    parent_review = ""
    chain: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Phase 1: INTAKE (100% static/offline mechanical ledger + archive check)
    # ------------------------------------------------------------------
    ledger_row = lookup_trusted_ledger_submission(ledger_csv, submission_id)
    members = verify_layer_archive(layer_path)
    layer_sha = hashlib.sha256(layer_path.read_bytes()).hexdigest()
    intake_doc = {
        "phase": "intake",
        "submission_id": submission_id,
        "ledger_verified": True,
        "ledger_hidden_speedup": float(ledger_row["hidden_speedup"]),
        "ledger_sol_score": float(ledger_row["sol_score"]),
        "layer_sha256": layer_sha,
        "delivered_members": members,
        "default_off_flag": f"EVOMATTER_ENABLE_{submission_id.upper().replace('-', '_')}=0",
        "rollback_plan": "Disable feature flag and restore stock routing immediately on any regression.",
    }
    (campaign_dir / "INTAKE.json").write_text(json.dumps(intake_doc, indent=2), encoding="utf-8")
    v_in = reviewer_fn("intake", intake_doc, campaign_dir)
    rec_in = {
        "parent": parent_review,
        "engineer": engineer_model,
        "reviewer": reviewer_model,
        "checked_sha256": hashlib.sha256(json.dumps(intake_doc, sort_keys=True).encode()).hexdigest()[:16],
        **v_in.to_dict(),
    }
    in_path = rev_dir / "intake-0.json"
    in_path.write_text(json.dumps(rec_in, indent=2), encoding="utf-8")
    if v_in.decision != "pass":
        raise RuntimeError(f"kernel_to_engine halted at intake: {v_in.evidence}")
    chain["intake"] = rec_in
    parent_review = "k2e-review/intake-0.json"

    # ------------------------------------------------------------------
    # Phase 2: PILOT (apply whitebox layer to clean room + check dispatch & rebind)
    # ------------------------------------------------------------------
    applied = apply_layer_to_clean_root(layer_path, clean_room)
    pilot_metrics = pilot_check_fn(clean_room)
    pilot_doc = {
        "phase": "pilot",
        "submission_id": submission_id,
        "clean_room_applied": applied,
        "dispatch_hits": pilot_metrics.get("dispatch_hits", 0),
        "authorized_fallbacks": pilot_metrics.get("authorized_fallbacks", {}),
        "graph_rebind_max_err": pilot_metrics.get("graph_rebind_max_err", 0.0),
        "pilot_passed": bool(pilot_metrics.get("passed", False)),
        "context_sha256": layer_sha[:16],
    }
    (campaign_dir / "PILOT.json").write_text(json.dumps(pilot_doc, indent=2), encoding="utf-8")
    v_pi = reviewer_fn("pilot", pilot_doc, campaign_dir)
    rec_pi = {
        "parent": parent_review,
        "engineer": engineer_model,
        "reviewer": reviewer_model,
        "checked_sha256": hashlib.sha256(json.dumps(pilot_doc, sort_keys=True).encode()).hexdigest()[:16],
        **v_pi.to_dict(),
    }
    pi_path = rev_dir / "pilot-0.json"
    pi_path.write_text(json.dumps(rec_pi, indent=2), encoding="utf-8")
    if v_pi.decision != "pass" or not pilot_doc["pilot_passed"]:
        raise RuntimeError(f"kernel_to_engine halted at pilot: {v_pi.evidence}")
    chain["pilot"] = rec_pi
    parent_review = "k2e-review/pilot-0.json"

    # ------------------------------------------------------------------
    # Phase 3: COMPARE (paired fresh E2E MD/Train benchmark + Retention R + NEXT_STEPS.md)
    # ------------------------------------------------------------------
    cmp_metrics = compare_bench_fn(clean_room)
    e2e_ok = (
        bool(cmp_metrics.get("quality_passed", False))
        and float(cmp_metrics.get("e2e_speedup", 0.0)) > 1.0
        and float(cmp_metrics.get("retention_r", 1.0)) >= 0.85
    )
    compare_doc = {
        "phase": "compare",
        "submission_id": submission_id,
        "decision": "accept" if e2e_ok else "reject",
        "e2e_speedup": cmp_metrics.get("e2e_speedup", 1.0),
        "stock_ms_per_step": cmp_metrics.get("stock_ms_per_step"),
        "candidate_ms_per_step": cmp_metrics.get("candidate_ms_per_step"),
        "nve_drift_ev_per_atom_per_ps": cmp_metrics.get("nve_drift_ev_per_atom_per_ps"),
        "retention_r": cmp_metrics.get("retention_r", 1.0),
        "sol_score_before": cmp_metrics.get("sol_score_before", 0.5),
        "sol_score_after": cmp_metrics.get("sol_score_after", 0.5),
        "followups": cmp_metrics.get("followups", []),
    }
    (campaign_dir / "COMPARE.json").write_text(json.dumps(compare_doc, indent=2), encoding="utf-8")
    v_cm = reviewer_fn("compare", compare_doc, campaign_dir)
    rec_cm = {
        "parent": parent_review,
        "engineer": engineer_model,
        "reviewer": reviewer_model,
        "checked_sha256": hashlib.sha256(json.dumps(compare_doc, sort_keys=True).encode()).hexdigest()[:16],
        **v_cm.to_dict(),
    }
    cm_path = rev_dir / "compare-0.json"
    cm_path.write_text(json.dumps(rec_cm, indent=2), encoding="utf-8")
    if v_cm.decision != "pass":
        raise RuntimeError(f"kernel_to_engine halted at compare: {v_cm.evidence}")
    chain["compare"] = rec_cm

    # Flow-owned REPORT.md & NEXT_STEPS.md (NVlabs/kda pattern)
    report_md = (
        f"# Kernel-to-Engine Integration Report ({submission_id})\n\n"
        f"- **Verdict**: `{compare_doc['decision'].upper()}` (reviewed by `{reviewer_model}`)\n"
        f"- **E2E Speedup**: `{compare_doc['e2e_speedup']}x` (`{compare_doc['stock_ms_per_step']} ms -> {compare_doc['candidate_ms_per_step']} ms`)\n"
        f"- **SOL Score Delta**: `{compare_doc['sol_score_before']} -> {compare_doc['sol_score_after']}`\n"
        f"- **NVE Conservation Drift**: `{compare_doc['nve_drift_ev_per_atom_per_ps']}` eV/atom/ps\n"
        f"- **Finetuned Speedup Retention R**: `{compare_doc['retention_r']}`\n"
        f"- **Whitebox Layer SHA-256**: `{layer_sha}`\n"
    )
    (campaign_dir / "REPORT.md").write_text(report_md, encoding="utf-8")

    ns_lines = [
        "# Possible Next Steps",
        "",
        f"Reviewed in `k2e-review/compare-0.json`. Suggestions carry no approval to deploy without a new cycle.",
    ]
    for fu in compare_doc["followups"]:
        ns_lines.extend(
            [
                "",
                f"- **{fu.get('idea', 'Follow-up')}**",
                f"  - Dimension: `{fu.get('dimension', 'D4_KERNEL_SRAM_ISA')}`",
                f"  - Evidence: `{fu.get('evidence', '')}`",
                f"  - First check: {fu.get('check', '')}",
            ]
        )
    (campaign_dir / "NEXT_STEPS.md").write_text("\n".join(ns_lines) + "\n", encoding="utf-8")

    if event_bus is not None:
        event_bus.emit(
            swarm="swarm_a_infra",
            rsi_level="L2_STRATEGY",
            agent_id="eda-k2e-integrator",
            event_type="eda_k2e_compare_accepted" if e2e_ok else "eda_k2e_compare_rejected",
            summary=f"kernel_to_engine [{submission_id}] {compare_doc['decision'].upper()}: E2E {compare_doc['e2e_speedup']}x, SOL {compare_doc['sol_score_before']}->{compare_doc['sol_score_after']}, R={compare_doc['retention_r']}",
            payload=compare_doc,
        )

    return {
        "workflow": "kernel_to_engine",
        "submission_id": submission_id,
        "decision": compare_doc["decision"],
        "compare": compare_doc,
        "review_chain": chain,
    }
