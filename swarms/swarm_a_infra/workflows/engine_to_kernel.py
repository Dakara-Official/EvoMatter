"""EDA Stage-Gated `engine_to_kernel` Workflow (NVlabs/kda `engine_to_kernel` x RSIBench SOL).

Executes the 3-stage bottleneck discovery & task-contract packaging pipeline:
  1. `pilot`: trace real end-to-end training/MD deployment on target chip, verify timing denominators.
  2. `scan` : inventory all kernels/ops (e.g. CANN profiler 913 ACLNN ops), classify bottlenecks
              across EvoMatter's 5 AI4S optimization dimensions (D1..D5), and rank by SOL headroom.
  3. `batch`: freeze self-contained `kernel-task-contract` packages (TASK.md, baseline, stress probes,
              hidden holdout, SOL reference) and verify baseline passes the 5-Stage Judge.

Hard Governance Rules (ported verbatim from NVlabs/kda):
  - `engineer_model != reviewer_model` (strict independent cross-model read-only review).
  - Every stage note (`PILOT.md`, `SCAN.md`, `BATCH.md`) is SHA-256 hashed into `review/{phase}-{n}.json`.
  - A failed or missing review blocks advancement to the next stage; resumable via `after_review`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from orchestrator.core.event_bus import EventBus
from orchestrator.verifier.sol_scorer import rank_bottlenecks_by_sol_headroom

PhaseName = Literal["pilot", "scan", "batch"]
PHASES: tuple[PhaseName, ...] = ("pilot", "scan", "batch")

FIVE_AI4S_DIMENSIONS: Dict[str, str] = {
    "D1_MATH_ALGO_SYMMETRY": "Static training graph precompute, analytic double-backward, half-edge Newton 3rd law, eflag=0/1, Ozaki fp16x6",
    "D2_GRAPH_RUNTIME_SCHEDULING": "Static graph capture (NPUGraph/CUDAGraph/MUSAGraph), K-step unroll, zero-recapture E_cap buffer, C11 direct launch",
    "D3_MD_PIPELINE_AND_IO": "Tight-skin Verlet, exact minimum-image fast path, bit-packed CSR rev_edge, compliant async MD I/O preserving os.fsync()",
    "D4_KERNEL_SRAM_ISA": "On-chip UB/LDS/register mega-fusion (913->2 ops), TILE=96 zero-recompute, L2 W^T Axpy, priv=0B zero-spill, BST4/SFU tuning",
    "D5_PRECISION_CONSERVATION_TRAIN": "FP64/Kahan global accumulators, dw_e0e1==0.0, BF16/TF32 backmix with FP32 master weights, fused All-17 Adam",
}


@dataclass
class ReviewVerdict:
    decision: Literal["pass", "fix", "blocked"]
    evidence: str
    action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


EngineerFn = Callable[[PhaseName, str, Path], str]
ReviewerFn = Callable[[PhaseName, str, Path], ReviewVerdict]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def run_engine_to_kernel_workflow(
    *,
    campaign_dir: Path,
    assignment: str,
    target_chip: str,
    engineer_model: str,
    reviewer_model: str,
    engineer_fn: EngineerFn,
    reviewer_fn: ReviewerFn,
    sol_scored_tasks: Optional[List[Dict[str, Any]]] = None,
    through: PhaseName = "batch",
    repairs: int = 1,
    event_bus: Optional[EventBus] = None,
) -> Dict[str, Any]:
    """Run Pilot -> Scan -> Batch with independent cross-model SHA-256 signed reviews."""
    if engineer_model.strip() == reviewer_model.strip():
        raise ValueError(
            f"NVlabs/kda rule violation: engineer_model ({engineer_model!r}) must differ from reviewer_model ({reviewer_model!r})"
        )

    campaign_dir = Path(campaign_dir).resolve()
    review_dir = campaign_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    ranked_sol = rank_bottlenecks_by_sol_headroom(sol_scored_tasks or [])
    if ranked_sol:
        (campaign_dir / "sol_priority_queue.json").write_text(
            json.dumps({"target_chip": target_chip, "ranked_by_sol_headroom": ranked_sol}, indent=2),
            encoding="utf-8",
        )

    approvals: Dict[str, Dict[str, Any]] = {}
    for phase in PHASES:
        note_path = campaign_dir / f"{phase.upper()}.md"
        fix_feedback = ""
        passed = False

        for attempt in range(repairs + 1):
            review_file = review_dir / f"{phase}-{attempt}.json"
            review_file.write_text('{"decision": "pending"}', encoding="utf-8")

            prompt = (
                f"Assignment: {assignment}\n"
                f"Target Chip: {target_chip} | Phase: {phase} (through={through})\n"
                f"5 AI4S Optimization Dimensions: {json.dumps(FIVE_AI4S_DIMENSIONS)}\n"
                + (f"Top SOL-Headroom Priorities: {json.dumps(ranked_sol[:3])}\n" if ranked_sol else "")
                + (f"Repair Finding: {fix_feedback}\n" if fix_feedback else "")
            )
            note_body = engineer_fn(phase, prompt, campaign_dir).strip()
            if not note_body:
                raise ValueError(f"Engineer produced empty note for {note_path.name}")
            note_path.write_text(note_body + "\n", encoding="utf-8")
            note_sha = _sha256_text(note_body)

            verdict = reviewer_fn(phase, note_body, campaign_dir)
            # Re-verify note was not mutated during read-only review
            if _sha256_text(note_path.read_text(encoding="utf-8")) != note_sha:
                raise ValueError(f"Evidence {note_path.name} mutated during read-only review")

            rec = {
                "phase": phase,
                "attempt": attempt,
                "through": through,
                "note_file": note_path.name,
                "note_sha256": note_sha,
                "engineer": engineer_model,
                "reviewer": reviewer_model,
                **verdict.to_dict(),
            }
            review_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

            if event_bus is not None:
                event_bus.emit(
                    swarm="swarm_a_infra",
                    rsi_level="L2_STRATEGY",
                    agent_id=f"eda-{phase}-reviewer",
                    event_type=f"eda_e2k_{phase}_{verdict.decision}",
                    summary=f"engine_to_kernel [{phase}] {verdict.decision.upper()} by {reviewer_model} (sha={note_sha[:10]}): {verdict.evidence[:120]}",
                    payload=rec,
                )

            if verdict.decision == "pass" and verdict.evidence.strip():
                approvals[phase] = rec
                passed = True
                break
            fix_feedback = f"{verdict.decision}: {verdict.evidence} | Action: {verdict.action}"
            if verdict.decision == "blocked" or attempt == repairs:
                raise RuntimeError(f"engine_to_kernel halted at phase={phase}: {fix_feedback}")

        if passed and phase == through:
            break

    return {
        "workflow": "engine_to_kernel",
        "target_chip": target_chip,
        "through": through,
        "engineer_model": engineer_model,
        "reviewer_model": reviewer_model,
        "approvals": approvals,
        "top_sol_priority": ranked_sol[0] if ranked_sol else None,
    }
