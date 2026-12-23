"""KDA Isolated Cell Sprint Runner (`flame_chase_offline` & `ralph_loop_offline`).

Fuses:
  - NVlabs/kda (`launcher/stage_cells.py` + `workflows/flame_chase_offline` + `ralph_loop_offline`):
      * Stages an isolated Cell directory (`<run>/<task>/<flow>/<seed>/`) with `TASK.md`,
        read-only `skills/` snapshot, `.runs/` logs, and `submission/` whitebox layer output.
      * `ralph_loop`: fresh agent session every round (zero context rot; files carry state).
      * `flame_chase`: two heterogeneous models (`first_chaser`, `second_chaser`) alternate
        fresh sessions on the same workspace to break single-model local optima.
  - RSIBench-Infra (`Deliver-Before-Optimize` + `SOL` + `GRM` + `fail_blame`):
      * Phase 0 packs and validates the baseline layer before round 1.
      * Only submissions passing ALL 5 Judge stages + KDA^2 6-Gate + GRM `succ_quality`
        atomically replace `submission/submit_layer.tar.gz`.
      * Failed rounds run `fail_blame` so infra outages never corrupt agent hit-rate metrics.
  - EvoKernel Q-RL & Kernaut QD Archive:
      * Every round injects stage-aware UCB strategies + Kill Ledger warnings + chip `SKILL.md`
        and updates EvoKernel Q-values & QD elites from verified `sol_score`.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from orchestrator.archive.qd_archive import QDEntry, QualityDiversityArchive
from orchestrator.compute.gpu_broker import AcceleratorBroker
from orchestrator.core.event_bus import EventBus
from orchestrator.memory.evokernel_memory import EvoKernelMemory, Stage
from orchestrator.verifier.five_stage_judge import FiveStageJudge, FiveStageJudgeReport, WorkloadRunnerOutput
from orchestrator.verifier.grm_compliance import evaluate_fail_blame
from orchestrator.verifier.sol_scorer import SOLReference
from swarms.swarm_a_infra.delivery.layer_packager import LayerReceipt, build_and_commit_layer

FlowKind = Literal["ralph_loop", "flame_chase"]


@dataclass
class CellConfig:
    run_root: Path
    task_id: str
    chip: str
    device_id: str
    domain: str  # "infer" | "train"
    flow: FlowKind
    seed: str
    chasers: Tuple[str, ...]  # 1 model for ralph_loop, 2 heterogeneous models for flame_chase
    max_rounds: int = 4
    skills_paths: Tuple[Path, ...] = ()
    baseline_deliver_files: Tuple[str, ...] = ()
    required_entrypoint: str = ""


@dataclass
class RoundProposal:
    """Output of one fresh-session chaser turn inside a Cell."""

    chaser_model: str
    stage: Stage
    kb_ids_used: List[str]
    deliver_relpaths: List[str]
    precision_class: str
    summary: str
    infra_error_stderr: Optional[str] = None  # Non-None simulates/reports a crash before Judge


ChaserTurnFn = Callable[[int, str, str, Path, Dict[str, Any]], RoundProposal]


@dataclass
class CellSprintSummary:
    cell_id: str
    task_id: str
    chip: str
    flow: FlowKind
    rounds_executed: int
    valid_agent_rounds: int
    infra_outage_rounds: int
    accepted_submissions: int
    best_submission_id: Optional[str]
    best_speedup: float
    best_sol_score: float
    final_layer_receipt: Optional[Dict[str, Any]]
    round_records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def clean_agent_hit_rate(self) -> float:
        denom = max(1, self.rounds_executed - self.infra_outage_rounds)
        return round(self.accepted_submissions / denom, 4)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["clean_agent_hit_rate"] = self.clean_agent_hit_rate
        return d


def stage_cell_workspace(
    cfg: CellConfig,
    *,
    task_md_text: str,
    seed_files: Dict[str, Path],
) -> Path:
    """Create an isolated KDA Cell directory with baseline repo files & read-only skills snapshot."""
    cell_dir = (cfg.run_root / cfg.task_id / cfg.flow / cfg.seed).resolve()
    repo_dir = cell_dir / "repo"
    runs_dir = cell_dir / ".runs"
    sub_dir = cell_dir / "submission"
    skills_dir = cell_dir / ".skills"

    for d in (repo_dir, runs_dir, sub_dir, skills_dir):
        d.mkdir(parents=True, exist_ok=True)

    (cell_dir / "TASK.md").write_text(task_md_text, encoding="utf-8")
    for rel, src in seed_files.items():
        dst = repo_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for sk in cfg.skills_paths:
        sk_p = Path(sk)
        if sk_p.is_dir():
            dst_sk = skills_dir / sk_p.name
            if dst_sk.exists():
                shutil.rmtree(dst_sk)
            shutil.copytree(sk_p, dst_sk)

    meta = {
        "task_id": cfg.task_id,
        "chip": cfg.chip,
        "device_id": cfg.device_id,
        "domain": cfg.domain,
        "flow": cfg.flow,
        "seed": cfg.seed,
        "chasers": list(cfg.chasers),
        "staged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (cell_dir / "cell.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cell_dir


def run_cell_sprint(
    *,
    cfg: CellConfig,
    cell_dir: Path,
    sol_ref: SOLReference,
    chaser_fn: ChaserTurnFn,
    hardware_runner_factory: Callable[[int, RoundProposal], Callable[[Path, Sequence[str]], WorkloadRunnerOutput]],
    judge: FiveStageJudge,
    broker: AcceleratorBroker,
    memory: EvoKernelMemory,
    qd_archive: QualityDiversityArchive,
    kb_save_path: Path,
    event_bus: Optional[EventBus] = None,
) -> CellSprintSummary:
    """Execute Deliver-Before-Optimize + Ralph-Loop / Flame-Chase rounds inside a staged Cell."""
    if cfg.flow == "flame_chase" and len(set(cfg.chasers)) < 2:
        raise ValueError("flame_chase requires at least 2 distinct models in cfg.chasers")

    repo_dir = cell_dir / "repo"
    sub_dir = cell_dir / "submission"
    final_layer_path = sub_dir / "submit_layer.tar.gz"
    cell_id = f"{cfg.task_id}/{cfg.flow}/{cfg.seed}"

    # Phase 0: Deliver-Before-Optimize (RSIBench-Infra rule!)
    best_receipt: Optional[LayerReceipt] = None
    if cfg.baseline_deliver_files:
        best_receipt = build_and_commit_layer(
            repo_root=repo_dir,
            deliver_relpaths=cfg.baseline_deliver_files,
            out_layer_path=final_layer_path,
            required_entrypoint=cfg.required_entrypoint,
            label="baseline_phase0",
        )
        if event_bus is not None:
            event_bus.emit(
                swarm="swarm_a_infra",
                rsi_level="L1_ARTIFACT",
                agent_id=cell_id,
                event_type="deliver_before_optimize_baseline",
                summary=f"[{cell_id}] Phase-0 baseline whitebox layer verified ({best_receipt.compressed_bytes} B, sha={best_receipt.sha256[:12]})",
                payload=best_receipt.to_dict(),
            )

    best_speedup = 1.0
    best_sol = 0.5
    best_sub_id: Optional[str] = None
    accepted = 0
    infra_outages = 0
    round_records: List[Dict[str, Any]] = []
    last_feedback = "Baseline Phase-0 layer validated (speedup=1.00x, sol_score=0.500). Diagnose bottleneck and beat baseline."

    for r_idx in range(cfg.max_rounds):
        chaser = cfg.chasers[r_idx % len(cfg.chasers)]
        stage: Stage = "draft" if r_idx == 0 else "refine"
        kb_ctx = memory.retrieve(domain=cfg.domain, stage=stage, target_chip=cfg.chip, top_k=4, include_kills=True)

        turn_prompt = (
            f"# Fresh Cell Turn {r_idx + 1}/{cfg.max_rounds} ({cfg.flow} | chaser={chaser})\n"
            f"Task: {cfg.task_id} on {cfg.chip} ({cfg.device_id})\n"
            f"Best so far: speedup={best_speedup:.3f}x, sol_score={best_sol:.4f}\n"
            f"Last Judge Feedback: {last_feedback}\n"
            f"EvoKernel Top KB: {[k['id'] for k in kb_ctx['recommended']]}\n"
            f"Kill Ledger Bans: {[k['id'] for k in kb_ctx['kill_warnings']]}\n"
        )

        proposal = chaser_fn(r_idx, chaser, turn_prompt, repo_dir, kb_ctx)

        # If chaser hit a crash/network error before submission, classify via RSIBench fail_blame!
        if proposal.infra_error_stderr:
            blame = evaluate_fail_blame(stderr_text=proposal.infra_error_stderr, exit_code=1)
            if not blame.agent_at_fault:
                infra_outages += 1
            rec = {
                "round": r_idx + 1,
                "chaser": chaser,
                "status": "crash",
                "fail_blame": blame.to_dict(),
            }
            round_records.append(rec)
            last_feedback = f"Turn crashed ({blame.category}): {blame.explanation}"
            if event_bus is not None:
                event_bus.emit(
                    swarm="swarm_a_infra",
                    rsi_level="L2_STRATEGY",
                    agent_id=chaser,
                    event_type="grm_fail_blame",
                    summary=f"[{cell_id} R{r_idx + 1}] {blame.category} (agent_at_fault={blame.agent_at_fault})",
                    payload=rec,
                )
            continue

        # Package candidate snapshot to staging layer (do NOT overwrite final_layer yet!)
        sub_id = f"{cfg.task_id}-{cfg.seed}-r{r_idx + 1}"
        cand_layer = sub_dir / f".staging_{sub_id}.tar.gz"
        cand_receipt = build_and_commit_layer(
            repo_root=repo_dir,
            deliver_relpaths=proposal.deliver_relpaths,
            out_layer_path=cand_layer,
            required_entrypoint=cfg.required_entrypoint,
            label=sub_id,
        )

        # Run 5-Stage Isolated Judge under Exclusive GPU Broker Lease
        hw_runner = hardware_runner_factory(r_idx, proposal)
        with broker.acquire(cfg.device_id, cell_id=cell_id, purpose=f"judge:{sub_id}", collect_telemetry=False):
            jrep: FiveStageJudgeReport = judge.evaluate_submission(
                submission_id=sub_id,
                task_id=cfg.task_id,
                chip=cfg.chip,
                domain=cfg.domain,
                sol_ref=sol_ref,
                submission_dir=repo_dir,
                relpaths=proposal.deliver_relpaths,
                hardware_runner=hw_runner,
                archive_path=cand_layer,
            )

        # Update EvoKernel Memory Q-values from verified Judge outcome
        for kb_id in proposal.kb_ids_used:
            memory.update_from_outcome(
                kb_id,
                stage=proposal.stage,
                target_chip=cfg.chip,
                passed_verifier=jrep.passed,
                speedup=jrep.hidden_score_speedup,
                new_note=f"{sub_id} ({chaser}): {jrep.hidden_score_speedup:.2f}x, sol={jrep.sol_report.get('sol_score')}",
            )
        memory.save(kb_save_path)

        sol_val = float(jrep.sol_report.get("sol_score") or 0.0)
        promoted_layer = False
        if jrep.passed:
            accepted += 1
            # Submit to Kernaut QD Archive
            niche = f"{cfg.chip}:{cfg.task_id}:{proposal.precision_class}"
            spec = {"task_id": cfg.task_id, "sub_id": sub_id, "precision": proposal.precision_class, "sha": cand_receipt.sha256[:12]}
            qd_archive.submit(
                QDEntry(
                    entry_id=sub_id,
                    niche_key=niche,
                    swarm="swarm_a_infra",
                    hardware=cfg.chip,
                    workload=cfg.task_id,
                    precision_class=proposal.precision_class,
                    primary_score=jrep.hidden_score_speedup,
                    secondary_metrics={"sol_score": sol_val, "chaser": chaser, "dimensions": jrep.grm_verdict["optimization_dimensions_detected"]},
                    fingerprint=qd_archive.compute_fingerprint(spec),
                    kb_ids_used=proposal.kb_ids_used,
                    artifact_ref=str(final_layer_path),
                    verified=True,
                    notes=proposal.summary,
                )
            )
            # Atomic commit of best layer only on improvement!
            if sol_val > best_sol or (sol_val == best_sol and jrep.hidden_score_speedup > best_speedup):
                best_sol = sol_val
                best_speedup = jrep.hidden_score_speedup
                best_sub_id = sub_id
                best_receipt = build_and_commit_layer(
                    repo_root=repo_dir,
                    deliver_relpaths=proposal.deliver_relpaths,
                    out_layer_path=final_layer_path,
                    required_entrypoint=cfg.required_entrypoint,
                    label=f"best_{sub_id}",
                )
                promoted_layer = True
            last_feedback = (
                f"ACCEPTED {sub_id}: hidden_speedup={jrep.hidden_score_speedup:.3f}x, "
                f"sol_score={sol_val:.4f}, public={jrep.public_speedups}"
            )
        else:
            fail_detail = next((s.detail for s in jrep.stages if not s.passed), "failed")
            last_feedback = f"REJECTED {sub_id} at {jrep.failed_stage}: {fail_detail}"

        # Clean up staging archive
        cand_layer.unlink(missing_ok=True)
        cand_layer.with_suffix(".receipt.json").unlink(missing_ok=True)

        rec = {
            "round": r_idx + 1,
            "submission_id": sub_id,
            "chaser": chaser,
            "passed": jrep.passed,
            "failed_stage": jrep.failed_stage,
            "hidden_speedup": jrep.hidden_score_speedup,
            "sol_score": sol_val,
            "grm_compliant": jrep.grm_verdict["compliant"],
            "dimensions": jrep.grm_verdict["optimization_dimensions_detected"],
            "promoted_layer": promoted_layer,
        }
        round_records.append(rec)
        if event_bus is not None:
            event_bus.emit(
                swarm="swarm_a_infra",
                rsi_level="L1_ARTIFACT",
                agent_id=chaser,
                event_type="cell_submission_accepted" if jrep.passed else "cell_submission_rejected",
                summary=f"[{cell_id} R{r_idx + 1} {chaser}] {'PASS' if jrep.passed else 'REJECT'} {jrep.hidden_score_speedup:.2f}x (SOL={sol_val:.3f}, dims={rec['dimensions']})",
                payload=rec,
            )

    summary = CellSprintSummary(
        cell_id=cell_id,
        task_id=cfg.task_id,
        chip=cfg.chip,
        flow=cfg.flow,
        rounds_executed=cfg.max_rounds,
        valid_agent_rounds=cfg.max_rounds - infra_outages,
        infra_outage_rounds=infra_outages,
        accepted_submissions=accepted,
        best_submission_id=best_sub_id,
        best_speedup=round(best_speedup, 4),
        best_sol_score=round(best_sol, 4),
        final_layer_receipt=best_receipt.to_dict() if best_receipt else None,
        round_records=round_records,
    )
    (cell_dir / ".runs" / "sprint_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
