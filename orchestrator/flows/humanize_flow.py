"""Humanize2-inspired Progressive Flame-Chase & Dual-Swarm Coordinator Flow.

Synthesizes:
  - Humanize2: Progressive synthesis (focus single representative shape/workload first to halve
    feedback latency, then generalize across chemistries/sizes), flame-chase bottleneck routing,
    and native harness delegation (Codex CLI / Claude Code / Antigravity).
  - EvoKernel: Value-driven memory retrieval (stage-aware draft vs refine Q-values) + continual updates.
  - KDA²: Immutable 6-gate anti-reward-hacking verifier + self-pruning wiki.
  - Kernaut: Construction contracts + Quality-Diversity (QD) archive with novelty screening.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..archive.qd_archive import QDEntry, QualityDiversityArchive
from ..core.event_bus import EventBus
from ..memory.evokernel_memory import EvoKernelMemory, Stage
from ..verifier.anti_hack_gates import SixGateReport, run_six_gate_audit


@dataclass
class SynthesisStepResult:
    step_id: str
    stage: Stage
    kb_ids_consulted: List[str]
    verdict: SixGateReport
    promoted_to_qd: bool
    qd_message: str
    speedup: float


class DualSwarmFlowEngine:
    """Unified coordinator running Swarm A (AI Infra) and Swarm B (Material Science) with shared RSI loops."""

    def __init__(
        self,
        *,
        event_bus: EventBus,
        memory: EvoKernelMemory,
        qd_archive: QualityDiversityArchive,
        kb_save_path: Path,
    ) -> None:
        self.bus = event_bus
        self.memory = memory
        self.qd = qd_archive
        self.kb_save_path = Path(kb_save_path)

    def propose_infra_iteration(
        self,
        *,
        agent_id: str,
        target_chip: str,
        domain: str,
        stage: Stage,
        bottleneck_summary: str,
        use_kb_transfer: bool = True,
    ) -> Dict[str, Any]:
        """Humanize2 + EvoKernel retrieval step: diagnose hotspot, pull top UCB memories + kills."""
        retrieved = (
            self.memory.retrieve(domain=domain, stage=stage, target_chip=target_chip, top_k=4, include_kills=True)
            if use_kb_transfer
            else {"recommended": [], "kill_warnings": []}
        )
        self.bus.emit(
            swarm="swarm_a_infra",
            rsi_level="L2_STRATEGY" if use_kb_transfer else "L1_ARTIFACT",
            agent_id=agent_id,
            event_type="flame_chase_proposal",
            summary=f"[{target_chip}/{stage}] {bottleneck_summary} (KB transfer={'ON' if use_kb_transfer else 'OFF'})",
            payload={
                "target_chip": target_chip,
                "domain": domain,
                "stage": stage,
                "recommended_kb": [r["id"] for r in retrieved["recommended"]],
                "kill_warnings": [k["id"] for k in retrieved["kill_warnings"]],
            },
        )
        return retrieved

    def evaluate_and_record_infra(
        self,
        *,
        step_id: str,
        agent_id: str,
        target_chip: str,
        workload: str,
        precision_class: str,
        stage: Stage,
        kb_ids_used: List[str],
        speedup: float,
        six_gate_evidence: Dict[str, Any],
        candidate_spec: Dict[str, Any],
        artifact_ref: str = "",
        notes: str = "",
    ) -> SynthesisStepResult:
        """Run immutable KDA² 6-gate verifier -> update EvoKernel Q-values -> insert into Kernaut QD archive."""
        report = run_six_gate_audit(six_gate_evidence)

        # Continual value-driven memory update (EvoKernel RL)
        for kb_id in kb_ids_used:
            self.memory.update_from_outcome(
                kb_id,
                stage=stage,
                target_chip=target_chip,
                passed_verifier=report.passed,
                speedup=speedup,
                new_note=f"{target_chip}/{workload}: {speedup:.2f}x ({'PASS' if report.passed else 'FAIL'})",
            )
        self.memory.save(self.kb_save_path)

        # Kernaut QD archive insertion
        _, fp = self.qd.is_novel(candidate_spec)
        niche_key = f"{target_chip}:{workload}:{precision_class}"
        qd_entry = QDEntry(
            entry_id=step_id,
            niche_key=niche_key,
            swarm="swarm_a_infra",
            hardware=target_chip,
            workload=workload,
            precision_class=precision_class,
            primary_score=speedup,
            secondary_metrics={
                "six_gates": report.to_dict(),
                "candidate_spec": candidate_spec,
            },
            fingerprint=fp,
            kb_ids_used=kb_ids_used,
            artifact_ref=artifact_ref,
            verified=report.passed,
            notes=notes,
        )
        promoted, qd_msg = self.qd.submit(qd_entry)

        self.bus.emit(
            swarm="swarm_a_infra",
            rsi_level="L1_ARTIFACT",
            agent_id=agent_id,
            event_type="verifier_pass" if report.passed else "verifier_reject",
            summary=f"[{step_id}] {target_chip}/{workload} {speedup:.2f}x -> {report.summary} | QD: {qd_msg}",
            payload={
                "step_id": step_id,
                "speedup": speedup,
                "passed": report.passed,
                "failed_gates": report.failed_gates,
                "promoted_to_qd": promoted,
                "niche_key": niche_key,
                "kb_ids_used": kb_ids_used,
            },
        )
        return SynthesisStepResult(
            step_id=step_id,
            stage=stage,
            kb_ids_consulted=kb_ids_used,
            verdict=report,
            promoted_to_qd=promoted,
            qd_message=qd_msg,
            speedup=speedup,
        )

    def record_science_decision(
        self,
        *,
        step_id: str,
        agent_id: str,
        material: str,
        condition: str,
        decision: Dict[str, Any],
        metrics: Dict[str, Any],
        engine_version: str,
        hardware: str,
    ) -> None:
        """Record Swarm B's autonomous scientific assessment, follow-up decision, and QD evidence."""
        converged = bool(decision.get("converged", False))
        action = str(decision.get("recommended_action", "accept"))
        niche_key = f"{material}:{condition}:{hardware}"
        rel_ci = float(metrics.get("rel_ci_pct", 100.0))
        conf_score = 100.0 / max(1.0, rel_ci)

        qd_entry = QDEntry(
            entry_id=step_id,
            niche_key=niche_key,
            swarm="swarm_b_science",
            hardware=hardware,
            workload=f"{material}_{condition}",
            precision_class=engine_version,
            primary_score=round(conf_score, 4),
            secondary_metrics={"metrics": metrics, "decision": decision},
            fingerprint=self.qd.compute_fingerprint({"step_id": step_id, "material": material, "condition": condition, "metrics": metrics}),
            verified=True,
            notes=f"action={action}, rel_ci={rel_ci:.1f}%",
        )
        self.qd.submit(qd_entry)

        self.bus.emit(
            swarm="swarm_b_science",
            rsi_level="L2_STRATEGY" if not converged else "L1_ARTIFACT",
            agent_id=agent_id,
            event_type="science_converged" if converged else "science_autonomous_followup",
            summary=f"[{material} @ {condition}] action={action} (rel_CI={rel_ci:.1f}%, engine={engine_version})",
            payload={"metrics": metrics, "decision": decision, "hardware": hardware, "engine_version": engine_version},
        )
