"""Cross-Model Brainstorm & Daily Swarm Meeting Orchestrator (NVlabs/kda `daily_meeting`).

Implements the daily multi-agent planning loop:
  1. Two independent model families (`ideator_a`, `ideator_b`) propose orthogonal optimization
     hypotheses spanning all 5 AI4S dimensions (D1..D5), conditioned on current SOL headroom
     and EvoKernel KB + Kill Ledger.
  2. A `synth` stage filters any idea colliding with active Kill Ledger entries, deduplicates
     overlapping hypotheses, and ranks proposals by `(expected_sol_gain * confidence / risk)`
     into concrete isolated Cell worker briefs (`BRIEF.md`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from orchestrator.core.event_bus import EventBus
from orchestrator.memory.evokernel_memory import EvoKernelMemory


@dataclass
class OptimizationIdea:
    idea_id: str
    title: str
    dimension: str  # D1..D5
    target_task: str
    target_chip: str
    proposer_model: str
    expected_sol_gain: float
    confidence: float  # 0..1
    risk: float  # 0.1..1.0
    referenced_kb_ids: List[str] = field(default_factory=list)
    first_verification_check: str = ""
    mechanism: str = ""

    @property
    def priority_score(self) -> float:
        return round((self.expected_sol_gain * max(0.05, self.confidence)) / max(0.1, self.risk), 4)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["priority_score"] = self.priority_score
        return d


IdeatorFn = Callable[[str, Dict[str, Any]], List[OptimizationIdea]]


def run_cross_model_brainstorm(
    *,
    meeting_dir: Path,
    target_chip: str,
    sol_priorities: Sequence[Dict[str, Any]],
    memory: EvoKernelMemory,
    ideator_a_model: str,
    ideator_b_model: str,
    ideator_a_fn: IdeatorFn,
    ideator_b_fn: IdeatorFn,
    max_cells: int = 4,
    event_bus: Optional[EventBus] = None,
) -> Dict[str, Any]:
    """Run dual-model brainstorm -> Kill-Ledger filter -> ranked Cell worker briefs."""
    if ideator_a_model.strip() == ideator_b_model.strip():
        raise ValueError("Cross-model brainstorm requires two distinct ideator models")

    meeting_dir = Path(meeting_dir).resolve()
    meeting_dir.mkdir(parents=True, exist_ok=True)

    kills = {
        k_id: entry
        for k_id, entry in memory.entries.items()
        if entry.transfer_tier == "NEGATIVE_KILL" or entry.pruned
    }
    ctx = {
        "target_chip": target_chip,
        "sol_priorities": list(sol_priorities),
        "active_kills": list(kills.keys()),
    }

    ideas_a = ideator_a_fn(ideator_a_model, ctx)
    ideas_b = ideator_b_fn(ideator_b_model, ctx)
    all_ideas = list(ideas_a) + list(ideas_b)

    vetoed: List[Dict[str, Any]] = []
    accepted: List[OptimizationIdea] = []
    seen_keys: set[tuple[str, str]] = set()

    for idea in sorted(all_ideas, key=lambda x: x.priority_score, reverse=True):
        # Kill-Ledger collision guard
        bad_refs = [kid for kid in idea.referenced_kb_ids if kid in kills]
        if bad_refs:
            vetoed.append({"idea_id": idea.idea_id, "title": idea.title, "reason": f"Collides with Kill Ledger: {bad_refs}"})
            continue
        # Enforce orthogonal worker allocation (1 cell per (target_task, dimension))
        key = (idea.target_task, idea.dimension)
        if key in seen_keys:
            vetoed.append({"idea_id": idea.idea_id, "title": idea.title, "reason": f"Duplicate (task, dimension)={key}"})
            continue
        seen_keys.add(key)
        accepted.append(idea)

    selected = accepted[:max_cells]
    brief_paths: List[str] = []
    for idx, idea in enumerate(selected, start=1):
        w_dir = meeting_dir / "workers" / f"cell_{idx}_{idea.target_task}"
        w_dir.mkdir(parents=True, exist_ok=True)
        bp = w_dir / "BRIEF.md"
        bp.write_text(
            f"# Worker Cell Brief #{idx}: {idea.title}\n\n"
            f"- **Target Task**: `{idea.target_task}` on `{idea.target_chip}`\n"
            f"- **Optimization Dimension**: `{idea.dimension}`\n"
            f"- **Proposed By**: `{idea.proposer_model}` (priority=`{idea.priority_score}`)\n"
            f"- **Mechanism**: {idea.mechanism}\n"
            f"- **First Check**: {idea.first_verification_check}\n"
            f"- **Active Kill Guards**: `{', '.join(sorted(kills.keys()))}`\n",
            encoding="utf-8",
        )
        brief_paths.append(str(bp))

    summary = {
        "target_chip": target_chip,
        "ideator_a": ideator_a_model,
        "ideator_b": ideator_b_model,
        "total_proposed": len(all_ideas),
        "vetoed_count": len(vetoed),
        "vetoed": vetoed,
        "selected_cells": [i.to_dict() for i in selected],
        "brief_paths": brief_paths,
    }
    (meeting_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if event_bus is not None:
        event_bus.emit(
            swarm="swarm_a_infra",
            rsi_level="L3_SWARM_ARCH",
            agent_id="daily-meeting-synth",
            event_type="cross_model_brainstorm_synthesized",
            summary=f"Brainstorm ({ideator_a_model} + {ideator_b_model}): {len(all_ideas)} proposed -> {len(vetoed)} Kill/dup filtered -> {len(selected)} orthogonal Cells dispatched",
            payload=summary,
        )
    return summary
