"""EvoKernel-inspired Stage-Aware Value-Driven Memory RL for Cross-Chip & Cold-Start RSI.

Inspired by EvoKernel (value-driven memory RL for cold-start NPU kernel synthesis)
and KDA² (self-evolving kernel wiki that prunes invalid advice and sharpens tags):

  - Separates stage-specific Q-values: `q_draft` (getting a valid/working implementation on a
    data-scarce chip like Ascend 910) vs `q_refine` (pushing latency/throughput once valid).
  - Supports cross-chip & cross-task retrieval via UCB1 + hardware transfer-tier prior
    (`HIGH_MATH_ALGO` transfers cleanly S5000 -> A100 / Ascend 910; `LOW_ISA_SPECIFIC` discounted).
  - Performs continual TD-style value updates after every verified hardware execution AND
    automatically demotes/prunes entries whose repeated application yields negative gain.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

Stage = Literal["draft", "refine"]

TRANSFER_PRIOR: Dict[str, float] = {
    "HIGH_MATH_ALGO": 0.95,
    "HIGH_SYSTEMS": 0.85,
    "MEDIUM_KERNEL": 0.65,
    "LOW_ISA_SPECIFIC": 0.25,
    "NEGATIVE_KILL": -1.0,
}


@dataclass
class MemoryEntry:
    id: str
    title: str
    domain: str
    transfer_tier: str
    bottleneck: str
    principle: str
    mathematical_invariant: str
    observed_gain_s5000: str
    accuracy_contract: str
    adaptation_hints: Dict[str, str] = field(default_factory=dict)
    # EvoKernel stage-aware RL statistics
    q_draft: float = 0.5
    q_refine: float = 0.5
    n_draft: int = 1
    n_refine: int = 1
    successes: int = 1
    failures: int = 0
    pruned: bool = False
    verified_chips: List[str] = field(default_factory=lambda: ["s5000"])
    last_reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvoKernelMemory:
    """Value-driven experience memory with stage-aware UCB retrieval and KDA² wiki self-pruning."""

    def __init__(self, entries: Optional[Sequence[MemoryEntry]] = None, alpha: float = 0.35, ucb_c: float = 0.45) -> None:
        self.entries: Dict[str, MemoryEntry] = {}
        self.alpha = alpha
        self.ucb_c = ucb_c
        self.total_retrievals = 1
        for e in entries or []:
            self.entries[e.id] = e

    @classmethod
    def from_kb_json(cls, kb_path: Path) -> "EvoKernelMemory":
        raw = json.loads(Path(kb_path).read_text(encoding="utf-8"))
        entries: List[MemoryEntry] = []
        for item in raw.get("entries", []):
            tier = item.get("transfer_tier", "MEDIUM_KERNEL")
            prior = TRANSFER_PRIOR.get(tier, 0.5)
            is_kill = tier == "NEGATIVE_KILL"
            q0 = -0.8 if is_kill else max(0.2, min(0.95, prior))
            entries.append(
                MemoryEntry(
                    id=item["id"],
                    title=item["title"],
                    domain=item.get("domain", "general"),
                    transfer_tier=tier,
                    bottleneck=item.get("bottleneck", ""),
                    principle=item.get("principle", ""),
                    mathematical_invariant=item.get("mathematical_invariant", ""),
                    observed_gain_s5000=item.get("observed_gain_s5000", ""),
                    accuracy_contract=item.get("accuracy_contract", ""),
                    adaptation_hints=dict(item.get("adaptation_hints", {})),
                    q_draft=item.get("q_draft", q0),
                    q_refine=item.get("q_refine", q0),
                    n_draft=item.get("n_draft", 1),
                    n_refine=item.get("n_refine", 1),
                    successes=item.get("successes", 0 if is_kill else 1),
                    failures=item.get("failures", 1 if is_kill else 0),
                    pruned=item.get("pruned", False),
                    verified_chips=list(item.get("verified_chips", ["s5000"])),
                    last_reward=float(item.get("last_reward", 0.0)),
                )
            )
        return cls(entries)

    def retrieve(
        self,
        *,
        domain: str,
        stage: Stage,
        target_chip: str,
        top_k: int = 4,
        include_kills: bool = True,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve top-value positive strategies (UCB) + active Kill Ledger warnings."""
        self.total_retrievals += 1
        positives: List[tuple[float, MemoryEntry]] = []
        kills: List[MemoryEntry] = []

        for e in self.entries.values():
            if e.pruned:
                continue
            if domain != "all" and e.domain not in (domain, "l2_strategy", "l3_swarm"):
                continue
            if e.transfer_tier == "NEGATIVE_KILL":
                kills.append(e)
                continue

            q = e.q_draft if stage == "draft" else e.q_refine
            n = max(1, e.n_draft if stage == "draft" else e.n_refine)
            # Cross-chip transfer bonus if already verified on target chip, else transfer-tier prior
            chip_bonus = 0.15 if target_chip in e.verified_chips else 0.0
            prior = TRANSFER_PRIOR.get(e.transfer_tier, 0.5)
            ucb = 0.75 * q + 0.25 * prior + chip_bonus + self.ucb_c * math.sqrt(math.log(self.total_retrievals + 1) / n)
            positives.append((ucb, e))

        positives.sort(key=lambda x: -x[0])
        return {
            "recommended": [
                {
                    "id": e.id,
                    "title": e.title,
                    "ucb_score": round(score, 4),
                    "q_stage": round(e.q_draft if stage == "draft" else e.q_refine, 4),
                    "transfer_tier": e.transfer_tier,
                    "principle": e.principle,
                    "chip_hint": e.adaptation_hints.get(target_chip, ""),
                    "accuracy_contract": e.accuracy_contract,
                }
                for score, e in positives[:top_k]
            ],
            "kill_warnings": [
                {"id": k.id, "title": k.title, "principle": k.principle, "observed_s5000": k.observed_gain_s5000}
                for k in kills
            ]
            if include_kills
            else [],
        }

    def update_from_outcome(
        self,
        entry_id: str,
        *,
        stage: Stage,
        target_chip: str,
        passed_verifier: bool,
        speedup: float,
        new_note: Optional[str] = None,
    ) -> Optional[MemoryEntry]:
        """TD Q-value update + KDA² self-pruning of persistently harmful advice."""
        e = self.entries.get(entry_id)
        if e is None:
            return None

        if not passed_verifier:
            reward = -0.6
            e.failures += 1
        else:
            # Smooth saturating reward in [0, 1] for speedup > 1.0x
            gain = max(0.0, speedup - 1.0)
            reward = min(1.0, math.log1p(gain) / math.log(4.0)) if gain > 0 else -0.15
            if speedup >= 1.015:
                e.successes += 1
                if target_chip not in e.verified_chips:
                    e.verified_chips.append(target_chip)
            else:
                e.failures += 1

        if stage == "draft":
            e.n_draft += 1
            e.q_draft = (1.0 - self.alpha) * e.q_draft + self.alpha * reward
        else:
            e.n_refine += 1
            e.q_refine = (1.0 - self.alpha) * e.q_refine + self.alpha * reward
        e.last_reward = round(reward, 4)

        if new_note:
            prev = e.adaptation_hints.get(target_chip, "")
            e.adaptation_hints[target_chip] = (prev + " | " + new_note).strip(" | ")

        # Self-evolving wiki pruning: demote non-kill entries that repeatedly regress
        if e.transfer_tier != "NEGATIVE_KILL" and e.failures >= 3 and e.q_refine < 0.0 and e.q_draft < 0.0:
            e.pruned = True
        return e

    def add_experience(self, entry: MemoryEntry) -> None:
        self.entries[entry.id] = entry

    def save(self, out_path: Path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "evomatter.evokernel_memory.v1",
            "total_retrievals": self.total_retrievals,
            "active_entries": sum(1 for e in self.entries.values() if not e.pruned),
            "pruned_entries": sum(1 for e in self.entries.values() if e.pruned),
            "entries": [e.to_dict() for e in self.entries.values()],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
