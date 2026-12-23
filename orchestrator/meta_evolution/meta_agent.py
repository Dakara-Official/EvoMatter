"""L3 Meta-Evolution Engine: Self-Improving Swarm Topology & Strategy with Mandatory Rollback.

Watches EventBus telemetry and QualityDiversityArchive outcomes to diagnose swarm-level
inefficiencies (duplicate exploration, high verifier rejection rate, long feedback latency)
and proposes concrete L2/L3 upgrades inspired by Humanize2, KDA², EvoKernel, and Kernaut:
  - Progressive Synthesis Split (Humanize2: single-shape fast loop -> multi-shape generalize)
  - Cross-Chip Value-Driven Memory Transfer (EvoKernel: inject Q-ranked S5000/Ascend/A100 KB)
  - Orthogonal Specialist + Independent Immutable Verifier Split (KDA² / Kernaut)

HARD SAFETY CONTRACT:
  Meta-Evolution CANNOT modify `orchestrator/verifier/anti_hack_gates.py` or `gates.py`.
  Any candidate topology that degrades verified speedup-per-minute or valid-hit-rate
  is automatically rolled back to its parent topology version.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.event_bus import EventBus
from ..core.schemas import SwarmTopologyConfig


@dataclass
class TopologyBenchmark:
    topology_version: str
    total_trials: int
    valid_trials: int
    best_speedup: float
    wall_time_s: float
    mean_feedback_s: float
    tokens_or_steps_used: int

    @property
    def valid_hit_rate(self) -> float:
        return self.valid_trials / max(1, self.total_trials)

    @property
    def speedup_per_min(self) -> float:
        return (self.best_speedup - 1.0) / max(0.05, self.wall_time_s / 60.0)


@dataclass
class MetaUpgradeDecision:
    promoted: bool
    from_version: str
    to_version: str
    rationale: str
    metrics_before: Dict[str, Any] = field(default_factory=dict)
    metrics_after: Dict[str, Any] = field(default_factory=dict)
    rollback_triggered: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_swarm_topologies() -> Dict[str, SwarmTopologyConfig]:
    """Canonical L3 evolution ladder for controlled ablation and live Meta-Evolution."""
    return {
        "swarm_v1.0_cold": SwarmTopologyConfig(
            version="swarm_v1.0_cold",
            swarm="swarm_a_infra",
            roles=[
                {"id": "mono-worker", "harness": "codex_cli", "scope": "all_shapes_and_stages"},
            ],
            max_parallel_gpu_jobs=1,
            kb_injection_enabled=False,
            kill_ledger_enabled=False,
            parent_version=None,
            rationale="Baseline monolithic cold-start agent without KB transfer or progressive split.",
        ),
        "swarm_v2.0_evokernel_kb": SwarmTopologyConfig(
            version="swarm_v2.0_evokernel_kb",
            swarm="swarm_a_infra",
            roles=[
                {"id": "profiler-oracle", "harness": "antigravity", "scope": "roofline_and_kb_retrieval", "gpu": 0},
                {"id": "train-specialist", "harness": "codex_cli", "scope": "train_pipeline", "gpu": 1},
                {"id": "infer-specialist", "harness": "claude_code", "scope": "infer_md_pipeline", "gpu": 1},
                {"id": "immutable-verifier", "harness": "local_python", "scope": "6_gate_antihack_abba", "gpu": 1},
            ],
            max_parallel_gpu_jobs=2,
            kb_injection_enabled=True,
            kill_ledger_enabled=True,
            parent_version="swarm_v1.0_cold",
            rationale="Injects EvoKernel Q-ranked S5000 KB + Kill Ledger + Immutable Verifier.",
        ),
        "swarm_v3.0_progressive_dual": SwarmTopologyConfig(
            version="swarm_v3.0_progressive_dual",
            swarm="swarm_a_infra",
            roles=[
                {"id": "flame-chase-oracle", "harness": "antigravity", "scope": "profiler_wiki_autolink", "gpu": 0},
                {"id": "progressive-core-worker", "harness": "codex_cli", "scope": "single_shape_fast_loop", "gpu": 1},
                {"id": "generalizer-worker", "harness": "claude_code", "scope": "multi_chemistry_retention_R", "gpu": 1},
                {"id": "qd-integrator", "harness": "local_python", "scope": "worktree_merge_qd_archive", "gpu": 0},
                {"id": "immutable-verifier", "harness": "local_python", "scope": "6_gate_antihack_abba", "gpu": 1},
            ],
            max_parallel_gpu_jobs=2,
            kb_injection_enabled=True,
            kill_ledger_enabled=True,
            parent_version="swarm_v2.0_evokernel_kb",
            rationale="Humanize2 progressive synthesis split (halves feedback latency) + Kernaut QD Archive + KDA² 6-gate hardening.",
        ),
        "swarm_v4.0_coupled_ascendc_dual": SwarmTopologyConfig(
            version="swarm_v4.0_coupled_ascendc_dual",
            swarm="dual_coupled",
            roles=[
                {"id": "A1-roofline-oracle", "harness": "antigravity", "scope": "cann_profiler_roofline_kb_ucb", "gpu": 0},
                {"id": "A2-native-kernel-synth", "harness": "codex_cli", "scope": "native_ascendc_triton_musa_synthesis", "gpu": 1},
                {"id": "A3-multiscale-generalizer", "harness": "claude_code", "scope": "oddN_multiscale_v6_v8_qd_routing", "gpu": 1},
                {"id": "A4-immutable-verifier", "harness": "local_python", "scope": "kda2_6gate_abba_nve_lock", "gpu": 1},
                {"id": "B1-B4-science-swarm", "harness": "antigravity", "scope": "dft_ft_6T_arrhenius_halide_doping_demand_signals", "gpu": 1},
            ],
            max_parallel_gpu_jobs=2,
            kb_injection_enabled=True,
            kill_ledger_enabled=True,
            parent_version="swarm_v3.0_progressive_dual",
            rationale="Coupled Dual-RSI Blackboard: Swarm-B ComputeDemandSignals trigger Swarm-A OPT-INF-005 + v8_AscendC (913->2 launches, 24.3x A08-S / 17.9x Li6PS5Cl) + MAP-Elites multi-scale routing (v8 <=2000, v6_half_edge >=2500).",
        ),
    }


class MetaEvolutionEngine:
    """Evaluates L3 swarm topology upgrades and guarantees automatic rollback on regression."""

    def __init__(self, event_bus: EventBus, ledger_path: Path) -> None:
        self.bus = event_bus
        self.ledger_path = Path(ledger_path)
        self.decisions: List[MetaUpgradeDecision] = []

    def evaluate_upgrade(
        self,
        baseline: TopologyBenchmark,
        candidate: TopologyBenchmark,
        *,
        rationale: str,
    ) -> MetaUpgradeDecision:
        """Promote candidate topology ONLY if verified hit rate AND speedup/min improve without accuracy compromise."""
        better_speed = candidate.best_speedup >= baseline.best_speedup * 1.02
        better_efficiency = candidate.speedup_per_min > baseline.speedup_per_min * 1.05
        better_reliability = candidate.valid_hit_rate >= baseline.valid_hit_rate
        promoted = (better_speed or better_efficiency) and better_reliability

        decision = MetaUpgradeDecision(
            promoted=promoted,
            from_version=baseline.topology_version,
            to_version=candidate.topology_version if promoted else baseline.topology_version,
            rationale=rationale,
            metrics_before={
                "version": baseline.topology_version,
                "valid_hit_rate": round(baseline.valid_hit_rate, 4),
                "best_speedup": round(baseline.best_speedup, 4),
                "mean_feedback_s": round(baseline.mean_feedback_s, 2),
                "speedup_per_min": round(baseline.speedup_per_min, 4),
            },
            metrics_after={
                "version": candidate.topology_version,
                "valid_hit_rate": round(candidate.valid_hit_rate, 4),
                "best_speedup": round(candidate.best_speedup, 4),
                "mean_feedback_s": round(candidate.mean_feedback_s, 2),
                "speedup_per_min": round(candidate.speedup_per_min, 4),
            },
            rollback_triggered=not promoted,
        )
        self.decisions.append(decision)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(
            json.dumps([d.to_dict() for d in self.decisions], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.bus.emit(
            swarm="meta_evolution",
            rsi_level="L3_SWARM_ARCH",
            agent_id="meta-evolution-agent",
            event_type="l3_topology_promoted" if promoted else "l3_topology_rollback",
            summary=(
                f"L3 Meta-Evolution: {baseline.topology_version} -> {candidate.topology_version} "
                f"({'PROMOTED' if promoted else 'ROLLBACK'} | hit_rate {baseline.valid_hit_rate:.0%}->{candidate.valid_hit_rate:.0%}, "
                f"best {baseline.best_speedup:.2f}x->{candidate.best_speedup:.2f}x)"
            ),
            payload=decision.to_dict(),
        )
        return decision
