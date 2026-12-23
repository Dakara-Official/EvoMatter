"""L3 Meta-Evolution Engine: Self-Improving Flow/Skill/Routing Architecture with Mandatory Auto-Rollback."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from evomatter.memory.event_bus import EventBus, SwarmTopologyConfig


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
    return {
        "swarm_v1.0_cold": SwarmTopologyConfig(
            version="swarm_v1.0_cold",
            swarm="swarm_a_infra",
            roles=[{"id": "mono-worker", "harness": "codex_cli", "scope": "all_shapes_and_stages"}],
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
        "swarm_v3.0_kda_rsibench_hmz": SwarmTopologyConfig(
            version="swarm_v3.0_kda_rsibench_hmz",
            swarm="dual_coupled",
            roles=[
                {"id": "swarm_a_flowverse", "harness": "hmz", "scope": "e2k_brainstorm_flame_chase_k2e", "gpu": 1},
                {"id": "swarm_b_flowverse", "harness": "hmz", "scope": "evoscientist_plan_fork_reflect_autoskills", "gpu": 1},
                {"id": "immutable_judge", "harness": "isolated_process", "scope": "5stage_6gate_sol_grm_physics_rubric", "gpu": 1},
                {"id": "dual_swarm_root", "harness": "hmz", "scope": "compute_roi_envpool_outworlder_face", "gpu": 0},
            ],
            max_parallel_gpu_jobs=4,
            kb_injection_enabled=True,
            kill_ledger_enabled=True,
            parent_version="swarm_v2.0_evokernel_kb",
            rationale="Unified Humanize Flowverse + KDA physical cell isolation + RSIBench SOL/GRM/OCI + decoupled Swarm B.",
        ),
    }


class MetaEvolutionEngine:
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
