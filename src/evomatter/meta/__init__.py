"""L3 Meta-Evolution Engine with Mandatory Auto-Rollback."""

from .meta_evolution import MetaEvolutionEngine, MetaUpgradeDecision, TopologyBenchmark, default_swarm_topologies

__all__ = [
    "MetaEvolutionEngine",
    "MetaUpgradeDecision",
    "TopologyBenchmark",
    "default_swarm_topologies",
]
