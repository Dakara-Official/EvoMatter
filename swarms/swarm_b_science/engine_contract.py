"""Decoupled Engine Registry & Async ComputeDemandSignal Contract (Swarm A <-> Swarm B).

Architectural Principle (Proven Empirically on Ascend 910 & MTT S5000):
  - Swarm A optimizes **weight-agnostic** DPA4C (118-element) training & inference engines per chip.
  - Any post-trained checkpoint produced by Swarm B (Li6PS5Cl, Li5PS4Cl2, Li7PS6, AgPd, etc.)
    reuses Swarm A's compiled kernels with **Speedup Retention R ~ 1.00** (zero kernel rewrite!).
  - Therefore Swarm A and Swarm B are **cleanly decoupled at runtime**:
      1. Swarm B resolves its compute engine purely by `(chip, domain, natoms, t_act, precision)`
         via `DecoupledEngineRegistry` (reads Swarm A's verified QD Archive).
      2. Only when Swarm B encounters an unoptimized *workload envelope* (e.g., `N > 3,328`,
         `T_act > 8` high-entropy alloy, or `100 ps` low-T budget bottleneck) does it publish an
         asynchronous, non-blocking `ComputeDemandSignal` to Swarm A's priority queue.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class EngineReleaseSpec:
    engine_id: str
    chip: str
    domain: str  # "infer" | "train"
    min_atoms: int
    max_atoms: int
    max_active_species: int
    precision_class: str
    verified_speedup: float
    verified_sol_score: float
    retention_r_verified: float
    artifact_ref: str
    weight_agnostic: bool = True

    def supports(self, *, chip: str, domain: str, natoms: int, t_act: int) -> bool:
        return (
            self.chip == chip
            and self.domain == domain
            and self.min_atoms <= natoms <= self.max_atoms
            and t_act <= self.max_active_species
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComputeDemandSignal:
    """Async, non-blocking optimization request emitted by Swarm B when a workload envelope lacks SOL coverage."""

    signal_id: str
    source_study: str
    target_chip: str
    domain: str  # "infer" | "train"
    workload_envelope: Dict[str, Any]  # {"natoms": int, "t_act": int, "horizon_ps": float, "batch_size": int}
    scientific_bottleneck: str
    requested_speedup_factor: float
    priority_dimension: str  # D1..D5 hint
    created_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecoupledEngineRegistry:
    """Weight-agnostic registry routing Swarm B workloads to Swarm A's fastest verified QD engine."""

    def __init__(self, releases: List[EngineReleaseSpec]) -> None:
        self.releases = list(releases)

    @classmethod
    def default_verified_releases(cls) -> "DecoupledEngineRegistry":
        return cls(
            [
                EngineReleaseSpec(
                    engine_id="ascend_v8_native_ascendc_2kernel",
                    chip="ascend_910",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=2000,
                    max_active_species=8,
                    precision_class="fp32_strict_zero_atomic",
                    verified_speedup=18.97,
                    verified_sol_score=0.9522,
                    retention_r_verified=1.0286,
                    artifact_ref="engines/ascend_cann/dpa4c_v8_ascendc.asc",
                ),
                EngineReleaseSpec(
                    engine_id="ascend_v6_half_edge_cube_npugraph",
                    chip="ascend_910",
                    domain="infer",
                    min_atoms=2001,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_half_edge_cube",
                    verified_speedup=5.44,
                    verified_sol_score=0.8458,
                    retention_r_verified=1.00,
                    artifact_ref="engines/common/dpa4c_v6_half_edge.py",
                ),
                EngineReleaseSpec(
                    engine_id="ascend_v6_train_ascendc_adam17",
                    chip="ascend_910",
                    domain="train",
                    min_atoms=1,
                    max_atoms=1024,
                    max_active_species=118,
                    precision_class="fp32_static_geom_adam17",
                    verified_speedup=5.29,
                    verified_sol_score=0.8419,
                    retention_r_verified=1.00,
                    artifact_ref="engines/ascend_cann/adam_fused17_ascendc.asc",
                ),
                EngineReleaseSpec(
                    engine_id="s5000_v19_ozaki_fp16x6_whitebox",
                    chip="mtt_s5000",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_ozaki_fp16x6",
                    verified_speedup=32.71,
                    verified_sol_score=0.9719,
                    retention_r_verified=0.99,
                    artifact_ref="evidence/replay_s5000.json",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v7_triton_cudagraph_armed",
                    chip="nvidia_cuda",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_triton_fused_cudagraph",
                    verified_speedup=1.0,
                    verified_sol_score=0.50,
                    retention_r_verified=1.00,
                    artifact_ref="engines/nvidia_cuda/triton_dpa4c_kernel.py",
                ),
            ]
        )

    def resolve(
        self,
        *,
        chip: str,
        domain: str,
        natoms: int,
        t_act: int,
    ) -> Optional[EngineReleaseSpec]:
        matches = [r for r in self.releases if r.supports(chip=chip, domain=domain, natoms=natoms, t_act=t_act)]
        if not matches:
            return None
        matches.sort(key=lambda r: (r.verified_sol_score, r.verified_speedup), reverse=True)
        return matches[0]


def emit_compute_demand_signal(queue_path: Path, signal: ComputeDemandSignal) -> Path:
    """Append an async ComputeDemandSignal to the shared decoupled blackboard queue."""
    queue_path = Path(queue_path).resolve()
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    if not signal.created_at_utc:
        signal.created_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with queue_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(signal.to_dict(), ensure_ascii=False) + "\n")
    return queue_path
