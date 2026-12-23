"""Core immutable schemas for EvoMatter Dual-RSI Swarm Orchestrator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


SwarmKind = Literal["swarm_a_infra", "swarm_b_science", "meta_evolution"]
RSILevel = Literal["L1_ARTIFACT", "L2_STRATEGY", "L3_SWARM_ARCH"]
HarnessKind = Literal["codex_cli", "claude_code", "antigravity", "local_python"]
HardwareTarget = Literal["nvidia_a100", "ascend_910b", "ascend_910c", "ascend_a3", "s5000_seed", "metax_c500"]


@dataclass
class SwarmEvent:
    """Append-only event driving both live UI telemetry and Time Machine replay."""

    seq: int
    timestamp_utc: str
    swarm: SwarmKind
    rsi_level: RSILevel
    agent_id: str
    event_type: str  # e.g. task_started, hypothesis_proposed, abba_result, verifier_pass, verifier_reject, meta_upgrade
    summary: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ABBAReceipt:
    """Same-card paired 4-leg ABBA benchmark receipt (A1 -> B1 -> B2 -> A2)."""

    task_name: str
    hardware: HardwareTarget
    device_uuid: str
    baseline_version: str
    candidate_version: str
    a1_ms: float
    b1_ms: float
    b2_ms: float
    a2_ms: float
    clocks_before_mhz: Optional[float] = None
    clocks_after_mhz: Optional[float] = None
    temp_before_c: Optional[float] = None
    temp_after_c: Optional[float] = None

    @property
    def baseline_gm_ms(self) -> float:
        return (self.a1_ms * self.a2_ms) ** 0.5

    @property
    def candidate_gm_ms(self) -> float:
        return (self.b1_ms * self.b2_ms) ** 0.5

    @property
    def speedup(self) -> float:
        return self.baseline_gm_ms / self.candidate_gm_ms

    @property
    def baseline_drift_pct(self) -> float:
        return abs(self.a2_ms - self.a1_ms) / min(self.a1_ms, self.a2_ms) * 100.0

    @property
    def candidate_drift_pct(self) -> float:
        return abs(self.b2_ms - self.b1_ms) / min(self.b1_ms, self.b2_ms) * 100.0


@dataclass
class AccuracyReceipt:
    """Scientific numerical accuracy and physical conservation verification receipt."""

    task_name: str
    energy_rmse_ev_per_atom: float
    force_rmse_ev_per_angstrom: float
    baseline_energy_rmse: Optional[float] = None
    baseline_force_rmse: Optional[float] = None
    nve_energy_drift_ev_per_atom_per_ps: Optional[float] = None
    eflag_parity_max_diff: Optional[float] = None
    seeds_verified: List[int] = field(default_factory=lambda: [42])
    non_finite_count: int = 0


@dataclass
class SwarmTopologyConfig:
    """Versioned swarm architecture subject to L3 Meta-Evolution with mandatory rollback."""

    version: str
    swarm: SwarmKind
    roles: List[Dict[str, Any]]
    max_parallel_gpu_jobs: int
    kb_injection_enabled: bool
    kill_ledger_enabled: bool
    parent_version: Optional[str] = None
    rationale: str = ""
