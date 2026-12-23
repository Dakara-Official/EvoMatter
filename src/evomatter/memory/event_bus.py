"""Append-only JSONL EventBus and canonical Swarm schemas."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


SwarmKind = Literal["swarm_a_infra", "swarm_b_science", "meta_evolution", "dual_coupled"]
RSILevel = Literal["L1_ARTIFACT", "L2_STRATEGY", "L3_SWARM_ARCH"]


@dataclass
class SwarmEvent:
    seq: int
    timestamp_utc: str
    swarm: SwarmKind
    rsi_level: RSILevel
    agent_id: str
    event_type: str
    summary: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwarmTopologyConfig:
    version: str
    swarm: SwarmKind
    roles: List[Dict[str, Any]]
    max_parallel_gpu_jobs: int
    kb_injection_enabled: bool
    kill_ledger_enabled: bool
    parent_version: Optional[str] = None
    rationale: str = ""


class EventBus:
    """Append-only JSONL EventBus backing live dashboards, traces, and Replay mode."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._subscribers: List[Callable[[SwarmEvent], None]] = []
        self._seq = self._recover_last_seq()

    def _recover_last_seq(self) -> int:
        if not self.log_path.exists():
            return 0
        last = 0
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    last = max(last, int(json.loads(line).get("seq", 0)))
                except Exception:
                    continue
        return last

    def subscribe(self, fn: Callable[[SwarmEvent], None]) -> None:
        self._subscribers.append(fn)

    def emit(
        self,
        *,
        swarm: SwarmKind,
        rsi_level: RSILevel,
        agent_id: str,
        event_type: str,
        summary: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> SwarmEvent:
        self._seq += 1
        evt = SwarmEvent(
            seq=self._seq,
            timestamp_utc=utc_now_iso(),
            swarm=swarm,
            rsi_level=rsi_level,
            agent_id=agent_id,
            event_type=event_type,
            summary=summary,
            payload=payload or {},
        )
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evt.to_dict(), ensure_ascii=False) + "\n")
        for fn in self._subscribers:
            fn(evt)
        return evt

    def read_events(self, since_seq: int = 0) -> Iterable[SwarmEvent]:
        if not self.log_path.exists():
            return []
        out: List[SwarmEvent] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if int(data.get("seq", 0)) > since_seq:
                    out.append(SwarmEvent(**data))
        return out
