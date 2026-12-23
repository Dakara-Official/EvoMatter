"""Append-only JSONL EventBus for Live streaming and Time Machine Replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .schemas import RSILevel, SwarmEvent, SwarmKind, utc_now_iso


class EventBus:
    """Thread-safe, append-only event log backing both live dashboards and Replay mode."""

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
