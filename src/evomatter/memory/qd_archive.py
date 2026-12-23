"""Kernaut MAP-Elites Quality-Diversity (QD) Archive (verified-only elites)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class QDEntry:
    entry_id: str
    niche_key: str
    swarm: str
    hardware: str
    workload: str
    precision_class: str
    primary_score: float
    secondary_metrics: Dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""
    parent_id: Optional[str] = None
    kb_ids_used: List[str] = field(default_factory=list)
    artifact_ref: str = ""
    verified: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QualityDiversityArchive:
    def __init__(self, archive_path: Path) -> None:
        self.archive_path = Path(archive_path)
        self.elites: Dict[str, QDEntry] = {}
        self.history: List[QDEntry] = []
        self._fingerprints: set[str] = set()
        if self.archive_path.exists():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.archive_path.read_text(encoding="utf-8"))
        for item in data.get("elites", {}).values():
            e = QDEntry(**item)
            self.elites[e.niche_key] = e
        for item in data.get("history", []):
            e = QDEntry(**item)
            self.history.append(e)
            if e.fingerprint:
                self._fingerprints.add(e.fingerprint)

    @staticmethod
    def compute_fingerprint(spec: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def is_novel(self, spec: Dict[str, Any]) -> Tuple[bool, str]:
        fp = self.compute_fingerprint(spec)
        return (fp not in self._fingerprints), fp

    def submit(self, entry: QDEntry) -> Tuple[bool, str]:
        if not entry.verified:
            self.history.append(entry)
            self.save()
            return False, "rejected: unverified candidate cannot enter QD elites"

        if entry.fingerprint:
            self._fingerprints.add(entry.fingerprint)
        self.history.append(entry)

        prev = self.elites.get(entry.niche_key)
        if prev is None or entry.primary_score > prev.primary_score * 1.005:
            self.elites[entry.niche_key] = entry
            self.save()
            delta = f"+{((entry.primary_score / prev.primary_score) - 1) * 100:.2f}%" if prev else "NEW NICHE"
            return True, f"promoted to niche '{entry.niche_key}' ({delta})"

        self.save()
        return False, f"kept archive history; below niche elite ({entry.primary_score:.4f} <= {prev.primary_score:.4f})"

    def save(self) -> None:
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "evomatter.qd_archive.v1",
            "n_niches": len(self.elites),
            "n_total_evaluated": len(self.history),
            "elites": {k: v.to_dict() for k, v in sorted(self.elites.items())},
            "history": [h.to_dict() for h in self.history],
        }
        self.archive_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
