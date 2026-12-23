"""File-Backed Scientific Observation Graph (adapted from EvoScientist `memory/observations/store.py`).

Stores atomic material-science findings, hypotheses, physical anomalies, and negative lessons
as human-readable Markdown files with YAML-like frontmatter + typed causal graph edges:
  - `supports`    : empirical evidence confirming a hypothesis or finding
  - `contradicts` : evidence falsifying a prior assumption (e.g., caged beta<0.75 vs high NE sigma)
  - `refines`     : higher-precision / longer-horizon update (e.g., 6 ps -> 30 ps x 3 seeds)
  - `motivates`   : finding triggering a new experimental stage or Swarm-A ComputeDemandSignal
  - `supersedes`  : newer verified result replacing a preliminary scout estimate

Enables cross-session scientific self-improvement (Ideation Memory + Experimentation Memory +
Science Kill Ledger) without bloating agent context windows.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

ObservationType = Literal["finding", "hypothesis", "anomaly", "negative_lesson", "protocol"]
RelationType = Literal["supports", "contradicts", "refines", "motivates", "supersedes"]


@dataclass
class ObservationLink:
    target_id: str
    relation: RelationType
    reason: str
    linked_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScientificObservation:
    obs_id: str
    title: str
    memory_type: ObservationType
    material_system: str
    summary: str
    body_md: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    source_agent: str = "swarm-b-scientist"
    evidence_ref: str = ""
    confidence: float = 0.9
    links: List[ObservationLink] = field(default_factory=list)
    created_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obs_id": self.obs_id,
            "title": self.title,
            "memory_type": self.memory_type,
            "material_system": self.material_system,
            "summary": self.summary,
            "body_md": self.body_md,
            "metrics": self.metrics,
            "tags": self.tags,
            "source_agent": self.source_agent,
            "evidence_ref": self.evidence_ref,
            "confidence": self.confidence,
            "links": [lnk.to_dict() for lnk in self.links],
            "created_at_utc": self.created_at_utc,
        }

    def to_markdown(self) -> str:
        rel_lines = "\n".join(
            f"  - target: {l.target_id} | relation: {l.relation} | reason: {l.reason}"
            for l in self.links
        )
        return (
            "---\n"
            f"id: {self.obs_id}\n"
            f"title: {self.title}\n"
            f"memory_type: {self.memory_type}\n"
            f"material_system: {self.material_system}\n"
            f"confidence: {self.confidence:.2f}\n"
            f"source_agent: {self.source_agent}\n"
            f"evidence_ref: {self.evidence_ref}\n"
            f"tags: [{', '.join(self.tags)}]\n"
            f"created_at_utc: {self.created_at_utc}\n"
            + (f"related_observations:\n{rel_lines}\n" if rel_lines else "related_observations: []\n")
            + "---\n\n"
            f"## Summary\n{self.summary}\n\n"
            f"## Details\n{self.body_md}\n\n"
            f"## Quantitative Metrics\n```json\n{json.dumps(self.metrics, indent=2)}\n```\n"
        )


class ObservationGraphStore:
    """Persistent file-backed Observation Graph & Science Kill Ledger for Swarm B."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.obs_dir = self.root_dir / "observations"
        self.index_path = self.root_dir / "observation_graph.json"
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.observations: Dict[str, ScientificObservation] = {}
        if self.index_path.exists():
            self._load_index()

    def _load_index(self) -> None:
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        for item in raw.get("observations", []):
            links = [ObservationLink(**l) for l in item.get("links", [])]
            self.observations[item["obs_id"]] = ScientificObservation(
                obs_id=item["obs_id"],
                title=item["title"],
                memory_type=item["memory_type"],
                material_system=item["material_system"],
                summary=item["summary"],
                body_md=item["body_md"],
                metrics=item.get("metrics", {}),
                tags=item.get("tags", []),
                source_agent=item.get("source_agent", "swarm-b"),
                evidence_ref=item.get("evidence_ref", ""),
                confidence=float(item.get("confidence", 0.9)),
                links=links,
                created_at_utc=item.get("created_at_utc", ""),
            )

    def _save_index(self) -> None:
        payload = {
            "schema_version": "evomatter.science.observation_graph.v1",
            "n_observations": len(self.observations),
            "n_edges": sum(len(o.links) for o in self.observations.values()),
            "n_negative_lessons": sum(1 for o in self.observations.values() if o.memory_type == "negative_lesson"),
            "observations": [o.to_dict() for o in self.observations.values()],
        }
        self.index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def record(self, obs: ScientificObservation) -> Path:
        if not obs.created_at_utc:
            obs.created_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.observations[obs.obs_id] = obs
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", obs.obs_id) + ".md"
        md_path = self.obs_dir / safe_name
        md_path.write_text(obs.to_markdown(), encoding="utf-8")
        self._save_index()
        return md_path

    def link(self, source_id: str, target_id: str, relation: RelationType, reason: str) -> None:
        if source_id not in self.observations or target_id not in self.observations:
            raise KeyError(f"Cannot link unknown observation ids: {source_id} -> {target_id}")
        src = self.observations[source_id]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not any(l.target_id == target_id and l.relation == relation for l in src.links):
            src.links.append(ObservationLink(target_id=target_id, relation=relation, reason=reason, linked_at_utc=now))
        self.record(src)

    def retrieve(
        self,
        query: str,
        *,
        material_system: Optional[str] = None,
        include_negative_lessons: bool = True,
        top_k: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve relevant positive scientific observations + mandatory Science Kill Ledger lessons."""
        tokens = {t for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) >= 2}
        scored: List[tuple[float, ScientificObservation]] = []
        negatives: List[ScientificObservation] = []

        for obs in self.observations.values():
            if obs.memory_type == "negative_lesson":
                negatives.append(obs)
                continue
            haystack = f"{obs.title} {obs.material_system} {obs.summary} {' '.join(obs.tags)}".lower()
            overlap = sum(1 for tok in tokens if tok in haystack)
            mat_bonus = 2.0 if (material_system and material_system.lower() in obs.material_system.lower()) else 0.0
            score = overlap + mat_bonus + obs.confidence * 0.5 + 0.1 * len(obs.links)
            scored.append((score, obs))

        scored.sort(key=lambda x: x[0], reverse=True)
        return {
            "relevant_observations": [o.to_dict() for _, o in scored[:top_k]],
            "science_kill_lessons": [n.to_dict() for n in negatives] if include_negative_lessons else [],
        }

    def export_summary(self) -> Dict[str, Any]:
        return {
            "n_observations": len(self.observations),
            "n_edges": sum(len(o.links) for o in self.observations.values()),
            "by_type": {
                t: sum(1 for o in self.observations.values() if o.memory_type == t)
                for t in ("finding", "hypothesis", "anomaly", "negative_lesson", "protocol")
            },
            "observations": [
                {
                    "obs_id": o.obs_id,
                    "title": o.title,
                    "memory_type": o.memory_type,
                    "material_system": o.material_system,
                    "summary": o.summary,
                    "links": [l.to_dict() for l in o.links],
                }
                for o in self.observations.values()
            ],
        }
