"""KDA-style `task.toml` TaskSpec parser & discovery for both Swarm A (Infra) and Swarm B (Science)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


@dataclass(frozen=True)
class TaskSpec:
    name: str
    domain: str  # "infer" | "train" | "science"
    task_dir: Path
    task_md: Path
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def engine(self) -> str:
        return str(self.raw.get("task", {}).get("engine", "dpa4c_nano_118elem"))

    @property
    def is_science(self) -> bool:
        return self.domain == "science"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "engine": self.engine,
            "task_dir": str(self.task_dir),
            "task_md": str(self.task_md),
            "raw": self.raw,
        }


def load_task_dir(task_dir: Path) -> TaskSpec:
    task_dir = Path(task_dir).resolve()
    toml_p = task_dir / "task.toml"
    if not toml_p.exists():
        raise FileNotFoundError(f"Missing task.toml in {task_dir}")
    raw = tomllib.loads(toml_p.read_text(encoding="utf-8"))
    meta = raw.get("task", {})
    name = str(meta.get("name") or task_dir.name)
    domain = str(meta.get("domain") or "infer")
    return TaskSpec(
        name=name,
        domain=domain,
        task_dir=task_dir,
        task_md=task_dir / "TASK.md",
        raw=raw,
    )


def discover_tasks(tasks_root: Path) -> Dict[str, TaskSpec]:
    tasks_root = Path(tasks_root).resolve()
    out: Dict[str, TaskSpec] = {}
    if not tasks_root.exists():
        return out
    for toml_p in sorted(tasks_root.rglob("task.toml")):
        spec = load_task_dir(toml_p.parent)
        out[spec.name] = spec
    return out


def resolve_task(ref: str | Path, *, tasks_root: Path | None = None) -> TaskSpec:
    p = Path(ref)
    if p.is_dir() and (p / "task.toml").exists():
        return load_task_dir(p)
    root = tasks_root or (Path.cwd() / "tasks")
    found = discover_tasks(root)
    if str(ref) in found:
        return found[str(ref)]
    raise KeyError(f"Unknown EvoMatter task ref {ref!r}; discovered={sorted(found.keys())}")
