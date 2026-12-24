"""Shared path resolution and import bootstrap for EvoMatter engines & science runners.

Eliminates hardcoded remote `/workspace/evomatter` paths and flat-directory import assumptions
so every script in `engines/`, `science/`, and `scripts/` runs cleanly from a fresh `git clone`
on Windows, Linux, Huawei Ascend 910C, or Google Colab NVIDIA GPUs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Walk upward from `start` (or this file) to locate the EvoMatter repository root."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").is_file() and (cand / "src" / "evomatter").is_dir():
            return cand
    return Path(__file__).resolve().parents[2]


def resolve_evomatter_root(explicit: Optional[str | Path] = None) -> Path:
    """Resolve the active EvoMatter data/workspace root (CLI arg -> $EVOMATTER_ROOT -> repo root)."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_root = os.environ.get("EVOMATTER_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo = find_repo_root()
    # Respect /workspace/evomatter if running inside a remote NPU/GPU container with data mounted there
    ws = Path("/workspace/evomatter")
    if ws.is_dir() and (ws / "models").is_dir() and not (repo / "models").is_dir():
        return ws
    return repo


def resolve_ascendc_so(so_name: str, root: Optional[Path] = None) -> Path:
    """Locate a compiled Ascend C shared library (`libdpa4c_v8_ascendc.so`, `libadam_fused17.so`)."""
    repo = find_repo_root()
    r = resolve_evomatter_root(root)
    candidates = [
        repo / "engines" / "ascend_cann" / "build" / so_name,
        r / "ascendc_lab" / so_name,
        r / "build" / so_name,
        Path("/workspace/evomatter/ascendc_lab") / so_name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def bootstrap_evomatter_paths(start: Optional[Path] = None) -> Path:
    """Insert EvoMatter's `src/`, `engines/*`, and `science/*` directories onto `sys.path` once."""
    repo = find_repo_root(start)
    dirs = [
        repo / "src",
        repo,
        repo / "engines" / "common",
        repo / "engines" / "ascend_cann",
        repo / "engines" / "nvidia_cuda",
        repo / "science" / "analysis",
        repo / "science" / "datasets",
        repo / "science" / "experiments",
    ]
    for d in reversed(dirs):
        s = str(d)
        if d.is_dir() and s not in sys.path:
            sys.path.insert(0, s)
    return repo
