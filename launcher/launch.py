"""Humanize (`hmz`) Fence-Tightening Launcher (`NVlabs/kda/launcher/launch.py`).

Tightens Humanize's per-turn agent filesystem fence (`hmz.runtime.flowing.harnessing.fenced`)
so running agents inside an isolated EvoMatter cell NEVER gain read/write visibility into:
  - `/judge` or `src/evomatter/judge` (immutable 6-Gate, 5-Stage, GRM, SOL, Physics Rubric)
  - private holdout datasets (`tasks/**/holdout.py`)
  - cell bookkeeping (`cell.env`, `.runs/`, humanize epic history)

Works both as a Python importable fence hook (`tightened()`) and CLI launcher (`python launcher/launch.py`).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.abc
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

HARNESSING = "hmz.runtime.flowing.harnessing"

HIDDEN_JUDGE_SUBPATHS: Tuple[str, ...] = (
    "src/evomatter/judge",
    "tasks/dpa4c/infer_force_md/holdout.py",
    ".runs",
    "cell.env",
    "cell.json",
)

ALLOWED_TOOLCHAIN_CACHES: Tuple[str, ...] = (
    "/workspace/.cache",
    "/workspace/.triton",
    "/workspace/.ascend",
    "/workspace/.musa",
    "/workspace/.nv",
)


def tightened(fence: Any, home: str, *, allow_caches: bool = True) -> Any:
    """Strip overly broad read roots (`/`, `home`) and hide judge/holdout paths from an `hmz` fence."""
    roots = {os.sep, os.path.normpath(home)}
    kept_read = tuple(
        p for p in getattr(fence, "read", ())
        if os.path.normpath(str(p)) not in roots
        and not any(h in str(p).replace("\\", "/") for h in HIDDEN_JUDGE_SUBPATHS)
    )
    kept_write = tuple(
        p for p in getattr(fence, "write", ())
        if not any(h in str(p).replace("\\", "/") for h in HIDDEN_JUDGE_SUBPATHS)
    )
    extra_write = tuple(c for c in ALLOWED_TOOLCHAIN_CACHES if allow_caches and os.path.exists(c))
    return dataclasses.replace(fence, read=kept_read, write=(*kept_write, *extra_write))


def tighten(harnessing: Any) -> None:
    """Monkey-hook `hmz.runtime.flowing.harnessing.fenced` identically to NVlabs/kda."""
    drawn = harnessing.fenced

    def fenced(permission, *, workdir, home, profile, environ):
        fence = drawn(permission, workdir=workdir, home=home, profile=profile, environ=environ)
        return tightened(fence, home)

    fenced.tightened = True
    harnessing.fenced = fenced


class TighteningFinder(importlib.abc.MetaPathFinder):
    """Installs `tighten()` automatically as soon as Humanize imports `harnessing`."""

    def find_spec(self, name: str, path: Any = None, target: Any = None):
        if name != HARNESSING:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def _exec(module: Any) -> None:
            orig_exec(module)
            tighten(module)

        spec.loader.exec_module = _exec  # type: ignore[method-assign]
        return spec


def install_fence_hook() -> None:
    if not any(isinstance(f, TighteningFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, TighteningFinder())


def build_hmz_command(
    *,
    flow_ref: str,
    task_prompt: str,
    agents: dict[str, str],
    params: dict[str, Any],
    budget_cost: Optional[float] = None,
    budget_duration: Optional[str] = None,
) -> List[str]:
    cmd = ["hmz", "run", "-f", flow_ref]
    for role, nous in sorted(agents.items()):
        cmd.extend(["-a", f"{role}={nous}"])
    for k, v in sorted(params.items()):
        cmd.extend(["-p", f"{k}={v}"])
    if budget_cost is not None:
        cmd.extend(["-p", f"budget.cost={budget_cost}"])
    if budget_duration is not None:
        cmd.extend(["-p", f"budget.duration={budget_duration}"])
    cmd.append(task_prompt)
    return cmd


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flow", required=True, help="Flow ref inside workflows/ Flowverse (e.g. swarm_a_flame_chase)")
    ap.add_argument("--task", required=True, help="Task prompt string")
    ap.add_argument("--agent", action="append", default=[], help="role=harness/model:effort (repeatable)")
    ap.add_argument("--param", action="append", default=[], help="key=value flow parameter (repeatable)")
    ap.add_argument("--budget-cost", type=float, default=None)
    ap.add_argument("--budget-duration", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print constructed hmz command without executing")
    args = ap.parse_args(argv)

    agents = dict(item.split("=", 1) for item in args.agent if "=" in item)
    params = dict(item.split("=", 1) for item in args.param if "=" in item)
    cmd = build_hmz_command(
        flow_ref=args.flow,
        task_prompt=args.task,
        agents=agents,
        params=params,
        budget_cost=args.budget_cost,
        budget_duration=args.budget_duration,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "fence_hook": "armed", "command": cmd}, indent=2))
        return 0

    install_fence_hook()
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
