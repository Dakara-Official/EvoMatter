"""KDA-Grade Cell Stager for EvoMatter Swarm A & Swarm B (`NVlabs/kda/launcher/stage_cells.py`).

Stages isolated experiment cells from frozen `tasks/**/task.toml` contracts:
  <cells_root>/<task_name>__<chip>__<seed>/
    ├── TASK.md                    # Frozen task contract (read-only inside agent fence)
    ├── cell.env                   # Non-secret launcher metadata (outside agent fence!)
    ├── .skills/                   # Snapshotted chip & science SKILL.md directories
    ├── .runs/                     # Broker locks, receipts, and judge CSV ledger
    ├── submission/
    │   └── submit_layer.tar.gz    # Phase-0 Deliver-Before-Optimize baseline OCI layer
    └── repo/                      # Isolated git worktree / workspace copy for the agent
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evomatter.delivery.oci_layer import build_and_commit_layer
from evomatter.tasks.spec import TaskSpec, discover_tasks, resolve_task

DEFAULT_SKILLS_BY_CHIP = {
    "ascend_910": ("dpa4c-5layer-opt", "ascend910-hardware"),
    "mtt_s5000": ("dpa4c-5layer-opt", "s5000-mp31-hardware"),
    "nvidia_cuda": ("dpa4c-5layer-opt", "cuda-triton-hardware"),
}

DEFAULT_SCIENCE_SKILLS = ("science-argyrodite-ion-transport", "science-melt-quench-liquid-alloy")


def stage_cell(
    *,
    cells_root: Path,
    task_spec: TaskSpec,
    chip: str,
    seed: str,
    flow: str,
    skills_root: Path = ROOT / "skills",
    seed_files: Optional[Dict[str, Path]] = None,
    baseline_deliver: Sequence[str] = (),
) -> Path:
    """Create a physically structured isolated experiment cell with Phase-0 OCI baseline."""
    cell_name = f"{task_spec.name}__{chip}__{seed}"
    cell_dir = Path(cells_root).resolve() / cell_name
    repo_dir = cell_dir / "repo"
    runs_dir = cell_dir / ".runs"
    skills_dir = cell_dir / ".skills"
    sub_dir = cell_dir / "submission"

    for d in (repo_dir, runs_dir, skills_dir, sub_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Freeze TASK.md & task.toml snapshot
    if task_spec.task_md.exists():
        shutil.copy2(task_spec.task_md, cell_dir / "TASK.md")
    shutil.copy2(task_spec.task_dir / "task.toml", cell_dir / "task.toml")

    # 2. Snapshot relevant modular skills (chip skills for Swarm A, AutoSkills for Swarm B)
    chosen_skills = list(DEFAULT_SCIENCE_SKILLS if task_spec.is_science else DEFAULT_SKILLS_BY_CHIP.get(chip, ("dpa4c-5layer-opt",)))
    staged_skills: List[str] = []
    for sk in chosen_skills:
        src_sk = skills_root / sk
        if src_sk.is_dir():
            dst_sk = skills_dir / sk
            if dst_sk.exists():
                shutil.rmtree(dst_sk)
            shutil.copytree(src_sk, dst_sk)
            staged_skills.append(sk)

    # 3. Copy seed workspace files
    copied_rels: List[str] = []
    for rel, src_path in (seed_files or {}).items():
        if src_path.exists():
            dst = repo_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst)
            copied_rels.append(rel)

    # 4. RSIBench-Infra Phase 0 ("Deliver Before Optimize"): build baseline OCI whitebox layer!
    deliver_list = [r for r in baseline_deliver if (repo_dir / r).exists()]
    if not deliver_list and copied_rels:
        deliver_list = [copied_rels[0]]
    phase0_sha = ""
    if deliver_list:
        rec = build_and_commit_layer(
            repo_root=repo_dir,
            deliver_relpaths=deliver_list,
            out_layer_path=sub_dir / "submit_layer.tar.gz",
            required_entrypoint=deliver_list[0],
            label="phase0_baseline",
        )
        phase0_sha = rec.sha256[:16]

    # 5. Write non-secret cell.env & metadata outside repo/ (hidden from agent fence!)
    meta = {
        "cell_name": cell_name,
        "task_name": task_spec.name,
        "domain": task_spec.domain,
        "chip": chip,
        "seed": seed,
        "flow": flow,
        "skills": staged_skills,
        "phase0_layer_sha256_prefix": phase0_sha,
    }
    (cell_dir / "cell.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    env_lines = [
        f"EVOMATTER_CELL={cell_dir.as_posix()}",
        f"EVOMATTER_TASK={task_spec.name}",
        f"EVOMATTER_DOMAIN={task_spec.domain}",
        f"EVOMATTER_CHIP={chip}",
        f"EVOMATTER_FLOW={flow}",
    ]
    (cell_dir / "cell.env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    return cell_dir


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cells_root", type=Path)
    ap.add_argument("seed")
    ap.add_argument("tasks", nargs="*", help="Task names or directories; empty stages all discovered tasks.")
    ap.add_argument("--chip", choices=("ascend_910", "mtt_s5000", "nvidia_cuda"), default="ascend_910")
    ap.add_argument("--flow", default="swarm_a_flame_chase")
    args = ap.parse_args(argv)

    discovered = discover_tasks(ROOT / "tasks")
    targets = [resolve_task(t, tasks_root=ROOT / "tasks") for t in args.tasks] if args.tasks else list(discovered.values())
    staged = []
    for spec in targets:
        flow_name = "swarm_b_science_discovery" if spec.is_science else args.flow
        seeds = (
            {"science/analysis/md_metrics.py": ROOT / "science" / "analysis" / "md_metrics.py"}
            if spec.is_science
            else {"engines/common/dpa4c_analytic_engine.py": ROOT / "engines" / "common" / "dpa4c_analytic_engine.py"}
        )
        cdir = stage_cell(
            cells_root=args.cells_root,
            task_spec=spec,
            chip=args.chip,
            seed=args.seed,
            flow=flow_name,
            seed_files=seeds,
            baseline_deliver=list(seeds.keys()),
        )
        staged.append(str(cdir))
    print(json.dumps({"staged_cells": staged}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
