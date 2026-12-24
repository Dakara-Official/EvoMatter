"""Unified `evomatter` CLI — single agent/judge/operator entrypoint (KDA + RSIBench-Infra + Swarm B)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from evomatter.delivery.oci_layer import build_and_commit_layer
from evomatter.hmz_runtime import load_live_measured_speedups, run_live_dual_swarm_campaign
from evomatter.judge.five_stage import run_stage0_static_check
from evomatter.judge.physics_rubric import grade_material_science_study
from evomatter.judge.sol_scorer import (
    build_default_dpa4c_sol_table,
    rank_bottlenecks_by_sol_headroom,
    score_with_sol,
)
from evomatter.memory.autoskills import distill_autoskills_from_observations
from evomatter.memory.observation_graph import ObservationGraphStore
from evomatter.registry.engine_contract import DecoupledEngineRegistry, evaluate_compute_roi
from evomatter.tasks.spec import discover_tasks


def _cmd_tasks(args: argparse.Namespace) -> int:
    found = discover_tasks(args.tasks_root)
    print(json.dumps({k: v.to_dict() for k, v in found.items()}, indent=2))
    return 0


def _cmd_sol(args: argparse.Namespace) -> int:
    table = build_default_dpa4c_sol_table()
    # Dynamically load real measured silicon speedups from evidence/*.json (no hardcoded table)
    repo = Path(args.repo).resolve()
    measured = load_live_measured_speedups(repo)
    rows = [
        score_with_sol(raw_speedup=measured.get(tid, 1.0), gates_passed=True, grm_compliant=True, ref=ref)
        for tid, ref in table.items()
        if not args.chip or ref.chip == args.chip
    ]
    ranked = rank_bottlenecks_by_sol_headroom(rows)
    print(json.dumps({"evidence_loaded_tasks": sorted(measured.keys()), "ranked_by_sol_headroom": ranked}, indent=2))
    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    reg = DecoupledEngineRegistry.default_verified_releases()
    spec = reg.resolve(chip=args.chip, domain=args.domain, natoms=args.natoms, t_act=args.t_act)
    payload: Dict[str, Any] = {
        "query": {"chip": args.chip, "domain": args.domain, "natoms": args.natoms, "t_act": args.t_act},
        "resolved": spec.to_dict() if spec is not None else None,
        "uncovered_envelope": spec is None,
    }
    print(json.dumps(payload, indent=2))
    return 0 if spec is not None else 2


def _cmd_submit(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    files = [f.strip() for f in args.files if f.strip()]
    ok, errs, grm = run_stage0_static_check(repo, files, domain=args.domain)
    if not ok:
        print(json.dumps({"accepted": False, "stage": "Stage0_Static_And_GRM", "errors": errs, "grm": grm.to_dict()}, indent=2))
        return 1
    receipt = build_and_commit_layer(
        repo_root=repo,
        deliver_relpaths=files,
        out_layer_path=Path(args.out),
        required_entrypoint=args.entrypoint or "",
        whiteout_relpaths=args.whiteout or (),
        label=args.label,
    )
    print(json.dumps({"accepted": True, "stage": "Stage0_Static_And_GRM", "grm": grm.to_dict(), "layer_receipt": receipt.to_dict()}, indent=2))
    return 0


def _cmd_science_grade(args: argparse.Namespace) -> int:
    ev = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    rep = grade_material_science_study(
        study_id=args.study_id,
        material_class=args.material_class,
        evidence=ev,
    )
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.passed else 1


def _cmd_roi(args: argparse.Namespace) -> int:
    profitable, saved, reason = evaluate_compute_roi(
        estimated_opt_seconds=args.opt_seconds,
        baseline_science_seconds=args.baseline_md_seconds,
        requested_speedup_factor=args.speedup,
    )
    print(json.dumps({"profitable": profitable, "net_saved_seconds": saved, "reason": reason}, indent=2))
    return 0 if profitable else 1


def _cmd_distill_skills(args: argparse.Namespace) -> int:
    store = ObservationGraphStore(Path(args.memory_dir))
    emitted = distill_autoskills_from_observations(store, skills_root=Path(args.skills_root), auto_approve=True)
    print(json.dumps({"distilled": emitted}, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    judge_dir = root / "src" / "evomatter" / "judge"
    digests = {}
    for py in sorted(judge_dir.glob("*.py")):
        digests[py.name] = hashlib.sha256(py.read_bytes()).hexdigest()[:16]
    tasks = list(discover_tasks(root / "tasks").keys())
    reg = DecoupledEngineRegistry.default_verified_releases()
    measured = load_live_measured_speedups(root)
    engines_self_contained = (
        (root / "engines" / "common" / "model.py").is_file()
        and (root / "engines" / "common" / "dataset.py").is_file()
        and (root / "engines" / "common" / "paths.py").is_file()
        and (root / "engines" / "ascend_cann" / "build_ascendc.sh").is_file()
    )
    flows = sorted(p.parent.name for p in (root / "workflows").glob("*/hmz.toml"))
    print(
        json.dumps(
            {
                "immutable_judge_sha256": digests,
                "discovered_tasks": tasks,
                "hmz_flows": flows,
                "registered_engines": len(reg.releases),
                "evidence_measured_tasks": len(measured),
                "engines_self_contained": engines_self_contained,
                "ok": len(digests) >= 5 and len(tasks) >= 3 and len(flows) == 9 and engines_self_contained,
            },
            indent=2,
        )
    )
    return 0


def _cmd_run_swarms(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else repo
    sa_cmd = args.swarm_a_cmd.split() if args.swarm_a_cmd else None
    sat_cmd = args.swarm_a_train_cmd.split() if args.swarm_a_train_cmd else None
    sb_cmd = args.swarm_b_cmd.split() if args.swarm_b_cmd else None
    rep = run_live_dual_swarm_campaign(
        repo_root=repo,
        data_root=data_root,
        chip=args.chip,
        device_id=args.device,
        swarm_a_cmd=sa_cmd,
        swarm_a_result_path=args.swarm_a_out,
        swarm_a_train_cmd=sat_cmd,
        swarm_a_train_result_path=args.swarm_a_train_out,
        swarm_b_cmd=sb_cmd,
        swarm_b_result_path=args.swarm_b_out,
        out_trace_path=args.out,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "hmz_trace"}, indent=2))
    a_ok = (not rep["swarm_a"]["executed"]) or rep["swarm_a"].get("exit_code") == 0
    at_ok = (not rep["swarm_a_train"]["executed"]) or rep["swarm_a_train"].get("exit_code") == 0
    b_ok = (not rep["swarm_b"]["executed"]) or rep["swarm_b"].get("exit_code") == 0
    return 0 if (a_ok and at_ok and b_ok) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="evomatter", description="EvoMatter v3.0 KDA x RSIBench x Humanize Unified CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tasks = sub.add_parser("tasks", help="Discover infra & science task.toml contracts")
    p_tasks.add_argument("--tasks-root", type=Path, default=Path("tasks"))
    p_tasks.set_defaults(func=_cmd_tasks)

    p_sol = sub.add_parser("sol", help="Rank cross-chip workloads by analytical SOL headroom (live from evidence/*.json)")
    p_sol.add_argument("--repo", type=Path, default=Path("."))
    p_sol.add_argument("--chip", default="")
    p_sol.set_defaults(func=_cmd_sol)

    p_reg = sub.add_parser("registry", help="Resolve weight-agnostic Swarm A engine for a Swarm B workload envelope")
    p_reg.add_argument("--chip", required=True)
    p_reg.add_argument("--domain", choices=("infer", "train"), default="infer")
    p_reg.add_argument("--natoms", type=int, required=True)
    p_reg.add_argument("--t-act", type=int, required=True)
    p_reg.set_defaults(func=_cmd_registry)

    p_sub = sub.add_parser("submit", help="Run Stage-0 AST/GRM check and atomically commit an OCI whitebox patch layer")
    p_sub.add_argument("--repo", type=Path, default=Path("."))
    p_sub.add_argument("--domain", choices=("infer", "train"), default="infer")
    p_sub.add_argument("--files", nargs="+", required=True)
    p_sub.add_argument("--whiteout", nargs="*", default=[])
    p_sub.add_argument("--entrypoint", default="")
    p_sub.add_argument("--out", type=Path, required=True)
    p_sub.add_argument("--label", default="candidate")
    p_sub.set_defaults(func=_cmd_submit)

    p_sg = sub.add_parser("science-grade", help="Grade a Swarm-B study against immutable P1..P6 Physics Rubric")
    p_sg.add_argument("--study-id", required=True)
    p_sg.add_argument("--material-class", choices=("solid_electrolyte", "liquid_alloy"), required=True)
    p_sg.add_argument("--evidence", type=Path, required=True)
    p_sg.set_defaults(func=_cmd_science_grade)

    p_roi = sub.add_parser("roi", help="Evaluate Compute-ROI for triggering Swarm A from a ComputeDemandSignal")
    p_roi.add_argument("--opt-seconds", type=float, required=True)
    p_roi.add_argument("--baseline-md-seconds", type=float, required=True)
    p_roi.add_argument("--speedup", type=float, required=True)
    p_roi.set_defaults(func=_cmd_roi)

    p_sk = sub.add_parser("distill-skills", help="Distill AutoSkills SKILL.md files from ObservationGraphStore")
    p_sk.add_argument("--memory-dir", type=Path, default=Path("knowledge/science_memory"))
    p_sk.add_argument("--skills-root", type=Path, default=Path("skills"))
    p_sk.set_defaults(func=_cmd_distill_skills)

    p_aud = sub.add_parser("audit", help="Verify immutable judge digests, tasks, hmz flows, and self-contained engines")
    p_aud.add_argument("--repo", type=Path, default=Path("."))
    p_aud.set_defaults(func=_cmd_audit)

    p_run = sub.add_parser("run-swarms", help="Run live Humanize2 (hmz) Dual-Swarm (Swarm A + Swarm B) campaign on silicon")
    p_run.add_argument("--repo", type=Path, default=Path("."))
    p_run.add_argument("--data-root", type=Path, default=None)
    p_run.add_argument("--chip", choices=("ascend_910", "nvidia_cuda", "mtt_s5000"), required=True)
    p_run.add_argument("--device", required=True, help="e.g. cuda:0 or npu:0")
    p_run.add_argument("--swarm-a-cmd", default="")
    p_run.add_argument("--swarm-a-out", type=Path, default=None)
    p_run.add_argument("--swarm-a-train-cmd", default="")
    p_run.add_argument("--swarm-a-train-out", type=Path, default=None)
    p_run.add_argument("--swarm-b-cmd", default="")
    p_run.add_argument("--swarm-b-out", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.set_defaults(func=_cmd_run_swarms)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
