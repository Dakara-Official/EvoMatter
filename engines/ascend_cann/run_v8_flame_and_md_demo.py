"""Real CANN torch_npu.profiler Operator Flame-Chart (v5 vs v8_AscendC),
v8_AscendC NVE Conservation Audit, and 20-Second Same-Budget Confidence Demo (v0 vs v5 vs v8_AscendC).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch_npu

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
try:
    from engines.common.paths import bootstrap_evomatter_paths, resolve_ascendc_so, resolve_evomatter_root
    bootstrap_evomatter_paths(_HERE)
except ImportError:
    def resolve_evomatter_root(explicit=None):
        return Path(explicit).resolve() if explicit else Path(os.environ.get("EVOMATTER_ROOT", str(_HERE.parent))).resolve()
    def resolve_ascendc_so(so_name, root=None):
        r = resolve_evomatter_root(root)
        for c in (r / "engines" / "ascend_cann" / "build" / so_name, r / "ascendc_lab" / so_name):
            if c.is_file():
                return c
        return r / "ascendc_lab" / so_name


from device_md import DeviceDPA4CMDSimulator, dev_sync
from dpa4c_analytic_engine import build_periodic_verlet_neighbors_device, forward_ef_analytic_edges
from dpa4c_v8_bench import DPA4CAscendCV8Engine
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_van_hove_self_distribution,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, load_model_type_map
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


def profile_npu_kernels(run_fn, dev: torch.device, trace_dir: Path, n_steps: int = 8) -> Dict:
    """Capture real Ascend CANN kernel_details.csv using torch_npu.profiler."""
    if trace_dir.exists():
        shutil.rmtree(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)

    # Warmup
    for _ in range(5):
        run_fn()
    dev_sync(dev)

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(wait=1, warmup=2, active=n_steps, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
        record_shapes=False,
        experimental_config=exp_cfg,
    ) as prof:
        for _ in range(1 + 2 + n_steps):
            run_fn()
            dev_sync(dev)
            prof.step()

    csv_files = list(trace_dir.rglob("kernel_details.csv"))
    if not csv_files:
        return {"error": "kernel_details.csv not found", "total_kernels_per_step": 0, "top_ops": []}

    op_us = defaultdict(float)
    op_cnt = defaultdict(int)
    op_type = {}
    total_rows = 0
    total_us = 0.0
    with csv_files[0].open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Name") or row.get("Op Name") or "unknown").strip()
            dur_s = row.get("Duration(us)") or row.get("Duration") or "0"
            try:
                dur = float(dur_s)
            except Exception:
                dur = 0.0
            otype = (row.get("Type") or row.get("Task Type") or "AI_VECTOR_CORE").strip()
            op_us[name] += dur
            op_cnt[name] += 1
            op_type[name] = otype
            total_rows += 1
            total_us += dur

    ranked = sorted(op_us.items(), key=lambda kv: kv[1], reverse=True)
    top_ops = []
    for nm, us in ranked[:15]:
        top_ops.append({
            "name": nm,
            "type": op_type[nm],
            "calls_per_step": round(op_cnt[nm] / float(n_steps), 2),
            "us_per_step": round(us / float(n_steps), 2),
            "pct_time": round(us / max(1e-9, total_us) * 100.0, 2),
        })

    return {
        "n_profiled_steps": n_steps,
        "total_kernel_launches_per_step": round(total_rows / float(n_steps), 1),
        "unique_kernel_types": len(op_us),
        "total_npu_kernel_us_per_step": round(total_us / float(n_steps), 2),
        "top_ops": top_ops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="npu:0")
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--so", type=Path, default=resolve_ascendc_so("libdpa4c_v8_ascendc.so"))
    ap.add_argument("--budget-s", type=float, default=20.0)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.npu.set_device(dev)

    pretrained = args.root / "models" / "pretrained-dev.pt"
    ft5k = args.root / "runs" / "li6ps5cl_finetuned_5k.pt"
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    z = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms = [str(x) for x in z["symbols"]]
    coords_np = z["coords"]
    box_np = z["box"]
    nat = len(syms)
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)

    # Load 5k finetuned weights if present (fallback to pretrained)
    if ft5k.exists():
        ckpt = torch.load(str(ft5k), map_location="cpu", weights_only=False)
        pdict = ckpt.get("params", ckpt) if isinstance(ckpt, dict) else ckpt
        params = {k: pdict[k].to(device=dev, dtype=torch.float32) for k, _ in state.init_param_specs}
        ckpt_used = "li6ps5cl_finetuned_5k.pt"
    else:
        params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
        ckpt_used = "pretrained-dev.pt"

    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)
    src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
    pid63 = atype[dst63] * state.t_act + atype[src63]
    mask63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)

    # ===== 1. REAL OPERATOR FLAME-CHART: v5 (PyTorch Eager/ACLNN) vs v8_AscendC (2 Native Kernels) =====
    eng_v8 = DPA4CAscendCV8Engine(args.so, params, state, atype, dev, blocks=48)
    eng_v8.update_neighbors_from_edges(src63, dst63, sh63)

    def _run_v5_eager():
        with torch.no_grad():
            vv = torch.index_select(coords0, 0, src63) + sh63 - torch.index_select(coords0, 0, dst63)
            forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, params, state, B=1, nat=nat, eflag=False)

    def _run_v8_eager():
        eng_v8.launch(coords0, eflag=False)

    print("[FLAME] Profiling v5 PyTorch ACLNN vs v8_AscendC on Li6PS5Cl_416...")
    flame_v5 = profile_npu_kernels(_run_v5_eager, dev, args.root / "runs" / "_prof_v5", n_steps=6)
    flame_v8 = profile_npu_kernels(_run_v8_eager, dev, args.root / "runs" / "_prof_v8", n_steps=10)
    print("[FLAME v5]", json.dumps({"launches_per_step": flame_v5["total_kernel_launches_per_step"], "us_per_step": flame_v5["total_npu_kernel_us_per_step"], "top3": flame_v5["top_ops"][:3]}))
    print("[FLAME v8]", json.dumps({"launches_per_step": flame_v8["total_kernel_launches_per_step"], "us_per_step": flame_v8["total_npu_kernel_us_per_step"], "top3": flame_v8["top_ops"][:3]}))

    # ===== 2. REAL v8_AscendC NVE ENERGY CONSERVATION AUDIT (1,000 steps = 1.0 ps) =====
    sim_nve = DeviceDPA4CMDSimulator(
        symbols=syms, box_a=box_np, params=params, state=state,
        atype_act=atype, device=dev, r_skin=7.0, use_graph=True, ascendc_engine=eng_v8,
    )
    res_nve = sim_nve.run(
        init_coords_a=coords_np, n_steps=1000, dt_fs=1.0, temperature_k=300.0,
        ensemble="nve", dump_interval=25, check_skin_interval=20, seed=42,
    )
    nve_audit = {
        "material": "Li6PS5Cl_416",
        "checkpoint": ckpt_used,
        "engine": "v8_AscendC_NPUGraph",
        "n_steps": 1000,
        "dt_fs": 1.0,
        "ms_per_step_e2e_md": round(res_nve.ms_per_step, 4),
        "speedup_vs_nexus001_lammps_72p7ms": round(72.7 / res_nve.ms_per_step, 2),
        "nve_drift_ev_per_atom_per_ps": round(res_nve.nve_drift_ev_per_atom_per_ps, 8),
        "n_neighbor_rebuilds": res_nve.n_neighbor_rebuilds,
        "n_graph_captures": sim_nve.n_graph_captures,
        "passed": bool(res_nve.nve_drift_ev_per_atom_per_ps < 1e-3),
    }
    print("[v8_AscendC NVE AUDIT]", json.dumps(nve_audit))

    # ===== 3. 20-SECOND SAME-BUDGET SCIENTIFIC CONFIDENCE DEMO: v8_AscendC (3 seeds x ~4.5-6 ps inside 20s!) =====
    li_mask = np.array([s == "Li" for s in syms], dtype=bool)
    vol_a3 = abs(float(np.linalg.det(box_np)))
    n_li = int(np.sum(li_mask))

    # Calibrate steps per seed to fit strictly inside budget_s (20.0 s) across 3 independent seeds!
    # Quick 200-step probe at 600K
    sim_cal = DeviceDPA4CMDSimulator(
        symbols=syms, box_a=box_np, params=params, state=state,
        atype_act=atype, device=dev, r_skin=7.0, use_graph=True, ascendc_engine=eng_v8,
    )
    _ = sim_cal.run(init_coords_a=coords_np, n_steps=200, dt_fs=1.0, temperature_k=600.0, ensemble="nvt", dump_interval=50, check_skin_interval=20, seed=99)
    ms_est = max(1.0, sim_cal.run(init_coords_a=coords_np, n_steps=400, dt_fs=1.0, temperature_k=600.0, ensemble="nvt", dump_interval=50, check_skin_interval=20, seed=98).ms_per_step)
    # 3 seeds total within 19.3 s (leaving safety margin under 20.0 s!)
    steps_per_seed = int(max(3000, min(12000, (args.budget_s - 0.8) * 1000.0 / (3.0 * ms_est))))
    steps_per_seed = (steps_per_seed // 100) * 100

    # Reuse single engine & simulator across 3 seeds (OPT-INF-005 zero-recapture!)
    sim_demo = DeviceDPA4CMDSimulator(
        symbols=syms, box_a=box_np, params=params, state=state,
        atype_act=atype, device=dev, r_skin=7.0, use_graph=True, ascendc_engine=eng_v8,
    )
    # Pre-warm graph capture before the 20s production timer (same protocol as v5 demo)
    _ = sim_demo.run(init_coords_a=coords_np, n_steps=50, dt_fs=1.0, temperature_k=600.0, ensemble="nvt", dump_interval=50, check_skin_interval=20, seed=0)
    captures_before = sim_demo.n_graph_captures

    trajs = []
    tot_rebuilds = 0
    t_demo0 = time.perf_counter()
    for sd in (101, 202, 303):
        r_md = sim_demo.run(
            init_coords_a=coords_np, n_steps=steps_per_seed, dt_fs=1.0, temperature_k=600.0,
            ensemble="nvt", dump_interval=50, check_skin_interval=20, seed=sd,
        )
        trajs.append(r_md.unwrapped_coords_a)
        tot_rebuilds += r_md.n_neighbor_rebuilds
    wall_demo = time.perf_counter() - t_demo0

    est = aggregate_seeds_diffusion("Li", 600.0, trajs, dt_ps=0.05, species_mask=li_mask)
    sigma_ms_cm = nernst_einstein_conductivity_ms_per_cm(est.d_cm2_per_s, 600.0, n_li, vol_a3)
    vh = compute_van_hove_self_distribution(trajs[0], li_mask, lag_frames=min(80, trajs[0].shape[0] - 1))

    demo_v8 = {
        "engine": "v8_AscendC_NPUGraph_OPT_INF_005",
        "checkpoint": ckpt_used,
        "budget_s": args.budget_s,
        "wall_time_s": round(wall_demo, 3),
        "n_seeds": 3,
        "steps_per_seed": steps_per_seed,
        "ps_per_seed": round(steps_per_seed / 1000.0, 3),
        "total_simulated_ps": round(3 * steps_per_seed / 1000.0, 3),
        "effective_ms_per_step": round(wall_demo * 1000.0 / (3 * steps_per_seed), 4),
        "total_neighbor_rebuilds": tot_rebuilds,
        "graph_captures_during_demo": sim_demo.n_graph_captures - captures_before,
        "total_graph_captures": sim_demo.n_graph_captures,
        "d_li_cm2_s": est.d_cm2_per_s,
        "ci95_low_cm2_s": est.ci95_low_cm2_per_s,
        "ci95_high_cm2_s": est.ci95_high_cm2_per_s,
        "rel_ci95_pct": round(est.rel_ci_pct, 2),
        "beta_diffusive": round(est.log_log_slope_beta, 3),
        "max_li_msd_a2": round(est.max_msd_a2, 3),
        "sigma_ne_ms_per_cm": round(sigma_ms_cm, 2),
        "van_hove_frac_gt_2p5a": vh["frac_gt_2p5a"],
    }
    print("[v8_AscendC 20s SAME-BUDGET DEMO]", json.dumps(demo_v8))

    out = {
        "hardware": f"ascend_{torch.npu.get_device_name(0)}",
        "flame_v5_aclnn": flame_v5,
        "flame_v8_ascendc": flame_v8,
        "nve_audit_v8": nve_audit,
        "same_budget_20s_v8": demo_v8,
    }
    out_p = args.root / "runs" / "swarm_a_v8_flame_and_md_demo.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
