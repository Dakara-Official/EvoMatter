"""Swarm B Long-Horizon 3-Phase Argyrodite Halide-Doping Study powered by v8_AscendC!

Compares three real Zenodo 18902499 argyrodite stoichiometries (2x2x2 supercells) using the
5,000-step PBEsol-finetuned DPA4C potential (`li6ps5cl_finetuned_5k.pt`) accelerated by
EvoMatter's native Huawei Ascend C engine (`v8_AscendC` + OPT-INF-005 zero-recapture NPUGraph):
  1. Li7PS6     (0 Cl, 448 atoms, sys02) — Cl-free baseline
  2. Li6PS5Cl   (1 Cl, 416 atoms, sys00) — Standard argyrodite superionic conductor
  3. Li5PS4Cl2  (2 Cl, 384 atoms, sys01) — Cl-rich halide-doped argyrodite

At T = 500 K and 600 K, 3 independent velocity seeds x 15 ps production (+ 1.5 ps equil) each
(= 270 ps total real MD!) -> extracts D_Li(T), 95% CI, Nernst-Einstein sigma(T) in mS/cm,
log-log diffusive exponent beta, Van Hove self-correlation G_s(r, 5 ps), and P-S framework MSD!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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


from device_md import DeviceDPA4CMDSimulator
from dpa4c_v8_bench import DPA4CAscendCV8Engine
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_van_hove_self_distribution,
    evaluate_diffusion_convergence,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, load_model_type_map


PHASES = [
    ("Li7PS6",    "li6ps5cl_sys02_n56_seed_2x2x2.npz", 0),
    ("Li6PS5Cl",  "li6ps5cl_sys00_n52_seed_2x2x2.npz", 1),
    ("Li5PS4Cl2", "li6ps5cl_sys01_n48_seed_2x2x2.npz", 2),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="npu:0")
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--so", type=Path, default=resolve_ascendc_so("libdpa4c_v8_ascendc.so"))
    ap.add_argument("--prod-steps", type=int, default=15000)
    ap.add_argument("--equil-steps", type=int, default=1500)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.npu.set_device(dev)

    pretrained = args.root / "models" / "pretrained-dev.pt"
    ft5k = args.root / "runs" / "li6ps5cl_finetuned_5k.pt"
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    ckpt = torch.load(str(ft5k), map_location="cpu", weights_only=False)
    pdict = ckpt.get("params", ckpt)

    t0_all = time.perf_counter()
    results: Dict[str, Dict] = {}

    for phase_name, seed_file, cl_per_fu in PHASES:
        z = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / seed_file, allow_pickle=False)
        syms = [str(x) for x in z["symbols"]]
        coords_np = z["coords"]
        box_np = z["box"]
        nat = len(syms)
        vol_a3 = abs(float(np.linalg.det(box_np)))
        li_mask = np.array([s == "Li" for s in syms], dtype=bool)
        fw_mask = np.array([s in ("P", "S", "Cl") for s in syms], dtype=bool)
        n_li = int(np.sum(li_mask))

        g_tids = [tmap_idx[s] for s in syms]
        uniq = tuple(sorted(set(g_tids)))
        state = DPA4CModelState(str(pretrained), uniq, dev)
        params = {k: pdict[k].to(device=dev, dtype=torch.float32) for k, _ in state.init_param_specs}
        act_map = {g: i for i, g in enumerate(uniq)}
        atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)

        eng = DPA4CAscendCV8Engine(args.so, params, state, atype, dev, blocks=48)
        sim = DeviceDPA4CMDSimulator(
            symbols=syms, box_a=box_np, params=params, state=state,
            atype_act=atype, device=dev, r_skin=7.0, use_graph=True, ascendc_engine=eng,
        )

        phase_temps = {}
        for T in (500.0, 600.0):
            trajs = []
            ms_list = []
            tot_reb = 0
            for sd in (101, 202, 303):
                r_md = sim.run(
                    init_coords_a=coords_np,
                    n_steps=args.prod_steps,
                    equil_steps=args.equil_steps,
                    dt_fs=1.0,
                    temperature_k=T,
                    ensemble="nvt",
                    dump_interval=100,
                    check_skin_interval=20,
                    seed=sd,
                )
                trajs.append(r_md.unwrapped_coords_a)
                ms_list.append(r_md.ms_per_step)
                tot_reb += r_md.n_neighbor_rebuilds

            est_li = aggregate_seeds_diffusion("Li", T, trajs, dt_ps=0.1, species_mask=li_mask)
            est_fw = aggregate_seeds_diffusion("Framework", T, trajs, dt_ps=0.1, species_mask=fw_mask)
            sigma = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, T, n_li, vol_a3)
            vh = compute_van_hove_self_distribution(trajs[0], li_mask, lag_frames=min(50, trajs[0].shape[0] - 1))
            dec = evaluate_diffusion_convergence(est_li, remaining_budget_s=0.0)

            rec = {
                "temperature_k": T,
                "n_seeds": 3,
                "prod_ps_per_seed": args.prod_steps / 1000.0,
                "d_li_cm2_s": est_li.d_cm2_per_s,
                "ci95_low_cm2_s": est_li.ci95_low_cm2_per_s,
                "ci95_high_cm2_s": est_li.ci95_high_cm2_per_s,
                "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
                "sigma_ne_ms_per_cm": round(sigma, 2),
                "beta_diffusive": round(est_li.log_log_slope_beta, 3),
                "max_li_msd_a2": round(est_li.max_msd_a2, 3),
                "max_fw_msd_a2": round(est_fw.max_msd_a2, 3),
                "van_hove_5ps": vh,
                "mean_ms_per_step": round(float(np.mean(ms_list)), 4),
                "total_rebuilds": tot_reb,
                "graph_captures": sim.n_graph_captures,
                "converged": dec.converged,
            }
            phase_temps[f"{int(T)}K"] = rec
            print(
                f"[HalideDoping v8 {phase_name} {int(T)}K 15psx3] "
                f"D_Li={est_li.d_cm2_per_s:.3e} (CI95={est_li.rel_ci_pct:.1f}%), "
                f"sigma={sigma:.1f} mS/cm, Li_MSD={est_li.max_msd_a2:.2f} A^2, "
                f"FW_MSD={est_fw.max_msd_a2:.2f} A^2, beta={est_li.log_log_slope_beta:.2f}, "
                f"hops>2.5A={vh['frac_gt_2p5a']*100:.1f}%, {rec['mean_ms_per_step']:.2f} ms/step (cap={sim.n_graph_captures})"
            )

        results[phase_name] = {
            "phase": phase_name,
            "cl_per_formula_unit": cl_per_fu,
            "natoms": nat,
            "n_li": n_li,
            "cell_volume_a3": round(vol_a3, 2),
            "temperatures": phase_temps,
        }

    # Compute doping enhancement ratios vs Cl-free Li7PS6
    ratios = {}
    for tkey in ("500K", "600K"):
        base_d = results["Li7PS6"]["temperatures"][tkey]["d_li_cm2_s"]
        base_s = results["Li7PS6"]["temperatures"][tkey]["sigma_ne_ms_per_cm"]
        ratios[tkey] = {
            ph: {
                "d_ratio_vs_Li7PS6": round(results[ph]["temperatures"][tkey]["d_li_cm2_s"] / max(1e-12, base_d), 3),
                "sigma_ratio_vs_Li7PS6": round(results[ph]["temperatures"][tkey]["sigma_ne_ms_per_cm"] / max(1e-12, base_s), 3),
            }
            for ph, _, _ in PHASES
        }

    out = {
        "engine": "v8_AscendC_NPUGraph",
        "checkpoint": "li6ps5cl_finetuned_5k.pt",
        "total_simulated_ps": 3 * 2 * 3 * (args.prod_steps + args.equil_steps) / 1000.0,
        "wall_time_s": round(time.perf_counter() - t0_all, 2),
        "phases": results,
        "doping_enhancement_ratios": ratios,
    }
    out_p = args.root / "runs" / "argyrodite_halide_doping_v8_long.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} in {out['wall_time_s']}s")


if __name__ == "__main__":
    main()
