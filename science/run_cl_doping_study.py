"""Bonus Swarm-B Chemistry Discovery on Ascend npu:0:
Halide-Doping Effect in Argyrodite Solid Electrolytes (Li7PS6 vs Li6PS5Cl vs Li5PS4Cl2 at 600 K).

Uses the real PBEsol-finetuned DPA4C checkpoint saved by Swarm B (`li6ps5cl_finetuned_params.pt`)
to test whether Cl substitution + Li vacancy formation enhances Li+ self-diffusion across
the three real argyrodite chemistries present in Zenodo 18902499.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from device_md import DeviceDPA4CMDSimulator
from md_metrics import aggregate_seeds_diffusion
from model import DPA4CModelState, load_model_type_map


def main() -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    root = Path("/workspace/evomatter")
    pretrained = root / "models" / "pretrained-dev.pt"
    ft_ckpt = torch.load(root / "runs" / "li6ps5cl_finetuned_params.pt", map_location="cpu", weights_only=False)
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    uniq = tuple(int(x) for x in ft_ckpt["unique_type_ids"])
    state = DPA4CModelState(str(pretrained), uniq, dev)
    state.out_bias_act = ft_ckpt["out_bias_act"].to(torch.float64)
    params = {k: v.to(device=dev, dtype=torch.float32) for k, v in ft_ckpt["params"].items()}
    act_map = {g: i for i, g in enumerate(uniq)}

    dp_root = root / "data" / "li6ps5cl" / "deepmd_pbesol"
    phases = [
        ("Li7PS6 (Cl=0)", "li6ps5cl_sys02_n56_seed_2x2x2.npz"),
        ("Li6PS5Cl (Cl=1)", "li6ps5cl_sys00_n52_seed_2x2x2.npz"),
        ("Li5PS4Cl2 (Cl=2)", "li6ps5cl_sys01_n48_seed_2x2x2.npz"),
    ]
    results = []
    for label, fname in phases:
        p = dp_root / fname
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        syms = [str(x) for x in z["symbols"]]
        coords0, box0 = z["coords"], z["box"]
        atype = torch.tensor([act_map[tmap_idx[s]] for s in syms], dtype=torch.long, device=dev)
        li_mask = np.array([s == "Li" for s in syms], dtype=bool)
        fw_mask = ~li_mask

        sim = DeviceDPA4CMDSimulator(symbols=syms, box_a=box0, params=params, state=state, atype_act=atype, device=dev, use_graph=True)
        trajs = []
        last_r = None
        for sd in (101, 202, 303):
            rr = sim.run(init_coords_a=coords0, n_steps=2000, dt_fs=1.5, temperature_k=600.0, ensemble="nvt", dump_interval=40, seed=sd, equil_steps=300)
            trajs.append(rr.unwrapped_coords_a)
            last_r = rr
        est_li = aggregate_seeds_diffusion("Li", 600.0, trajs, dt_ps=(40 * 1.5 / 1000.0), species_mask=li_mask)
        est_fw = aggregate_seeds_diffusion("Framework", 600.0, trajs, dt_ps=(40 * 1.5 / 1000.0), species_mask=fw_mask)
        rec = {
            "phase": label,
            "natoms": len(syms),
            "n_li": int(np.sum(li_mask)),
            "temperature_k": 600.0,
            "n_seeds": 3,
            "ps_per_seed": round(est_li.total_ps_per_seed, 3),
            "d_li_cm2_s": est_li.d_cm2_per_s,
            "rel_ci_pct": round(est_li.rel_ci_pct, 2),
            "max_msd_li_a2": round(est_li.max_msd_a2, 4),
            "max_msd_framework_a2": round(est_fw.max_msd_a2, 4),
            "ms_per_step": round(last_r.ms_per_step, 3),
        }
        results.append(rec)
        print(f"[Argyrodite Cl-Doping 600K] {label}: D_Li={est_li.d_cm2_per_s:.3e} cm^2/s (CI={est_li.rel_ci_pct:.1f}%), Li_MSD={est_li.max_msd_a2:.2f} A^2")

    out = {"temperature_k": 600.0, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "phases": results}
    out_p = root / "runs" / "argyrodite_cl_doping_600K.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
