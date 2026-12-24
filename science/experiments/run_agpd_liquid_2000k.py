"""Liquid AgPd Alloy Composition Study at 2000 K (cleanly above Ag-Pd liquidus 1235-1828 K)
using OPT-INF-005 Fixed-Capacity Zero-Recapture NPUGraph + v5 Merged-Scatter on Ascend npu:1.
"""

from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import torch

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


from device_md import DeviceDPA4CMDSimulator, compute_rdf_from_trajectory
from md_metrics import aggregate_seeds_diffusion, compute_msd_single_seed
from model import DPA4CModelState, load_model_type_map
from run_swarm_b_science import export_compact_trajectory
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


def main() -> None:
    dev = torch.device("npu:1")
    torch.npu.set_device(dev)
    root = resolve_evomatter_root()
    tmap = load_model_type_map(str(root / "models" / "pretrained-dev.pt"))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    lines = (root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat = int(lines[0].strip())
    box0 = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    # Slightly expand box by 4% for liquid thermal expansion at 2000 K
    box_liq = box0 * 1.04
    coords0 = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat]], dtype=np.float64) * 1.04

    uniq = tuple(sorted([tmap_idx["Ag"], tmap_idx["Pd"]]))
    state = DPA4CModelState(str(root / "models" / "pretrained-dev.pt"), uniq, dev)
    params = {name: t.detach().clone().to(device=dev, dtype=torch.float32) for name, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}

    rng_comp = np.random.default_rng(2027)
    results = []
    for ag_pct in (25, 50, 75):
        n_ag = int(round(nat * ag_pct / 100.0))
        perm = rng_comp.permutation(nat)
        syms = ["Pd"] * nat
        for idx in perm[:n_ag]:
            syms[int(idx)] = "Ag"
        atype = torch.tensor([act_map[tmap_idx[s]] for s in syms], dtype=torch.long, device=dev)
        ag_mask = np.array([s == "Ag" for s in syms], dtype=bool)
        pd_mask = ~ag_mask

        sim = DeviceDPA4CMDSimulator(
            symbols=syms, box_a=box_liq, params=params, state=state, atype_act=atype,
            device=dev, force_fn=forward_ef_analytic_v5_fused_scatter, use_graph=True, r_skin=7.2,
        )
        dt_fs = 2.0
        n_steps = 1500  # 3.0 ps x 3 seeds = 9 ps
        dump_iv = 30
        trajs = []
        last_res = None
        for sd in (11, 22, 33):
            rr = sim.run(
                init_coords_a=coords0, n_steps=n_steps, dt_fs=dt_fs, temperature_k=2000.0,
                ensemble="nvt", dump_interval=dump_iv, seed=sd, equil_steps=400, check_skin_interval=20,
            )
            trajs.append(rr.unwrapped_coords_a)
            last_res = rr
        dt_dump_ps = dump_iv * dt_fs / 1000.0
        est_ag = aggregate_seeds_diffusion("Ag", 2000.0, trajs, dt_ps=dt_dump_ps, species_mask=ag_mask)
        est_pd = aggregate_seeds_diffusion("Pd", 2000.0, trajs, dt_ps=dt_dump_ps, species_mask=pd_mask)

        r_grid, g_ag_ag = compute_rdf_from_trajectory(last_res.unwrapped_coords_a, box_liq, syms, ("Ag", "Ag"))
        _, g_ag_pd = compute_rdf_from_trajectory(last_res.unwrapped_coords_a, box_liq, syms, ("Ag", "Pd"))
        _, g_pd_pd = compute_rdf_from_trajectory(last_res.unwrapped_coords_a, box_liq, syms, ("Pd", "Pd"))

        _, msd_ag = compute_msd_single_seed(last_res.unwrapped_coords_a, dt_ps=dt_dump_ps, species_mask=ag_mask)
        _, msd_pd = compute_msd_single_seed(last_res.unwrapped_coords_a, dt_ps=dt_dump_ps, species_mask=pd_mask)
        export_compact_trajectory(
            root / "runs" / f"traj_agpd_{ag_pct}pct.json",
            syms, box_liq, last_res.times_ps, last_res.unwrapped_coords_a, last_res.temperatures_k,
            {"Ag": msd_ag.tolist(), "Pd": msd_pd.tolist()},
            max_frames=45, highlight_species="Ag",
        )
        rec = {
            "ag_pct": ag_pct,
            "pd_pct": 100 - ag_pct,
            "natoms": nat,
            "temperature_k": 2000.0,
            "n_seeds": 3,
            "ps_per_seed": round(est_ag.total_ps_per_seed, 3),
            "ms_per_step": round(last_res.ms_per_step, 3),
            "n_npugraph_captures": sim.n_graph_captures,
            "d_ag_cm2_s": est_ag.d_cm2_per_s,
            "d_ag_rel_ci_pct": round(est_ag.rel_ci_pct, 2),
            "d_pd_cm2_s": est_pd.d_cm2_per_s,
            "d_pd_rel_ci_pct": round(est_pd.rel_ci_pct, 2),
            "rdf_r_a": np.round(r_grid, 3).tolist(),
            "rdf_ag_ag": np.round(g_ag_ag, 3).tolist(),
            "rdf_ag_pd": np.round(g_ag_pd, 3).tolist(),
            "rdf_pd_pd": np.round(g_pd_pd, 3).tolist(),
        }
        results.append(rec)
        print(f"[Liquid AgPd {ag_pct}% Ag @ 2000K] D_Ag={est_ag.d_cm2_per_s:.3e} (CI={est_ag.rel_ci_pct:.1f}%), D_Pd={est_pd.d_cm2_per_s:.3e}, {last_res.ms_per_step:.2f} ms/step, graph_captures={sim.n_graph_captures}")

    out = {"material": "Liquid AgPd Alloy", "temperature_k": 2000.0, "compositions": results}
    (root / "runs" / "agpd_liquid_2000K.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[SAVED] agpd_liquid_2000K.json")


if __name__ == "__main__":
    main()
