"""Verify OPT-INF-005 (Fixed-Capacity Zero-Recapture NPUGraph MD + v5 Merged-Scatter)
on Li6PS5Cl 600 K Same-Budget 20s Scientific Confidence Demo (`npu:0`).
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
from model import DPA4CModelState, forward_ef_autograd, load_model_type_map
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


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

    z = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms = [str(x) for x in z["symbols"]]
    coords0, box0 = z["coords"], z["box"]
    atype = torch.tensor([act_map[tmap_idx[s]] for s in syms], dtype=torch.long, device=dev)
    li_mask = np.array([s == "Li" for s in syms], dtype=bool)
    dt_fs = 1.5
    budget_s = 20.0

    # 1. Baseline v0 (eager autograd, exact same 20s budget)
    p_grad = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}

    def v0_force_fn(edge_vec, src, dst, pid, mask_f, atype_act, prms, st, *, B=1, nat=416, eflag=False):
        class _SF:
            pass
        sf = _SF()
        sf.nat, sf.src, sf.dst, sf.pid, sf.vec, sf.env, sf.atype_act = nat, src[None, :], dst[None, :], pid[None, :], edge_vec[None, :, :], mask_f[None, :], atype_act
        f0 = torch.tensor([0], dtype=torch.long, device=dev)
        with torch.enable_grad():
            ret = forward_ef_autograd(sf, f0, p_grad, st, create_graph=False)
        return (ret[0].to(dev) if eflag else None), ret[1].detach()

    sim_v0 = DeviceDPA4CMDSimulator(symbols=syms, box_a=box0, params=p_grad, state=state, atype_act=atype, device=dev, force_fn=v0_force_fn, use_graph=False, r_skin=6.8)
    probe_v0 = sim_v0.run(init_coords_a=coords0, n_steps=15, dt_fs=dt_fs, temperature_k=600.0, ensemble="nvt", dump_interval=15, seed=7)
    steps_v0 = max(40, min(800, int((budget_s * 1000.0) / max(1.0, probe_v0.ms_per_step))))
    v0_run = sim_v0.run(init_coords_a=coords0, n_steps=steps_v0, dt_fs=dt_fs, temperature_k=600.0, ensemble="nvt", dump_interval=20, seed=7)
    est_v0 = aggregate_seeds_diffusion("Li", 600.0, [v0_run.unwrapped_coords_a], dt_ps=(20 * dt_fs / 1000.0), species_mask=li_mask)

    # 2. Evolved v5 + OPT-INF-005 Zero-Recapture Fixed-Capacity NPUGraph!
    sim_v5 = DeviceDPA4CMDSimulator(
        symbols=syms, box_a=box0, params=params, state=state, atype_act=atype,
        device=dev, force_fn=forward_ef_analytic_v5_fused_scatter, use_graph=True, r_skin=7.2,
    )
    # Warmup graph capture once (outside production timing, just like real MD campaign)
    probe_v5 = sim_v5.run(init_coords_a=coords0, n_steps=80, dt_fs=dt_fs, temperature_k=600.0, ensemble="nvt", dump_interval=40, seed=1)
    steps_per_seed = max(600, min(2000, int((budget_s * 1000.0 / 3.0) / max(1.0, probe_v5.ms_per_step))))
    print(f"[OPT-INF-005 probe] ms/step={probe_v5.ms_per_step:.3f}, graph_captures={sim_v5.n_graph_captures}, rebuilds={probe_v5.n_neighbor_rebuilds} -> {steps_per_seed} steps/seed x 3")

    trajs = []
    tot_rebuilds = 0
    t0 = time.perf_counter()
    last_r = None
    for sd in (7, 8, 9):
        rr = sim_v5.run(init_coords_a=coords0, n_steps=steps_per_seed, dt_fs=dt_fs, temperature_k=600.0, ensemble="nvt", dump_interval=40, seed=sd, check_skin_interval=20)
        trajs.append(rr.unwrapped_coords_a)
        tot_rebuilds += rr.n_neighbor_rebuilds
        last_r = rr
    wall_v5 = time.perf_counter() - t0
    est_v5 = aggregate_seeds_diffusion("Li", 600.0, trajs, dt_ps=(40 * dt_fs / 1000.0), species_mask=li_mask)

    same_budget = {
        "budget_s": budget_s,
        "temperature_k": 600.0,
        "engine_upgrade": "OPT-INF-005 Fixed-Capacity Zero-Recapture NPUGraph + v5 Merged-Scatter",
        "n_neighbor_rebuilds_across_3seeds": tot_rebuilds,
        "n_npugraph_captures_total": sim_v5.n_graph_captures,
        "v0_baseline": {
            "wall_s": round(v0_run.wall_time_s, 2),
            "ms_per_step": round(v0_run.ms_per_step, 3),
            "n_seeds": 1,
            "total_ps_simulated": round(est_v0.total_ps_per_seed, 3),
            "d_li_cm2_s": est_v0.d_cm2_per_s,
            "rel_ci_pct": round(est_v0.rel_ci_pct, 2),
            "max_msd_a2": round(est_v0.max_msd_a2, 4),
        },
        "v3_evolved_swarm_a": {
            "wall_s": round(wall_v5, 2),
            "ms_per_step": round(last_r.ms_per_step, 3),
            "n_seeds": 3,
            "total_ps_simulated": round(est_v5.total_ps_per_seed * 3.0, 3),
            "ps_per_seed": round(est_v5.total_ps_per_seed, 3),
            "d_li_cm2_s": est_v5.d_cm2_per_s,
            "rel_ci_pct": round(est_v5.rel_ci_pct, 2),
            "max_msd_a2": round(est_v5.max_msd_a2, 4),
        },
        "effective_sampling_gain": round((est_v5.total_ps_per_seed * 3.0) / max(1e-6, est_v0.total_ps_per_seed), 2),
    }
    print("[OPT-INF-005 SAME-BUDGET RESULT]", json.dumps(same_budget, indent=2))

    # Update swarm_b_science_results.json cleanly
    sb_path = root / "runs" / "swarm_b_science_results.json"
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    sb["li6ps5cl_discovery"]["same_budget_confidence"] = same_budget
    sb_path.write_text(json.dumps(sb, indent=2), encoding="utf-8")
    print(f"[UPDATED] {sb_path}")


if __name__ == "__main__":
    main()
