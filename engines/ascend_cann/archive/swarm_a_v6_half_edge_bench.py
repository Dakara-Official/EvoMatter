"""Swarm A v6 (OPT-INF-006 Half-Edge Shared-Radial) Verification, 4-Leg ABBA & torch_npu.profiler Flame-Chase."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from dpa4c_analytic_engine import (
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from dpa4c_v6_half_edge import (
    build_periodic_half_edge_neighbors,
    forward_ef_analytic_v6_half_edge,
)
from model import DPA4CModelState, forward_ef_autograd, load_model_type_map
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


def dev_sync(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.synchronize(dev)
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)


def abba(fn_a, fn_b, dev, warmup=8, iters=100):
    for _ in range(warmup):
        fn_a()
        fn_b()
    dev_sync(dev)

    def _run(fn):
        dev_sync(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        dev_sync(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    a1, b1, b2, a2 = _run(fn_a), _run(fn_b), _run(fn_b), _run(fn_a)
    a_gm, b_gm = math.sqrt(a1 * a2), math.sqrt(b1 * b2)
    return {
        "baseline_gm_ms": round(a_gm, 4),
        "candidate_gm_ms": round(b_gm, 4),
        "speedup": round(a_gm / b_gm, 4),
        "speedup_vs_nexus001_lammps_72p7ms": round(72.7 / b_gm, 2),
        "baseline_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "candidate_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def profile_npu_ops(fn_eager, dev: torch.device, label: str):
    """Humanize2 Flame-Chase: capture real per-operator NPU latency breakdown via torch_npu.profiler."""
    ops = []
    try:
        import torch_npu
        for _ in range(3):
            fn_eager()
        dev_sync(dev)
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=False,
        ) as prof:
            for _ in range(5):
                fn_eager()
            dev_sync(dev)
        avgs = prof.key_averages()
        total_dev_us = sum(max(0.0, float(getattr(e, "self_device_time_total", 0.0) or getattr(e, "self_npu_time_total", 0.0) or 0.0)) for e in avgs)
        total_cpu_us = sum(max(0.0, float(getattr(e, "self_cpu_time_total", 0.0) or 0.0)) for e in avgs)
        ranked = sorted(
            avgs,
            key=lambda e: max(
                float(getattr(e, "self_device_time_total", 0.0) or 0.0),
                float(getattr(e, "self_npu_time_total", 0.0) or 0.0),
                float(getattr(e, "self_cpu_time_total", 0.0) or 0.0),
            ),
            reverse=True,
        )[:12]
        for e in ranked:
            dev_us = float(getattr(e, "self_device_time_total", 0.0) or getattr(e, "self_npu_time_total", 0.0) or 0.0) / 5.0
            cpu_us = float(getattr(e, "self_cpu_time_total", 0.0) or 0.0) / 5.0
            ops.append({
                "op": str(e.key),
                "calls_per_step": round(e.count / 5.0, 1),
                "npu_us_per_step": round(dev_us, 1),
                "cpu_us_per_step": round(cpu_us, 1),
                "npu_pct": round((dev_us * 5.0 / total_dev_us * 100.0) if total_dev_us > 0 else 0.0, 1),
            })
        print(f"[FLAME-CHASE {label}] top3=", json.dumps(ops[:3]))
    except Exception as ex:
        print(f"[warn] profiler {label}: {type(ex).__name__}: {ex}")
    return ops


def bench_v6(name: str, syms, coords_np, box_np, pretrained: Path, tmap, dev: torch.device):
    nat = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    p_grad = {k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev)
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)

    # Full-edge 6.8 A oracle & 6.35 A v5 baseline
    src68, dst68, sh68 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.8)
    pid68 = atype[dst68] * state.t_act + atype[src68]
    mask68 = torch.ones((src68.shape[0],), dtype=torch.float32, device=dev)
    v68 = torch.index_select(coords0, 0, src68) + sh68 - torch.index_select(coords0, 0, dst68)

    src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
    pid63 = atype[dst63] * state.t_act + atype[src63]
    mask63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)

    # Half-edge 6.35 A (EXACTLY half of src63!)
    na, nb, sh_h = build_periodic_half_edge_neighbors(coords0, box_t, r_skin=6.35)
    pid_ab = atype[na] * state.t_act + atype[nb]
    pid_ba = atype[nb] * state.t_act + atype[na]
    mask_h = torch.ones((na.shape[0],), dtype=torch.float32, device=dev)
    assert na.shape[0] * 2 == src63.shape[0], f"Half-edge count mismatch: 2*{na.shape[0]} != {src63.shape[0]}"

    # Strict Gate-5 exact parity vs Full-Edge 6.8 A oracle (both E and F + Newton's 3rd Law net force!)
    with torch.no_grad():
        E_ref, F_ref = forward_ef_analytic_edges(v68, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=True)
        vh = torch.index_select(coords0, 0, nb) + sh_h - torch.index_select(coords0, 0, na)
        E_v6, F_v6 = forward_ef_analytic_v6_half_edge(vh, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=True)
        e_err = float((E_v6 - E_ref).abs().max().item()) / float(nat)
        f_err = float((F_v6 - F_ref).abs().max().item())
        f_rmse = float(torch.sqrt(torch.mean((F_v6 - F_ref) ** 2)).item())
        net_force = float(F_v6.sum(dim=1).abs().max().item())
        print(f"[v6 PARITY {name}] E_half={na.shape[0]} (vs E_full={src63.shape[0]}), max|dE|={e_err:.2e}, max|dF|={f_err:.2e}, F_rmse={f_rmse:.2e}, |sum F|={net_force:.2e}")
        assert e_err < 1e-5 and f_err < 5e-5, f"v6 parity failed: e={e_err}, f={f_err}"

    # Capture v5 NPUGraph AND v6 Half-Edge NPUGraph on same device!
    stream5 = torch.npu.Stream(device=dev)
    sc5 = coords0.clone()
    g5 = torch.npu.NPUGraph()
    with torch.no_grad():
        with torch.npu.stream(stream5):
            for _ in range(3):
                vv = torch.index_select(sc5, 0, src63) + sh63 - torch.index_select(sc5, 0, dst63)
                forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)
        with torch.npu.graph(g5, stream=stream5):
            vv = torch.index_select(sc5, 0, src63) + sh63 - torch.index_select(sc5, 0, dst63)
            _, F_g5 = forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
    dev_sync(dev)

    stream6 = torch.npu.Stream(device=dev)
    sc6 = coords0.clone()
    g6 = torch.npu.NPUGraph()
    with torch.no_grad():
        with torch.npu.stream(stream6):
            for _ in range(3):
                vv = torch.index_select(sc6, 0, nb) + sh_h - torch.index_select(sc6, 0, na)
                forward_ef_analytic_v6_half_edge(vv, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)
        with torch.npu.graph(g6, stream=stream6):
            vv = torch.index_select(sc6, 0, nb) + sh_h - torch.index_select(sc6, 0, na)
            _, F_g6 = forward_ef_analytic_v6_half_edge(vv, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=False)
    dev_sync(dev)

    # Gate 3: Fresh-Tensor Replay verification on v6 Half-Edge NPUGraph!
    pert = torch.randn_like(coords0) * 0.025
    sc6.copy_(coords0 + pert)
    g6.replay()
    dev_sync(dev)
    with torch.no_grad():
        vp = torch.index_select(coords0 + pert, 0, src68) + sh68 - torch.index_select(coords0 + pert, 0, dst68)
        _, F_ref_p = forward_ef_analytic_edges(vp, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=False)
    g3_err = float((F_g6 - F_ref_p).abs().max().item())
    assert g3_err < 1e-4, f"v6 Gate 3 failed: {g3_err}"

    # v0 autograd baseline
    class _SF:
        pass
    sf = _SF()
    sf.nat, sf.src, sf.dst, sf.pid, sf.vec, sf.env, sf.atype_act = nat, src68[None, :], dst68[None, :], pid68[None, :], v68[None, :, :], mask68[None, :], atype
    f0 = torch.tensor([0], dtype=torch.long, device=dev)

    def run_v0():
        forward_ef_autograd(sf, f0, p_grad, state, create_graph=False)

    def run_v5():
        sc5.copy_(coords0)
        g5.replay()

    def run_v6():
        sc6.copy_(coords0)
        g6.replay()

    v0_vs_v6 = abba(run_v0, run_v6, dev, warmup=10, iters=120)
    v5_vs_v6 = abba(run_v5, run_v6, dev, warmup=10, iters=150)

    # Flame-Chase Profiling (v5 vs v6 eager operator breakdown)
    def eager_v5():
        with torch.no_grad():
            vv = torch.index_select(coords0, 0, src63) + sh63 - torch.index_select(coords0, 0, dst63)
            forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)

    def eager_v6():
        with torch.no_grad():
            vv = torch.index_select(coords0, 0, nb) + sh_h - torch.index_select(coords0, 0, na)
            forward_ef_analytic_v6_half_edge(vv, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=False)

    flame_v5 = profile_npu_ops(eager_v5, dev, f"{name}_v5")
    flame_v6 = profile_npu_ops(eager_v6, dev, f"{name}_v6")

    res = {
        "name": name,
        "nat": nat,
        "edges_full_6p8A": int(src68.shape[0]),
        "edges_full_6p35A": int(src63.shape[0]),
        "edges_half_6p35A": int(na.shape[0]),
        "max_energy_abs_err": e_err,
        "max_force_abs_err": f_err,
        "force_rmse": f_rmse,
        "net_force_conservation": net_force,
        "gate3_fresh_tensor_max_err": g3_err,
        "v0_vs_v6_half_edge": v0_vs_v6,
        "v5_vs_v6_half_edge": v5_vs_v6,
        "flame_v5_top_ops": flame_v5,
        "flame_v6_top_ops": flame_v6,
    }
    print(f"[ABBA {name} v0->v6_HalfEdge]", json.dumps(v0_vs_v6))
    print(f"[ABBA {name} v5->v6_HalfEdge]", json.dumps(v5_vs_v6))
    return res


def main() -> None:
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    root = Path("/workspace/evomatter")
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    lines = (root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat]], dtype=np.float64)

    out = {"a08s_256": bench_v6("A08-S_256", syms_a, coords_a, box_a, pretrained, tmap, dev)}
    z = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    out["li6ps5cl_416"] = bench_v6("Li6PS5Cl_416", [str(x) for x in z["symbols"]], z["coords"], z["box"], pretrained, tmap, dev)

    out_p = root / "runs" / "swarm_a_ascend_v6_half_edge.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
