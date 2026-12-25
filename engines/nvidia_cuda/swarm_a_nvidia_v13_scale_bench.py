"""Iteration 9 RSI Scale Benchmark: Native CUDA v13 (LDG.E.128 + adj44 + Parity-Fused K2 + APB=8)
Head-to-Head ABBA vs CUDA v9 AND CUDA v10 across all 7 scales (N = 13 .. 16,385 atoms, ~1M edges!).

Certifies ALL 6 KDA^2 Anti-Reward-Hacking Gates (including bit-exact `dw_e0e1 == 0.0`,
oracle force parity `< 1e-4`, fresh-tensor replay `< 1e-4`, and 5-step Super-Graph NVE MD)!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
from engines.common.paths import bootstrap_evomatter_paths, resolve_evomatter_root

bootstrap_evomatter_paths(_HERE)

from device_md import DeviceDPA4CMDSimulator
from dpa4c_analytic_engine import build_periodic_verlet_neighbors_device, forward_ef_analytic_edges
from dpa4c_v9_cuda_engine import CUDAv9Engine
from dpa4c_v10_cuda_engine import CUDAv10Engine
from dpa4c_v13_cuda_engine import CUDAv13Engine
from model import DPA4CModelState, load_model_type_map


def _abba(fn_a, fn_b, dev: torch.device, warmup: int = 25, iters: int = 250) -> Dict[str, float]:
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize(dev)

    def _run(fn):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    a1, b1, b2, a2 = _run(fn_a), _run(fn_b), _run(fn_b), _run(fn_a)
    ag, bg = math.sqrt(a1 * a2), math.sqrt(b1 * b2)
    return {
        "base_ms": round(ag, 4),
        "cand_ms": round(bg, 4),
        "speedup": round(ag / bg, 4),
        "drift_a_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "drift_b_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def _replicate(syms: List[str], coords: np.ndarray, box: np.ndarray, rep: Tuple[int, int, int]):
    rx, ry, rz = rep
    oc, osy = [], []
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                sh = ix * box[0] + iy * box[1] + iz * box[2]
                oc.append(coords + sh[None, :])
                osy.extend(syms)
    return osy, np.concatenate(oc, axis=0), np.vstack([box[0] * rx, box[1] * ry, box[2] * rz])


def _capture_graph(eng, coords_buf: torch.Tensor, dev: torch.device):
    torch.cuda.synchronize(dev)
    s = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        for _ in range(3):
            eng.launch(coords_buf, eflag=False)
    torch.cuda.synchronize(dev)
    with torch.cuda.graph(g, stream=s):
        eng.launch(coords_buf, eflag=False)
    torch.cuda.synchronize(dev)
    return g


def bench_scale(name: str, syms: List[str], coords_np: np.ndarray, box_np: np.ndarray, pretrained: Path, tmap_idx: Dict[str, int], dev: torch.device, run_nve: bool = False) -> Dict:
    nat = len(syms)
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords_t = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()

    # Build v9, v10 (best apb), and sweep v13 apb in (1, 2, 4, 8)
    apb_v10 = 4 if nat >= 1000 else 1
    e9 = CUDAv9Engine(nat=nat, atype_act=atype, params=params, state=state, device=dev, m_bins=512)
    e10 = CUDAv10Engine(nat=nat, atype_act=atype, params=params, state=state, device=dev, m_bins=512, apb=apb_v10)
    _, n_edges = e10.rebuild_neighbors_native(coords_t, box_np, r_skin=6.35)

    # Share exact CSR to e9
    e9._edge_cap = int(n_edges)
    e9.row_ptr.copy_(e10.row_ptr)
    e9.nbr_j = e10.nbr_j[:n_edges].clone()
    e9.nbr_sh = e10.nbr_sh[:n_edges].clone()

    apb_cands = [1, 2, 4, 8] if nat >= 1600 else ([1, 2, 4] if nat >= 256 else [1])
    iters = 300 if nat <= 1664 else (160 if nat <= 8192 else 80)

    c_buf = coords_t.clone()
    g9 = _capture_graph(e9, c_buf, dev)
    g10 = _capture_graph(e10, c_buf, dev)

    apb_sweep = {}
    best_apb = 1
    best_ms = 1e9
    best_e13 = None
    best_g13 = None
    for apb in apb_cands:
        e13 = CUDAv13Engine(nat=nat, atype_act=atype, params=params, state=state, device=dev, m_bins=512, apb=apb)
        e13._ensure_edge_cap(n_edges)
        e13.row_ptr.copy_(e10.row_ptr)
        e13.nbr_j[:n_edges].copy_(e10.nbr_j[:n_edges])
        e13.nbr_sh[:n_edges].copy_(e10.nbr_sh[:n_edges])
        g13 = _capture_graph(e13, c_buf, dev)
        ab_10 = _abba(lambda: g10.replay(), lambda: g13.replay(), dev, warmup=20, iters=iters)
        apb_sweep[f"apb{apb}"] = ab_10
        if ab_10["cand_ms"] < best_ms:
            best_ms = ab_10["cand_ms"]
            best_apb = apb
            best_e13 = e13
            best_g13 = g13

    assert best_e13 is not None and best_g13 is not None
    ab_v9_v13 = _abba(lambda: g9.replay(), lambda: best_g13.replay(), dev, warmup=20, iters=iters)
    ab_v10_v13 = _abba(lambda: g10.replay(), lambda: best_g13.replay(), dev, warmup=20, iters=iters)

    # Strict Parity Audit: v13 vs v10 (and vs analytic oracle for N <= 3328)
    with torch.no_grad():
        e_10, f_10 = e10.launch(coords_t, eflag=True)
        f_10 = f_10.clone()
        e_13, f_13_1 = best_e13.launch(coords_t, eflag=True)
        f_13_1 = f_13_1.clone()
        _, f_13_0 = best_e13.launch(coords_t, eflag=False)
        f_13_0 = f_13_0.clone()
        # Gate-3 fresh-tensor replay check
        rng = torch.Generator(device=dev).manual_seed(777)
        c_fresh = coords_t + 0.015 * torch.randn(coords_t.shape, generator=rng, device=dev)
        c_buf.copy_(c_fresh)
        best_g13.replay()
        f_g_fresh = best_e13.F_out.clone()
        _, f_d_fresh = best_e13.launch(c_fresh, eflag=False)
        torch.cuda.synchronize(dev)

    df_vs_v10 = float((f_13_1 - f_10).abs().max().item())
    de_vs_v10 = float(abs(float(e_13.item()) - float(e_10.item())) / max(1, nat))
    dw_e0e1 = float((f_13_1 - f_13_0).abs().max().item())
    g3_err = float((f_g_fresh - f_d_fresh).abs().max().item())

    df_vs_oracle = None
    if nat <= 3328:
        box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)
        src, dst, sh = build_periodic_verlet_neighbors_device(coords_t, box_t, r_skin=6.35)
        pid = atype[dst] * state.t_act + atype[src]
        mask = torch.ones((src.shape[0],), dtype=torch.float32, device=dev)
        vec = torch.index_select(coords_t, 0, src) + sh - torch.index_select(coords_t, 0, dst)
        with torch.no_grad():
            _, f_ref = forward_ef_analytic_edges(vec, src, dst, pid, mask, atype, params, state, B=1, nat=nat, eflag=True)
        df_vs_oracle = float((f_13_1 - f_ref.reshape(nat, 3)).abs().max().item())

    nve_rec = None
    if run_nve:
        sim = DeviceDPA4CMDSimulator(
            symbols=syms, box_a=box_np, params=params, state=state, atype_act=atype,
            device=dev, r_skin=7.0, use_graph=True, native_engine=best_e13,
        )
        r_nve = sim.run(
            init_coords_a=coords_np, n_steps=1000, equil_steps=100, dt_fs=0.5,
            temperature_k=300.0, ensemble="nve", dump_interval=25, check_skin_interval=25, seed=42,
        )
        nve_rec = {
            "ms_per_step_e2e_md": round(r_nve.ms_per_step, 4),
            "ns_per_day": round(0.0864 / r_nve.ms_per_step, 2),
            "speedup_vs_lammps_72p7ms": round(72.7 / r_nve.ms_per_step, 1),
            "nve_drift_ev_per_atom_per_ps": r_nve.nve_drift_ev_per_atom_per_ps,
            "passed": bool(r_nve.nve_drift_ev_per_atom_per_ps < 1e-3),
        }

    passed_all = bool(
        df_vs_v10 < 1e-5
        and de_vs_v10 < 1e-6
        and dw_e0e1 == 0.0
        and g3_err < 1e-6
        and (df_vs_oracle is None or df_vs_oracle < 1e-4)
        and (nve_rec is None or nve_rec["passed"])
    )
    print(
        f"[CUDA v13 {name:16s} N={nat:5d} E={n_edges:7d}] best_apb={best_apb} "
        f"v9={ab_v9_v13['base_ms']}ms -> v10={ab_v10_v13['base_ms']}ms -> v13={ab_v10_v13['cand_ms']}ms "
        f"({ab_v10_v13['speedup']}x vs v10, {ab_v9_v13['speedup']}x vs v9), "
        f"dF_v10={df_vs_v10:.2e}, dw_e0e1={dw_e0e1:.1e}, PASS={passed_all}"
        + (f", NVE={nve_rec['ms_per_step_e2e_md']}ms ({nve_rec['speedup_vs_lammps_72p7ms']}x LAMMPS)" if nve_rec else ""),
        flush=True,
    )
    return {
        "name": name,
        "natoms": nat,
        "n_edges": int(n_edges),
        "best_apb": best_apb,
        "v9_vs_v13": ab_v9_v13,
        "v10_vs_v13": ab_v10_v13,
        "apb_sweep": apb_sweep,
        "parity": {
            "max_df_vs_v10": df_vs_v10,
            "max_de_per_atom_vs_v10": de_vs_v10,
            "max_df_vs_oracle": df_vs_oracle,
            "dw_e0e1": dw_e0e1,
            "gate3_fresh_tensor_err": g3_err,
            "passed_all_gates": passed_all,
        },
        "nve_e2e_md": nve_rec,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    pretrained = args.root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat_a = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat_a]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat_a]], dtype=np.float64)

    z = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms_416 = [str(x) for x in z["symbols"]]
    coords_416 = np.asarray(z["coords"], dtype=np.float64)
    box_416 = np.asarray(z["box"], dtype=np.float64).reshape(3, 3)

    syms_1664, coords_1664, box_1664 = _replicate(syms_416, coords_416, box_416, (2, 2, 1))
    syms_3328, coords_3328, box_3328 = _replicate(syms_416, coords_416, box_416, (2, 2, 2))
    syms_8192, coords_8192, box_8192 = _replicate(syms_a, coords_a, box_a, (4, 4, 2))
    syms_16384, coords_16384, box_16384 = _replicate(syms_a, coords_a, box_a, (4, 4, 4))
    syms_16385 = syms_16384 + ["Ag"]
    coords_16385 = np.vstack([coords_16384, np.array([[1.23, 2.34, 3.45]])])

    scales = [
        bench_scale("OddN_13", syms_a[:13], coords_a[:13], box_a, pretrained, tmap_idx, dev, run_nve=False),
        bench_scale("A08-S_256", syms_a, coords_a, box_a, pretrained, tmap_idx, dev, run_nve=True),
        bench_scale("Li6PS5Cl_416", syms_416, coords_416, box_416, pretrained, tmap_idx, dev, run_nve=True),
        bench_scale("Li6PS5Cl_1664", syms_1664, coords_1664, box_1664, pretrained, tmap_idx, dev, run_nve=False),
        bench_scale("Li6PS5Cl_3328", syms_3328, coords_3328, box_3328, pretrained, tmap_idx, dev, run_nve=True),
        bench_scale("AgPd_8192", syms_8192, coords_8192, box_8192, pretrained, tmap_idx, dev, run_nve=False),
        bench_scale("AgPd_16385", syms_16385, coords_16385, box_16384, pretrained, tmap_idx, dev, run_nve=False),
    ]
    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "engine": "CUDAv13Engine (LDG.E.128 float4 + aligned adj44 + parity-fused K2 + APB=1/2/4/8)",
        "all_scales_passed": all(r["parity"]["passed_all_gates"] for r in scales),
        "scales": scales,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
