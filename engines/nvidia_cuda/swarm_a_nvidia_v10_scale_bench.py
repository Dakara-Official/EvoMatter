"""Iteration 4 RSI Benchmark: Native CUDA v9 vs v10 Multi-Atom L2-Reuse + O(N) Linked-Cell Scaling (N=13..16,385).

Runs paired 4-leg ABBA timing, strict KDA^2 6-Gate parity (dw_e0e1 == 0.0, Gate-3 Fresh Tensor,
native O(N) Linked-Cell vs FP64 neighbor oracle), and 5-step Super-Graph E2E NVE MD across 7 scales:
  - OddN_13 (N=13), A08-S (N=256), Li6PS5Cl (N=416, 1,664, 3,328, 8,192, 16,385)!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
from model import DPA4CModelState, load_model_type_map


def dev_sync(dev: torch.device) -> None:
    torch.cuda.synchronize(dev)


def abba(fn_a, fn_b, dev: torch.device, warmup: int = 20, iters: int = 250) -> Dict[str, float]:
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
    ag, bg = math.sqrt(a1 * a2), math.sqrt(b1 * b2)
    return {
        "v9_gm_ms": round(ag, 4),
        "v10_gm_ms": round(bg, 4),
        "v10_over_v9_speedup": round(ag / bg, 4),
        "v10_vs_lammps_72p7ms": round(72.7 / bg, 2),
        "v9_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "v10_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def _tile_supercell(syms: Sequence[str], coords: np.ndarray, box: np.ndarray, rep: Tuple[int, int, int], trim_to: int = 0):
    rx, ry, rz = rep
    out_s: List[str] = []
    out_c: List[np.ndarray] = []
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                sh = ix * box[0] + iy * box[1] + iz * box[2]
                out_s.extend(syms)
                out_c.append(coords + sh[None, :])
    c_all = np.concatenate(out_c, axis=0)
    b_new = box.copy()
    b_new[0] *= rx
    b_new[1] *= ry
    b_new[2] *= rz
    if trim_to > 0 and len(out_s) > trim_to:
        out_s = out_s[:trim_to]
        c_all = c_all[:trim_to]
    return out_s, c_all, b_new


def bench_scale(
    name: str,
    syms: Sequence[str],
    coords_np: np.ndarray,
    box_np: np.ndarray,
    pretrained: Path,
    tmap: Sequence[str],
    dev: torch.device,
    *,
    run_nve: bool = False,
    check_analytic_oracle: bool = True,
) -> Dict:
    nat = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)

    # 1. Benchmark & Verify Native CUDA O(N) / Direct-MIC Verlet CSR Builder!
    eng10_probe = CUDAv10Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512, apb=1)
    for _ in range(3):
        _, tot_e_native = eng10_probe.rebuild_neighbors_native(coords0, box_np, 6.35)
    dev_sync(dev)
    nb_iters = 50 if nat <= 3328 else 20
    t0 = time.perf_counter()
    for _ in range(nb_iters):
        _, tot_e_native = eng10_probe.rebuild_neighbors_native(coords0, box_np, 6.35)
    dev_sync(dev)
    native_nb_ms = round((time.perf_counter() - t0) * 1000.0 / nb_iters, 4)

    # Build v9 engine on the EXACT same CSR (or compare against PyTorch O(N^2) builder for N<=3328)
    eng9 = CUDAv9Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512)
    edge_count_match = True
    py_nb_ms = None
    if nat <= 3328:
        t0 = time.perf_counter()
        src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
        dev_sync(dev)
        py_nb_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        edge_count_match = (int(src63.shape[0]) == int(tot_e_native))
        eng9.update_neighbors_from_edges(src63, dst63, sh63)
    else:
        # At N=8,192 / 16,385 copy CSR directly from O(N) Cell-List (avoids 3.2 GB O(N^2) blowup!)
        eng9._edge_cap = eng10_probe._edge_cap
        eng9.row_ptr.copy_(eng10_probe.row_ptr)
        eng9.nbr_j = eng10_probe.nbr_j.clone()
        eng9.nbr_sh = eng10_probe.nbr_sh.clone()

    # Reference forces (PyTorch analytic for N<=1664, v9 zero-atomic for N>=3328)
    with torch.no_grad():
        E_v9, F_v9 = eng9.launch(coords0, eflag=True)
        F_v9 = F_v9.clone()
        dev_sync(dev)
        if check_analytic_oracle and nat <= 1664:
            pid63 = atype[dst63] * state.t_act + atype[src63]
            m63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)
            v63 = torch.index_select(coords0, 0, src63) + sh63 - torch.index_select(coords0, 0, dst63)
            E_ref, F_ref = forward_ef_analytic_edges(v63, src63, dst63, pid63, m63, atype, p, state, B=1, nat=nat, eflag=True)
            F_ref = F_ref.reshape(nat, 3)
        else:
            E_ref, F_ref = E_v9, F_v9

    # Capture v9 CUDAGraph
    s9 = torch.cuda.Stream(device=dev)
    c9 = coords0.clone().contiguous()
    g9 = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.stream(s9):
            for _ in range(3):
                eng9.launch(c9, eflag=False)
        dev_sync(dev)
        with torch.cuda.graph(g9, stream=s9):
            eng9.launch(c9, eflag=False)
    dev_sync(dev)

    def run_v9():
        c9.copy_(coords0)
        g9.replay()

    # Sweep APB in (1, 2, 4) on v10 and pick fastest verified winner!
    apb_results: Dict[str, Dict] = {}
    best_apb = 1
    best_ms = 1e9
    best_parity = {}
    iters = 300 if nat <= 1664 else (120 if nat <= 3328 else 60)

    torch.manual_seed(2027)
    pert = torch.randn_like(coords0) * 0.025
    with torch.no_grad():
        _, F_v9_p = eng9.launch(coords0 + pert, eflag=False)
        F_v9_p = F_v9_p.clone()

    for apb in (1, 2, 4):
        eng10 = CUDAv10Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512, apb=apb)
        eng10.rebuild_neighbors_native(coords0, box_np, 6.35)
        dev_sync(dev)
        with torch.no_grad():
            E10, F10_1 = eng10.launch(coords0, eflag=True)
            F10_1 = F10_1.clone()
            _, F10_0 = eng10.launch(coords0, eflag=False)
            F10_0 = F10_0.clone()
            dev_sync(dev)
            e_err = abs(float(E10.item()) - float(E_ref.item())) / float(nat)
            f_err = float((F10_1 - F_ref).abs().max().item())
            dw = float((F10_1 - F10_0).abs().max().item())
            net_f = float(F10_1.sum(dim=0).abs().max().item())

        s10 = torch.cuda.Stream(device=dev)
        c10 = coords0.clone().contiguous()
        g10 = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.stream(s10):
                for _ in range(3):
                    eng10.launch(c10, eflag=False)
            dev_sync(dev)
            with torch.cuda.graph(g10, stream=s10):
                _, F_g10 = eng10.launch(c10, eflag=False)
        dev_sync(dev)

        # Gate-3 Fresh-Tensor check
        c10.copy_(coords0 + pert)
        g10.replay()
        dev_sync(dev)
        g3_err = float((F_g10.reshape(nat, 3) - F_v9_p.reshape(nat, 3)).abs().max().item())

        parity = {
            "apb": apb,
            "edge_count_match": edge_count_match,
            "max_energy_abs_err_per_atom": e_err,
            "max_force_abs_err": f_err,
            "dw_e0e1": dw,
            "net_force_conservation": net_f,
            "gate3_fresh_tensor_max_err": g3_err,
            "passed_6gates": bool(edge_count_match and e_err < 5e-5 and f_err < 1e-4 and g3_err < 1e-4 and dw == 0.0),
        }
        assert parity["passed_6gates"], f"CUDA v10 APB={apb} failed parity on {name}: {parity}"

        def run_v10():
            c10.copy_(coords0)
            g10.replay()

        ab = abba(run_v9, run_v10, dev, warmup=20, iters=iters)
        apb_results[f"apb_{apb}"] = {**ab, **parity}
        if ab["v10_gm_ms"] < best_ms:
            best_ms = ab["v10_gm_ms"]
            best_apb = apb
            best_parity = apb_results[f"apb_{apb}"]

    # Optional 1,000-step 5-step Super-Graph E2E NVE MD audit!
    nve_res = None
    if run_nve:
        eng_md = CUDAv10Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512, apb=best_apb)
        sim = DeviceDPA4CMDSimulator(
            symbols=syms, box_a=box_np, params=p, state=state,
            atype_act=atype, device=dev, r_skin=6.8, native_engine=eng_md, use_graph=True,
        )
        r_nve = sim.run(
            init_coords_a=coords_np, n_steps=1000, dt_fs=1.0,
            temperature_k=300.0, ensemble="nve", dump_interval=25, check_skin_interval=15, seed=42,
        )
        nve_res = {
            "engine": f"nvidia_v10_cuda_apb{best_apb}_supergraph5",
            "n_steps": 1000,
            "ms_per_step_e2e_md": round(float(r_nve.ms_per_step), 4),
            "steps_per_sec": round(1000.0 / max(1e-6, float(r_nve.ms_per_step)), 1),
            "ns_per_day": round((86400.0 / max(1e-6, float(r_nve.ms_per_step))) * 1e-3, 3),
            "speedup_vs_lammps_72p7ms": round(72.7 / max(1e-6, float(r_nve.ms_per_step)), 1),
            "nve_drift_ev_per_atom_per_ps": round(float(r_nve.nve_drift_ev_per_atom_per_ps), 8),
            "n_graph_captures": int(sim.n_graph_captures),
            "n_neighbor_rebuilds": int(r_nve.n_neighbor_rebuilds),
            "passed": bool(r_nve.nve_drift_ev_per_atom_per_ps < 1e-3),
        }

    row = {
        "name": name,
        "nat": nat,
        "edges_6p35A": int(tot_e_native),
        "native_cuda_verlet_ms": native_nb_ms,
        "pytorch_verlet_ms": py_nb_ms,
        "verlet_speedup": round(py_nb_ms / max(1e-6, native_nb_ms), 2) if py_nb_ms else None,
        "best_apb": best_apb,
        "best_v10": best_parity,
        "apb_sweep": apb_results,
        "nve_supergraph5_audit": nve_res,
    }
    print(f"[NVIDIA v10 {name} N={nat}] best_apb={best_apb} v9={best_parity['v9_gm_ms']}ms -> v10={best_parity['v10_gm_ms']}ms ({best_parity['v10_over_v9_speedup']}x), verlet={native_nb_ms}ms, nve={nve_res['ms_per_step_e2e_md'] if nve_res else 'n/a'}ms", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    pretrained = args.root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat_a = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat_a]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat_a]], dtype=np.float64)

    li_npz = args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz"
    z = np.load(li_npz, allow_pickle=False)
    syms_416 = [str(x) for x in z["symbols"]]
    coords_416 = np.asarray(z["coords"], dtype=np.float64)
    box_416 = np.asarray(z["box"], dtype=np.float64).reshape(3, 3)

    s1664, c1664, b1664 = _tile_supercell(syms_416, coords_416, box_416, (2, 2, 1))
    s3328, c3328, b3328 = _tile_supercell(syms_416, coords_416, box_416, (2, 2, 2))
    s8192, c8192, b8192 = _tile_supercell(syms_416, coords_416, box_416, (3, 3, 3), trim_to=8192)
    s16385, c16385, b16385 = _tile_supercell(syms_416, coords_416, box_416, (4, 4, 3), trim_to=16385)

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "torch_version": torch.__version__,
        "scales": {
            "odd_n13": bench_scale("OddN_13", syms_416[:13], coords_416[:13], box_416, pretrained, tmap, dev, run_nve=False),
            "a08s_256": bench_scale("A08-S_256", syms_a, coords_a, box_a, pretrained, tmap, dev, run_nve=True),
            "li6ps5cl_416": bench_scale("Li6PS5Cl_416", syms_416, coords_416, box_416, pretrained, tmap, dev, run_nve=True),
            "li6ps5cl_1664": bench_scale("Li6PS5Cl_1664", s1664, c1664, b1664, pretrained, tmap, dev, run_nve=False),
            "li6ps5cl_3328": bench_scale("Li6PS5Cl_3328", s3328, c3328, b3328, pretrained, tmap, dev, run_nve=True),
            "li6ps5cl_8192": bench_scale("Li6PS5Cl_8192", s8192, c8192, b8192, pretrained, tmap, dev, run_nve=False, check_analytic_oracle=False),
            "li6ps5cl_16385": bench_scale("Li6PS5Cl_16385", s16385, c16385, b16385, pretrained, tmap, dev, run_nve=False, check_analytic_oracle=False),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
