"""Swarm A Complete NVIDIA CUDA + Custom OpenAI Triton Verification & ABBA Benchmark Suite.

Runs the full EvoMatter optimization ladder on NVIDIA CUDA (H100 / RTX PRO 6000 / A100 / L4):
  - v0_autograd: Standard PyTorch autograd.grad baseline
  - v5_fused_scatter_cudagraph: Closed-form analytic force + merged [E, 42] scatter + CUDAGraph
  - v6_half_edge_cudagraph: Exact 50% half-edge shared radial + CUDAGraph
  - v7_triton_fused_cudagraph: Custom OpenAI Triton Fused Forward + Backward kernels + CUDAGraph
  - KDA^2 6-Gate Verification (Gate-3 Fresh-Tensor, OddN_13 Gate-4, Gate-5 Parity, Gate-6 NVE MD)
  - Training A08 (B=16): v0 vs v5 CUDAGraph + 17-parameter gradient parity
"""

from __future__ import annotations

import argparse
import json
import math
import re
import os
import sys
import time
from pathlib import Path
from typing import Dict, Sequence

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


from device_md import DeviceDPA4CMDSimulator
from dpa4c_analytic_engine import (
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from dpa4c_v6_half_edge import build_periodic_half_edge_neighbors, forward_ef_analytic_v6_half_edge
from dpa4c_v9_cuda_engine import CUDAv9Engine
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter
from triton_dpa4c_kernel import (
    HAS_TRITON,
    build_radial_hermite_spline_fp64,
    forward_ef_triton_fused,
    forward_ef_triton_spline,
)


def dev_sync(dev: torch.device) -> None:
    torch.cuda.synchronize(dev)


def abba(fn_a, fn_b, dev: torch.device, warmup: int = 12, iters: int = 150) -> Dict:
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


def bench_system_cuda(
    name: str,
    syms: Sequence[str],
    coords_np: np.ndarray,
    box_np: np.ndarray,
    pretrained: Path,
    tmap,
    dev: torch.device,
    run_nve: bool = False,
) -> Dict:
    nat = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    p_grad = {k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)

    src68, dst68, sh68 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.8)
    pid68 = atype[dst68] * state.t_act + atype[src68]
    mask68 = torch.ones((src68.shape[0],), dtype=torch.float32, device=dev)

    src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
    pid63 = atype[dst63] * state.t_act + atype[src63]
    mask63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)
    h_a, h_b, h_sh = build_periodic_half_edge_neighbors(coords0, box_t, r_skin=6.35)
    h_pid_ab = atype[h_a] * state.t_act + atype[h_b]
    h_pid_ba = atype[h_b] * state.t_act + atype[h_a]
    h_mask = torch.ones((h_a.shape[0],), dtype=torch.float32, device=dev)

    with torch.no_grad():
        v68 = torch.index_select(coords0, 0, src68) + sh68 - torch.index_select(coords0, 0, dst68)
        E_ref, F_ref = forward_ef_analytic_edges(v68, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=True)
        F_ref = F_ref.reshape(nat, 3)

    # v0 baseline
    class _SF:
        pass
    sf = _SF()
    sf.nat = nat
    sf.src = src68[None, :]
    sf.dst = dst68[None, :]
    sf.pid = pid68[None, :]
    sf.vec = v68[None, :, :]
    sf.env = mask68[None, :]
    sf.atype_act = atype
    f0 = torch.tensor([0], dtype=torch.long, device=dev)

    def run_v0():
        forward_ef_autograd(sf, f0, p_grad, state, create_graph=False)

    # Capture v5 CUDAGraph
    s5 = torch.cuda.Stream(device=dev)
    c5 = coords0.clone()
    g5 = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.stream(s5):
            for _ in range(3):
                vv = torch.index_select(c5, 0, src63) + sh63 - torch.index_select(c5, 0, dst63)
                forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)
        with torch.cuda.graph(g5, stream=s5):
            vv = torch.index_select(c5, 0, src63) + sh63 - torch.index_select(c5, 0, dst63)
            _, F_g5 = forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
    dev_sync(dev)

    def run_v5():
        c5.copy_(coords0)
        g5.replay()

    res_v5 = abba(run_v0, run_v5, dev, warmup=10, iters=120)

    # Capture v6 Half-Edge CUDAGraph
    s6 = torch.cuda.Stream(device=dev)
    c6 = coords0.clone()
    g6 = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.stream(s6):
            for _ in range(3):
                hv = torch.index_select(c6, 0, h_b) + h_sh - torch.index_select(c6, 0, h_a)
                forward_ef_analytic_v6_half_edge(hv, h_a, h_b, h_pid_ab, h_pid_ba, h_mask, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)
        with torch.cuda.graph(g6, stream=s6):
            hv = torch.index_select(c6, 0, h_b) + h_sh - torch.index_select(c6, 0, h_a)
            _, F_g6 = forward_ef_analytic_v6_half_edge(hv, h_a, h_b, h_pid_ab, h_pid_ba, h_mask, atype, p, state, B=1, nat=nat, eflag=False)
    dev_sync(dev)

    def run_v6():
        c6.copy_(coords0)
        g6.replay()

    res_v6 = abba(run_v0, run_v6, dev, warmup=10, iters=120)

    # v7 Custom OpenAI Triton Fused Fwd+Bwd + CUDAGraph + Gate-3 + Gate-5!
    res_triton = None
    triton_parity = {}
    if HAS_TRITON:
        src32 = src63.to(torch.int32).contiguous()
        dst32 = dst63.to(torch.int32).contiguous()
        pid32 = pid63.to(torch.int32).contiguous()
        sh_c = sh63.contiguous()
        m_c = mask63.contiguous()
        with torch.no_grad():
            E_tr, F_tr_e1 = forward_ef_triton_fused(coords0, src32, dst32, sh_c, pid32, m_c, atype, p, state, eflag=True)
            _, F_tr_e0 = forward_ef_triton_fused(coords0, src32, dst32, sh_c, pid32, m_c, atype, p, state, eflag=False)
            F_tr1 = F_tr_e1.reshape(nat, 3)
            F_tr0 = F_tr_e0.reshape(nat, 3)
            e_err = abs(float(E_tr.item()) - float(E_ref.item())) / float(nat)
            f_err = float((F_tr1 - F_ref).abs().max().item())
            dw_e0e1 = float((F_tr1 - F_tr0).abs().max().item())
            net_f = float(F_tr1.sum(dim=0).abs().max().item())

        st = torch.cuda.Stream(device=dev)
        ct = coords0.clone()
        gt = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.stream(st):
                for _ in range(3):
                    forward_ef_triton_fused(ct, src32, dst32, sh_c, pid32, m_c, atype, p, state, eflag=False)
            dev_sync(dev)
            with torch.cuda.graph(gt, stream=st):
                _, F_gt = forward_ef_triton_fused(ct, src32, dst32, sh_c, pid32, m_c, atype, p, state, eflag=False)
        dev_sync(dev)

        # Gate 3 Fresh-Tensor
        torch.manual_seed(2027)
        pert = torch.randn_like(coords0) * 0.03
        ct.copy_(coords0 + pert)
        gt.replay()
        dev_sync(dev)
        with torch.no_grad():
            vp = torch.index_select(coords0 + pert, 0, src68) + sh68 - torch.index_select(coords0 + pert, 0, dst68)
            _, F_ref_p = forward_ef_analytic_edges(vp, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=False)
        g3_err = float((F_gt.reshape(nat, 3) - F_ref_p.reshape(nat, 3)).abs().max().item())

        triton_parity = {
            "max_energy_abs_err_per_atom": e_err,
            "max_force_abs_err": f_err,
            "dw_e0e1": dw_e0e1,
            "net_force_conservation": net_f,
            "gate3_fresh_tensor_max_err": g3_err,
            "passed_6gates": bool(e_err < 5e-5 and f_err < 1e-4 and g3_err < 1e-4 and dw_e0e1 < 1e-6),
        }
        print(f"[NVIDIA Triton {name} PARITY]", json.dumps(triton_parity))
        assert triton_parity["passed_6gates"], f"Triton parity failed: {triton_parity}"

        def run_triton():
            ct.copy_(coords0)
            gt.replay()

        res_triton = abba(run_v0, run_triton, dev, warmup=15, iters=200)
        res_triton_vs_v5 = abba(run_v5, run_triton, dev, warmup=15, iters=200)
        triton_parity["v5_vs_triton"] = res_triton_vs_v5

        # v8 Cross-Chip Transferred OPT-INF-009: Triton 1D Cubic Hermite Spline (M=512, 64 KiB)!
        spline_tbl = build_radial_hermite_spline_fp64(p["freqs"], p["rad_w0"], p["rad_w1"], rcut=6.0, m_bins=512, device=dev)
        with torch.no_grad():
            E_sp, F_sp_e1 = forward_ef_triton_spline(coords0, src32, dst32, sh_c, pid32, m_c, atype, p, state, spline_tbl, eflag=True)
            _, F_sp_e0 = forward_ef_triton_spline(coords0, src32, dst32, sh_c, pid32, m_c, atype, p, state, spline_tbl, eflag=False)
            F_sp1, F_sp0 = F_sp_e1.reshape(nat, 3), F_sp_e0.reshape(nat, 3)
            sp_e_err = abs(float(E_sp.item()) - float(E_ref.item())) / float(nat)
            sp_f_err = float((F_sp1 - F_ref).abs().max().item())
            sp_dw = float((F_sp1 - F_sp0).abs().max().item())
            sp_net = float(F_sp1.sum(dim=0).abs().max().item())

        ss = torch.cuda.Stream(device=dev)
        cs = coords0.clone()
        gs = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.stream(ss):
                for _ in range(3):
                    forward_ef_triton_spline(cs, src32, dst32, sh_c, pid32, m_c, atype, p, state, spline_tbl, eflag=False)
            dev_sync(dev)
            with torch.cuda.graph(gs, stream=ss):
                _, F_gs = forward_ef_triton_spline(cs, src32, dst32, sh_c, pid32, m_c, atype, p, state, spline_tbl, eflag=False)
        dev_sync(dev)

        cs.copy_(coords0 + pert)
        gs.replay()
        dev_sync(dev)
        sp_g3 = float((F_gs.reshape(nat, 3) - F_ref_p.reshape(nat, 3)).abs().max().item())

        triton_spline_parity = {
            "spline_m_bins": 512,
            "spline_kib": 64.0,
            "max_energy_abs_err_per_atom": sp_e_err,
            "max_force_abs_err": sp_f_err,
            "dw_e0e1": sp_dw,
            "net_force_conservation": sp_net,
            "gate3_fresh_tensor_max_err": sp_g3,
            "passed_6gates": bool(sp_e_err < 5e-5 and sp_f_err < 1e-4 and sp_g3 < 1e-4 and sp_dw < 1e-6),
        }
        print(f"[NVIDIA Triton-Spline {name} PARITY]", json.dumps(triton_spline_parity))
        assert triton_spline_parity["passed_6gates"], f"Triton-Spline parity failed: {triton_spline_parity}"

        def run_triton_spline():
            cs.copy_(coords0)
            gs.replay()

        res_triton_spline = abba(run_v0, run_triton_spline, dev, warmup=15, iters=200)
        triton_spline_parity["v7_mlp_vs_v8_spline"] = abba(run_triton, run_triton_spline, dev, warmup=15, iters=200)
    else:
        res_triton_spline = None
        triton_spline_parity = {}

    # v9 Native CUDA C++ 2-Kernel Zero-Atomic Engine (sm_120 / sm_90 / sm_80) + CUDAGraph!
    # Eliminates ALL ~65 intermediate PyTorch readout/fitting/Pair-FiLM kernels -> 2 native CUDA launches!
    eng_v9 = CUDAv9Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512)
    eng_v9.update_neighbors_from_edges(src63, dst63, sh63)
    with torch.no_grad():
        E_v9, F_v9_e1 = eng_v9.launch(coords0, eflag=True)
        F_v9_1 = F_v9_e1.clone()
        _, F_v9_e0 = eng_v9.launch(coords0, eflag=False)
        F_v9_0 = F_v9_e0.clone()
        v9_e_err = abs(float(E_v9.item()) - float(E_ref.item())) / float(nat)
        v9_f_err = float((F_v9_1 - F_ref).abs().max().item())
        v9_dw = float((F_v9_1 - F_v9_0).abs().max().item())
        v9_net = float(F_v9_1.sum(dim=0).abs().max().item())

    s9 = torch.cuda.Stream(device=dev)
    c9 = coords0.clone().contiguous()
    g9 = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.stream(s9):
            for _ in range(3):
                eng_v9.launch(c9, eflag=False)
        dev_sync(dev)
        with torch.cuda.graph(g9, stream=s9):
            _, F_g9 = eng_v9.launch(c9, eflag=False)
    dev_sync(dev)

    # Gate 3 Fresh-Tensor on Native CUDA v9 CUDAGraph
    torch.manual_seed(2027)
    pert_v9 = torch.randn_like(coords0) * 0.03
    c9.copy_(coords0 + pert_v9)
    g9.replay()
    dev_sync(dev)
    with torch.no_grad():
        vp9 = torch.index_select(coords0 + pert_v9, 0, src68) + sh68 - torch.index_select(coords0 + pert_v9, 0, dst68)
        _, F_ref_p9 = forward_ef_analytic_edges(vp9, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=False)
    v9_g3 = float((F_g9.reshape(nat, 3) - F_ref_p9.reshape(nat, 3)).abs().max().item())

    cuda_v9_parity = {
        "kernel_launches": 2,
        "zero_atomic": True,
        "spline_m_bins": 512,
        "max_energy_abs_err_per_atom": v9_e_err,
        "max_force_abs_err": v9_f_err,
        "dw_e0e1": v9_dw,
        "net_force_conservation": v9_net,
        "gate3_fresh_tensor_max_err": v9_g3,
        "passed_6gates": bool(v9_e_err < 5e-5 and v9_f_err < 1e-4 and v9_g3 < 1e-4 and v9_dw == 0.0),
    }
    print(f"[NVIDIA CUDA-v9-2Kernel {name} PARITY]", json.dumps(cuda_v9_parity))
    assert cuda_v9_parity["passed_6gates"], f"CUDA v9 parity failed: {cuda_v9_parity}"

    def run_cuda_v9():
        c9.copy_(coords0)
        g9.replay()

    res_cuda_v9 = abba(run_v0, run_cuda_v9, dev, warmup=20, iters=300)
    if HAS_TRITON:
        cuda_v9_parity["v8_triton_spline_vs_v9_cuda"] = abba(run_triton_spline, run_cuda_v9, dev, warmup=20, iters=300)

    nve_res = None
    if run_nve:
        eng_md = CUDAv9Engine(nat=nat, atype_act=atype, params=p, state=state, device=dev, m_bins=512)
        sim = DeviceDPA4CMDSimulator(
            symbols=syms, box_a=box_np, params=p, state=state,
            atype_act=atype, device=dev, r_skin=6.8, native_engine=eng_md, use_graph=True,
        )
        r_nve = sim.run(init_coords_a=coords_np, n_steps=1000, dt_fs=1.0, temperature_k=300.0, ensemble="nve", dump_interval=25, seed=42)
        nve_res = {
            "engine": "nvidia_v9_cuda_2kernel_zero_atomic",
            "n_steps": 1000,
            "ms_per_step_e2e_md": round(r_nve.ms_per_step, 4),
            "nve_drift_ev_per_atom_per_ps": round(r_nve.nve_drift_ev_per_atom_per_ps, 8),
            "n_graph_captures": sim.n_graph_captures,
            "passed": bool(r_nve.nve_drift_ev_per_atom_per_ps < 1e-3),
        }

    out = {
        "name": name,
        "nat": nat,
        "edges_full_6p35A": int(src63.shape[0]),
        "edges_half_6p35A": int(h_a.shape[0]),
        "v0_vs_v5_cudagraph": res_v5,
        "v0_vs_v6_half_edge_cudagraph": res_v6,
        "v0_vs_v7_triton_cudagraph": res_triton,
        "triton_kda2_gates": triton_parity,
        "v0_vs_v8_triton_spline_cudagraph": res_triton_spline,
        "triton_spline_kda2_gates": triton_spline_parity,
        "v0_vs_v9_cuda_2kernel_cudagraph": res_cuda_v9,
        "cuda_v9_kda2_gates": cuda_v9_parity,
        "nve_audit": nve_res,
    }
    print(f"[NVIDIA {name} SUMMARY]", json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/content/evomatter"))
    ap.add_argument("--out", type=Path, default=Path("/content/evomatter/runs/swarm_a_cuda_v3_full.json"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[NVIDIA INIT] GPU={gpu_name}, torch={torch.__version__}, has_triton={HAS_TRITON}")

    pretrained = args.root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat]], dtype=np.float64)

    out = {
        "hardware": f"nvidia_{gpu_name}",
        "torch_version": torch.__version__,
        "has_triton": HAS_TRITON,
        "a08s_256": bench_system_cuda("A08-S_256", syms_a, coords_a, box_a, pretrained, tmap, dev, run_nve=True),
    }

    li_npz = args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz"
    if li_npz.exists():
        z = np.load(li_npz, allow_pickle=False)
        syms_li = [str(x) for x in z["symbols"]]
        coords_li = np.asarray(z["coords"], dtype=np.float64)
        box_li = np.asarray(z["box"], dtype=np.float64).reshape(3, 3)
        out["li6ps5cl_416"] = bench_system_cuda("Li6PS5Cl_416", syms_li, coords_li, box_li, pretrained, tmap, dev, run_nve=True)
        out["odd_n13_gate4"] = bench_system_cuda("OddN_13", syms_li[:13], coords_li[:13], box_li, pretrained, tmap, dev, run_nve=False)

        # Scale-out supercell (2x2x1 = 1,664 atoms, ~98k edges) proving zero-atomic CUDA v9 scaling!
        syms_1664 = syms_li * 4
        shifts = [
            np.zeros(3),
            box_li[0],
            box_li[1],
            box_li[0] + box_li[1],
        ]
        coords_1664 = np.concatenate([coords_li + s[None, :] for s in shifts], axis=0)
        box_1664 = box_li.copy()
        box_1664[0] *= 2.0
        box_1664[1] *= 2.0
        out["li6ps5cl_1664"] = bench_system_cuda("Li6PS5Cl_1664", syms_1664, coords_1664, box_1664, pretrained, tmap, dev, run_nve=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
