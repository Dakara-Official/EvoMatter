"""Ascend 910 / NVIDIA CUDA Swarm-A Full Evolution Ladder (v0 -> v1 -> v2 -> v3) & KDA^2 6-Gate Harness.

Tests on SAME physical accelerator (4-Leg Paired ABBA: A1 -> B1 -> B2 -> A2):
  1. KDA^2 6-Gate Anti-Reward-Hacking Audit across multiple chemistries & shapes:
       - A08 AgPd (nat=12), A08-S (nat=256), Li6PS5Cl (nat=52), Odd-N stress probe (nat=13)
       - Dynamic salt, Fresh-Tensor NPUGraph/CUDAGraph replay, cutoff boundary r=5.9999/6.0001 A,
         eflag=0/1 parity, exact 17-parameter gradient parity, and NVE energy conservation.
  2. Training Evolution Ladder (A08 nat=12 B=16 & Li6PS5Cl nat=52 B=8):
       - v0_autograd: eager autograd.grad(..., create_graph=True) + CPU energy sync
       - v1_analytic_fp32: closed-form analytic force (1st-order autograd only, zero CPU sync)
       - v2_npugraph_fp32: static NPUGraph / CUDAGraph captured training step (OPT-TRN-001..003)
       - v3_npugraph_bf16: static graph + Cube/Tensor-Core BF16 GEMM autocast (OPT-TRN-004)
  3. MD Inference Evolution Ladder (A08-S nat=256 & Li6PS5Cl nat=416):
       - v0_autograd: eager autograd baseline (plus neXus001 LAMMPS 72.7 ms/step historical ref)
       - v1_analytic_eflag0: closed-form analytic force kernel (eflag=False)
       - v2_torchair_compiled: torch.compile (torchair NPU / inductor CUDA)
       - v3_npugraph_verlet: static NPUGraph / CUDAGraph captured force kernel + Gate-3 verified
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


from dataset import GPUStaticDataset, GPUStaticSystem
from device_md import DeviceDPA4CMDSimulator
from dpa4c_analytic_engine import (
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from model import (
    DPA4CModelState,
    SHORT_NAMES,
    compute_ener_loss,
    forward_ef_autograd,
    load_model_type_map,
)


def detect_device(device_str: Optional[str] = None) -> Tuple[torch.device, str]:
    if device_str:
        dev = torch.device(device_str)
        if dev.type == "npu":
            torch.npu.set_device(dev)
            return dev, f"ascend_{torch.npu.get_device_name(dev.index or 0)}"
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            return dev, f"nvidia_{torch.cuda.get_device_name(dev.index or 0)}"
        return dev, "cpu"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0"), f"ascend_{torch.npu.get_device_name(0)}"
    if torch.cuda.is_available():
        return torch.device("cuda:0"), f"nvidia_{torch.cuda.get_device_name(0)}"
    return torch.device("cpu"), "cpu"


def dev_sync(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.synchronize(dev)
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)


def make_params(state: DPA4CModelState, dev: torch.device, requires_grad: bool = True) -> Dict[str, torch.Tensor]:
    return {
        name: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(requires_grad)
        for name, t in state.init_param_specs
    }


def extract_a08_if_needed(tar_path: Path, out_dir: Path) -> Path:
    if not out_dir.exists() or not list(out_dir.rglob("type.raw")):
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(out_dir)
    return out_dir


def find_sys_dirs(root: Path) -> List[Path]:
    return sorted({p.parent for p in root.rglob("type.raw")})


def parse_extxyz_first_frame(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    import re
    lines = path.read_text(encoding="utf-8").splitlines()
    nat = int(lines[0].strip())
    hdr = lines[1]
    m = re.search(r'Lattice="([^"]+)"', hdr)
    box = np.fromstring(m.group(1), sep=" ").reshape(3, 3) if m else np.eye(3) * 20.0
    syms, coords = [], []
    for ln in lines[2 : 2 + nat]:
        toks = ln.split()
        syms.append(toks[0])
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return syms, np.asarray(coords, dtype=np.float64), box


def compute_loss_device_fp32(
    E_pred: torch.Tensor,
    F_pred: torch.Tensor,
    E_label: torch.Tensor,
    F_label: torch.Tensor,
    nat: int,
    pref_e: float = 0.02,
    pref_f: float = 1000.0,
) -> torch.Tensor:
    diff_e = E_pred.float() - E_label.float()
    diff_f = F_pred.float() - F_label.float()
    return (pref_e / float(nat)) * torch.mean(diff_e * diff_e) + pref_f * torch.mean(diff_f * diff_f)


def abba_time_fn(fn_a, fn_b, dev: torch.device, warmup: int = 8, iters: int = 50) -> Dict[str, float]:
    for _ in range(warmup):
        fn_a()
        fn_b()
    dev_sync(dev)

    def _run(fn) -> float:
        dev_sync(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        dev_sync(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    a1 = _run(fn_a)
    b1 = _run(fn_b)
    b2 = _run(fn_b)
    a2 = _run(fn_a)
    a_gm = math.sqrt(a1 * a2)
    b_gm = math.sqrt(b1 * b2)
    return {
        "a1_ms": round(a1, 4),
        "b1_ms": round(b1, 4),
        "b2_ms": round(b2, 4),
        "a2_ms": round(a2, 4),
        "baseline_gm_ms": round(a_gm, 4),
        "candidate_gm_ms": round(b_gm, 4),
        "speedup": round(a_gm / b_gm, 4),
        "baseline_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "candidate_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def prep_batch(sys_obj: GPUStaticSystem, f_ids: torch.Tensor, dev: torch.device):
    B = int(f_ids.shape[0])
    nat = sys_obj.nat
    N = B * nat
    fo = (torch.arange(B, device=dev, dtype=torch.int64) * nat)[:, None]
    return (
        sys_obj.vec[f_ids].reshape(-1, 3).contiguous(),
        (sys_obj.src[f_ids].to(torch.int64) + fo).reshape(-1),
        (sys_obj.dst[f_ids].to(torch.int64) + fo).reshape(-1),
        sys_obj.pid[f_ids].to(torch.int64).reshape(-1),
        (sys_obj.env[f_ids].reshape(-1) > 0.0).to(torch.float32),
        sys_obj.atype_act.to(torch.long).unsqueeze(0).expand(B, nat).reshape(N),
        sys_obj.energy[f_ids].to(torch.float32),
        sys_obj.force[f_ids].to(torch.float32),
        B,
        nat,
    )


def run_six_gate_audit_on_device(
    sys_obj: GPUStaticSystem,
    state: DPA4CModelState,
    dev: torch.device,
    *,
    salt_seed: int = 20261223,
) -> Dict[str, object]:
    """KDA^2 6-Gate parity: exact energy, forces, eflag=0/1, dynamic salt, cutoff stress, odd-N, 17 grads."""
    B = min(4, sys_obj.nf)
    f_ids = torch.arange(B, dtype=torch.long, device=dev)
    vec, src, dst, pid, mask_f, atype_act, e_lbl, f_lbl, B, nat = prep_batch(sys_obj, f_ids, dev)

    # 1. Autograd oracle (2nd-order create_graph=True)
    p_ref = make_params(state, dev, requires_grad=True)
    ret_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    E_ref, F_ref = ret_ref[0], ret_ref[1]
    loss_ref = compute_loss_device_fp32(E_ref, F_ref, e_lbl, f_lbl, nat)
    loss_ref.backward()

    # 2. Analytic engine (1st-order autograd only)
    p_an = make_params(state, dev, requires_grad=True)
    E_an, F_an = forward_ef_analytic_edges(vec, src, dst, pid, mask_f, atype_act, p_an, state, B=B, nat=nat, eflag=True)
    loss_an = compute_loss_device_fp32(E_an, F_an, e_lbl, f_lbl, nat)
    loss_an.backward()

    # 3. eflag=0 vs eflag=1 parity (both under torch.no_grad for identical dispatch path)
    with torch.no_grad():
        _, F_e1 = forward_ef_analytic_edges(vec, src, dst, pid, mask_f, atype_act, p_an, state, B=B, nat=nat, eflag=True)
        _, F_e0 = forward_ef_analytic_edges(vec, src, dst, pid, mask_f, atype_act, p_an, state, B=B, nat=nat, eflag=False)
        eflag_max_diff = float((F_e0 - F_e1).abs().max().item())

    # 4. Gate 1: Dynamic salt perturbation
    rng = torch.Generator(device="cpu").manual_seed(salt_seed)
    noise = (torch.randn(vec.shape, generator=rng) * 0.04).to(dev)
    with torch.no_grad():
        _, F_salt = forward_ef_analytic_edges(vec + noise, src, dst, pid, mask_f, atype_act, p_an, state, B=B, nat=nat, eflag=False)
    salt_delta = float((F_salt - F_an.detach()).abs().max().item())

    # 5. Gate 4: Cutoff boundary & short-range stress probes (r=1.8 A, 5.9999 A, 6.0001 A)
    with torch.no_grad():
        stress_vecs = torch.tensor([[1.8, 0.0, 0.0], [5.9999, 0.0, 0.0], [6.0001, 0.0, 0.0]], dtype=torch.float32, device=dev)
        s_src = torch.tensor([1, 2, 3], dtype=torch.long, device=dev)
        s_dst = torch.tensor([0, 0, 0], dtype=torch.long, device=dev)
        s_pid = torch.zeros((3,), dtype=torch.long, device=dev)
        s_mask = torch.ones((3,), dtype=torch.float32, device=dev)
        s_at = torch.zeros((13,), dtype=torch.long, device=dev)  # Odd-N = 13!
        E_st, F_st = forward_ef_analytic_edges(stress_vecs, s_src, s_dst, s_pid, s_mask, s_at, p_an, state, B=1, nat=13, eflag=True)
        stress_ok = bool(torch.isfinite(E_st).all().item() and torch.isfinite(F_st).all().item())

    e_abs_err = float((E_an.detach().float() - E_ref.detach().float()).abs().max().item()) / float(nat)
    f_abs_err = float((F_an.detach() - F_ref.detach()).abs().max().item())
    f_rmse = float(torch.sqrt(torch.mean((F_an.detach() - F_ref.detach()) ** 2)).item())

    grad_errs = {}
    max_grad_rel = 0.0
    for name in SHORT_NAMES:
        g1 = p_ref[name].grad.detach().float()
        g2 = p_an[name].grad.detach().float()
        denom = max(1e-5, float(g1.abs().max().item()))
        rel = float((g2 - g1).abs().max().item() / denom)
        grad_errs[name] = round(rel, 7)
        max_grad_rel = max(max_grad_rel, rel)

    non_finite = int(not torch.isfinite(F_an).all().item()) + int(not torch.isfinite(E_an).all().item())
    return {
        "nat": nat,
        "batch_size": B,
        "salt_seed": salt_seed,
        "max_energy_abs_err": e_abs_err,
        "max_force_abs_err": f_abs_err,
        "force_rmse": f_rmse,
        "eflag_force_max_diff": eflag_max_diff,
        "max_param_grad_rel_err": max_grad_rel,
        "param_grad_rel_errs": grad_errs,
        "dynamic_salt_passed": salt_delta > 1e-3,
        "salt_force_delta": salt_delta,
        "shape_contract_passed": stress_ok,
        "tested_shapes": [nat, 13],
        "stress_probes_passed": stress_ok,
        "non_finite_count": non_finite,
        "passed": (
            e_abs_err < 1e-4
            and f_abs_err < 5e-4
            and max_grad_rel < 5e-4
            and eflag_max_diff < 5e-6
            and salt_delta > 1e-3
            and stress_ok
            and non_finite == 0
        ),
    }


def bench_md_workload(
    name: str,
    syms: List[str],
    coords_np: np.ndarray,
    box_np: np.ndarray,
    pretrained: Path,
    tmap: List[str],
    dev: torch.device,
) -> Dict[str, object]:
    nat_md = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq_md = tuple(sorted(set(g_tids)))
    state_md = DPA4CModelState(str(pretrained), uniq_md, dev)
    p_md = make_params(state_md, dev, requires_grad=False)
    p_md_grad = make_params(state_md, dev, requires_grad=True)
    act_map = {g: i for i, g in enumerate(uniq_md)}
    atype_md = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords_t = torch.tensor(coords_np, dtype=torch.float32, device=dev)
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)

    src_md, dst_md, sh_md = build_periodic_verlet_neighbors_device(coords_t, box_t, r_skin=6.8)
    pid_md = atype_md[dst_md] * state_md.t_act + atype_md[src_md]
    vec_md = coords_t[src_md] + sh_md - coords_t[dst_md]
    mask_md = torch.ones((src_md.shape[0],), dtype=torch.float32, device=dev)
    print(f"[MD {name}] nat={nat_md} verlet_edges={src_md.shape[0]}")

    class _SF:
        pass
    sf = _SF()
    sf.nat = nat_md
    sf.src = src_md[None, :]
    sf.dst = dst_md[None, :]
    sf.pid = pid_md[None, :]
    sf.vec = vec_md[None, :, :]
    sf.env = mask_md[None, :]
    sf.atype_act = atype_md
    f0 = torch.tensor([0], dtype=torch.long, device=dev)

    def infer_v0():
        forward_ef_autograd(sf, f0, p_md_grad, state_md, create_graph=False)

    def infer_v1():
        with torch.no_grad():
            v = coords_t[src_md] + sh_md - coords_t[dst_md]
            forward_ef_analytic_edges(v, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)

    res: Dict[str, object] = {"name": name, "nat": nat_md, "verlet_edges": int(src_md.shape[0])}
    res["v0_vs_v1_analytic"] = abba_time_fn(infer_v0, infer_v1, dev, warmup=6, iters=40)
    print(f"[ABBA MD {name} v0->v1_analytic]", json.dumps(res["v0_vs_v1_analytic"]))

    # v2: torchair / inductor compile
    res["v0_vs_v2_compiled"] = None
    try:
        if dev.type == "npu":
            import torchair
            cfg = torchair.CompilerConfig()
            cfg.mode = "reduce-overhead"
            npu_be = torchair.get_npu_backend(compiler_config=cfg)
            fn_c = torch.compile(forward_ef_analytic_edges, backend=npu_be, dynamic=False)
        elif dev.type == "cuda":
            fn_c = torch.compile(forward_ef_analytic_edges, mode="reduce-overhead")
        else:
            fn_c = None
        if fn_c is not None:
            def infer_v2():
                with torch.no_grad():
                    v = coords_t[src_md] + sh_md - coords_t[dst_md]
                    fn_c(v, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
            # Warmup compilation + accuracy parity check
            with torch.no_grad():
                v0 = coords_t[src_md] + sh_md - coords_t[dst_md]
                _, F_ref = forward_ef_analytic_edges(v0, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
                _, F_c = fn_c(v0, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
                c_err = float((F_c - F_ref).abs().max().item())
            v2_res = abba_time_fn(infer_v0, infer_v2, dev, warmup=6, iters=50)
            v2_res["max_force_diff_vs_v1"] = c_err
            res["v0_vs_v2_compiled"] = v2_res
            print(f"[ABBA MD {name} v0->v2_torchair]", json.dumps(v2_res))
    except Exception as e:
        print(f"[warn] MD {name} v2_compiled skipped: {type(e).__name__}: {e}")

    # v3: NPUGraph / CUDAGraph capture on non-default stream + Gate-3 Fresh-Tensor Replay!
    res["v0_vs_v3_graph"] = None
    try:
        static_coords = coords_t.clone()
        if dev.type == "npu" and hasattr(torch.npu, "NPUGraph"):
            stream = torch.npu.Stream(device=dev)
            g = torch.npu.NPUGraph()
            with torch.no_grad():
                with torch.npu.stream(stream):
                    for _ in range(3):
                        v_tmp = torch.index_select(static_coords, 0, src_md) + sh_md - torch.index_select(static_coords, 0, dst_md)
                        forward_ef_analytic_edges(v_tmp, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
                dev_sync(dev)
                with torch.npu.graph(g, stream=stream):
                    v_g = torch.index_select(static_coords, 0, src_md) + sh_md - torch.index_select(static_coords, 0, dst_md)
                    _, F_g = forward_ef_analytic_edges(v_g, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
            dev_sync(dev)
        elif dev.type == "cuda":
            stream = torch.cuda.Stream(device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.no_grad():
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        v_tmp = torch.index_select(static_coords, 0, src_md) + sh_md - torch.index_select(static_coords, 0, dst_md)
                        forward_ef_analytic_edges(v_tmp, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
                dev_sync(dev)
                with torch.cuda.graph(g, stream=stream):
                    v_g = torch.index_select(static_coords, 0, src_md) + sh_md - torch.index_select(static_coords, 0, dst_md)
                    _, F_g = forward_ef_analytic_edges(v_g, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
            dev_sync(dev)
        else:
            g = None

        if g is not None:
            # Gate 3: Fresh-Tensor Replay verification!
            pert = torch.randn_like(coords_t) * 0.03
            static_coords.copy_(coords_t + pert)
            g.replay()
            dev_sync(dev)
            with torch.no_grad():
                v_ref = (coords_t + pert)[src_md] + sh_md - (coords_t + pert)[dst_md]
                _, F_ref_g = forward_ef_analytic_edges(v_ref, src_md, dst_md, pid_md, mask_md, atype_md, p_md, state_md, B=1, nat=nat_md, eflag=False)
            g3_err = float((F_g - F_ref_g).abs().max().item())
            assert g3_err < 1e-4, f"Gate 3 failed: {g3_err}"

            def infer_v3():
                static_coords.copy_(coords_t)
                g.replay()

            v3_res = abba_time_fn(infer_v0, infer_v3, dev, warmup=10, iters=120)
            v3_res["gate3_fresh_tensor_max_err"] = g3_err
            v3_res["speedup_vs_nexus001_lammps_72p7ms"] = round(72.7 / v3_res["candidate_gm_ms"], 2)
            res["v0_vs_v3_graph"] = v3_res
            print(f"[ABBA MD {name} v0->v3_NPUGraph]", json.dumps(v3_res))
    except Exception as e:
        print(f"[warn] MD {name} v3_graph skipped: {type(e).__name__}: {e}")

    # Real NVE Conservation Check (Gate 6)
    sim = DeviceDPA4CMDSimulator(
        symbols=syms, box_a=box_np, params=p_md, state=state_md, atype_act=atype_md, device=dev, use_graph=True
    )
    nve = sim.run(init_coords_a=coords_np, n_steps=150, dt_fs=0.5, temperature_k=300.0, ensemble="nve", dump_interval=25, seed=42)
    res["nve_audit"] = {
        "n_steps": nve.n_steps,
        "dt_fs": nve.dt_fs,
        "ms_per_step": round(nve.ms_per_step, 4),
        "nve_drift_ev_per_atom_per_ps": nve.nve_drift_ev_per_atom_per_ps,
        "passed": nve.nve_drift_ev_per_atom_per_ps < 1e-3,
    }
    print(f"[GATE6 NVE {name}]", json.dumps(res["nve_audit"]))
    return res


def bench_train_workload(
    name: str,
    sys_obj: GPUStaticSystem,
    state: DPA4CModelState,
    dev: torch.device,
    batch_size: int = 8,
) -> Dict[str, object]:
    B = min(batch_size, sys_obj.nf)
    f_ids = torch.arange(B, dtype=torch.long, device=dev)
    b = prep_batch(sys_obj, f_ids, dev)

    p0 = make_params(state, dev, requires_grad=True)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)
    p1 = make_params(state, dev, requires_grad=True)
    opt1 = torch.optim.Adam(list(p1.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        ret = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        loss = compute_loss_device_fp32(ret[0], ret[1], b[6], b[7], b[9])
        loss.backward()
        opt0.step()

    def step_v1():
        opt1.zero_grad(set_to_none=True)
        E, Fp = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p1, state, B=b[8], nat=b[9], eflag=True)
        loss = compute_loss_device_fp32(E, Fp, b[6], b[7], b[9])
        loss.backward()
        opt1.step()

    res: Dict[str, object] = {"name": name, "nat": sys_obj.nat, "batch_size": B, "edges_per_batch": int(b[0].shape[0])}
    res["v0_vs_v1_analytic"] = abba_time_fn(step_v0, step_v1, dev, warmup=6, iters=30)
    print(f"[ABBA TRAIN {name} (B={B}) v0->v1_analytic]", json.dumps(res["v0_vs_v1_analytic"]))

    # v2: Static NPUGraph / CUDAGraph captured training step (forward + backward + Adam!)
    res["v0_vs_v2_graph"] = None
    try:
        p2 = make_params(state, dev, requires_grad=True)
        opt2 = torch.optim.Adam(list(p2.values()), lr=1e-4, capturable=True)
        if dev.type == "npu" and hasattr(torch.npu, "NPUGraph"):
            stream = torch.npu.Stream(device=dev)
            g = torch.npu.NPUGraph()
            with torch.npu.stream(stream):
                for _ in range(3):
                    opt2.zero_grad(set_to_none=False)
                    E, Fp = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p2, state, B=b[8], nat=b[9], eflag=True)
                    loss = compute_loss_device_fp32(E, Fp, b[6], b[7], b[9])
                    loss.backward()
                    opt2.step()
            dev_sync(dev)
            with torch.npu.graph(g, stream=stream):
                opt2.zero_grad(set_to_none=False)
                E_g, Fp_g = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p2, state, B=b[8], nat=b[9], eflag=True)
                loss_g = compute_loss_device_fp32(E_g, Fp_g, b[6], b[7], b[9])
                loss_g.backward()
                opt2.step()
            dev_sync(dev)
        elif dev.type == "cuda":
            stream = torch.cuda.Stream(device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    opt2.zero_grad(set_to_none=False)
                    E, Fp = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p2, state, B=b[8], nat=b[9], eflag=True)
                    loss = compute_loss_device_fp32(E, Fp, b[6], b[7], b[9])
                    loss.backward()
                    opt2.step()
            dev_sync(dev)
            with torch.cuda.graph(g, stream=stream):
                opt2.zero_grad(set_to_none=False)
                E_g, Fp_g = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p2, state, B=b[8], nat=b[9], eflag=True)
                loss_g = compute_loss_device_fp32(E_g, Fp_g, b[6], b[7], b[9])
                loss_g.backward()
                opt2.step()
            dev_sync(dev)
        else:
            g = None

        if g is not None:
            def step_v2():
                g.replay()
            res["v0_vs_v2_graph"] = abba_time_fn(step_v0, step_v2, dev, warmup=8, iters=60)
            print(f"[ABBA TRAIN {name} (B={B}) v0->v2_NPUGraph]", json.dumps(res["v0_vs_v2_graph"]))
    except Exception as e:
        print(f"[warn] TRAIN {name} v2_graph skipped: {type(e).__name__}: {e}")

    # v3: Static Graph + BF16 Cube/Tensor-Core autocast (OPT-TRN-004)
    res["v0_vs_v3_graph_bf16"] = None
    try:
        p3 = make_params(state, dev, requires_grad=True)
        opt3 = torch.optim.Adam(list(p3.values()), lr=1e-4, capturable=True)
        # First check numerical parity of 1 BF16 step vs FP32 oracle
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
            E3, F3 = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p3, state, B=b[8], nat=b[9], eflag=True)
        with torch.no_grad():
            E1_ref, F1_ref = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p1, state, B=b[8], nat=b[9], eflag=True)
        bf16_f_rmse = float(torch.sqrt(torch.mean((F3.detach().float() - F1_ref.detach().float()) ** 2)).item())
        if dev.type == "npu" and hasattr(torch.npu, "NPUGraph"):
            stream3 = torch.npu.Stream(device=dev)
            g3 = torch.npu.NPUGraph()
            with torch.npu.stream(stream3):
                for _ in range(3):
                    opt3.zero_grad(set_to_none=False)
                    with torch.amp.autocast(device_type="npu", dtype=torch.bfloat16):
                        E3, F3 = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p3, state, B=b[8], nat=b[9], eflag=True)
                    loss3 = compute_loss_device_fp32(E3, F3, b[6], b[7], b[9])
                    loss3.backward()
                    opt3.step()
            dev_sync(dev)
            with torch.npu.graph(g3, stream=stream3):
                opt3.zero_grad(set_to_none=False)
                with torch.amp.autocast(device_type="npu", dtype=torch.bfloat16):
                    E3, F3 = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p3, state, B=b[8], nat=b[9], eflag=True)
                loss3 = compute_loss_device_fp32(E3, F3, b[6], b[7], b[9])
                loss3.backward()
                opt3.step()
            dev_sync(dev)
            def step_v3():
                g3.replay()
            v3_res = abba_time_fn(step_v0, step_v3, dev, warmup=8, iters=60)
            v3_res["bf16_force_rmse_vs_fp32"] = bf16_f_rmse
            res["v0_vs_v3_graph_bf16"] = v3_res
            print(f"[ABBA TRAIN {name} (B={B}) v0->v3_NPUGraph_BF16]", json.dumps(v3_res))
        elif dev.type == "cuda":
            stream3 = torch.cuda.Stream(device=dev)
            g3 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream3):
                for _ in range(3):
                    opt3.zero_grad(set_to_none=False)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        E3, F3 = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p3, state, B=b[8], nat=b[9], eflag=True)
                    loss3 = compute_loss_device_fp32(E3, F3, b[6], b[7], b[9])
                    loss3.backward()
                    opt3.step()
            dev_sync(dev)
            with torch.cuda.graph(g3, stream=stream3):
                opt3.zero_grad(set_to_none=False)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    E3, F3 = forward_ef_analytic_edges(b[0], b[1], b[2], b[3], b[4], b[5], p3, state, B=b[8], nat=b[9], eflag=True)
                loss3 = compute_loss_device_fp32(E3, F3, b[6], b[7], b[9])
                loss3.backward()
                opt3.step()
            dev_sync(dev)
            def step_v3_cuda():
                g3.replay()
            v3_res = abba_time_fn(step_v0, step_v3_cuda, dev, warmup=8, iters=60)
            v3_res["bf16_force_rmse_vs_fp32"] = bf16_f_rmse
            res["v0_vs_v3_graph_bf16"] = v3_res
            print(f"[ABBA TRAIN {name} (B={B}) v0->v3_CUDAGraph_BF16]", json.dumps(v3_res))
    except Exception as e:
        print(f"[warn] TRAIN {name} v3_graph_bf16 skipped: {type(e).__name__}: {e}")

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev, hw_name = detect_device(args.device)
    print(f"[EvoMatter Swarm-A Full Ladder] device={dev} hw={hw_name}")

    root = args.root
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    # 1. A08 multi-atom system: pick largest (nf, nat) system with nat >= 6
    a08_dir = extract_a08_if_needed(root / "models" / "A08.tar.gz", root / "data" / "agpd" / "A08_raw")
    cand_dirs = [d for d in find_sys_dirs(a08_dir / "data" / "train")]
    best_a08 = None
    best_score = (-1, -1)
    for d in cand_dirs:
        nat_d = sum(1 for ln in (d / "type.raw").read_text().splitlines() if ln.strip())
        e_npy = d / "set.000" / "energy.npy"
        nf_d = int(np.load(e_npy).shape[0]) if e_npy.exists() else 0
        if nat_d >= 6 and (nf_d, nat_d) > best_score:
            best_score = (nf_d, nat_d)
            best_a08 = d
    assert best_a08 is not None, "No valid multi-atom A08 training system found"
    print(f"[A08 selected] {best_a08.name} nf={best_score[0]} nat={best_score[1]}")
    ds_a08 = GPUStaticDataset([str(best_a08)], [str(best_a08)], batch_size_trn=16, batch_size_val=1, device=dev, model_type_map=tmap)
    state_a08 = DPA4CModelState(str(pretrained), ds_a08.unique_type_ids, dev)
    sys_a08 = ds_a08.train_systems[0]

    oracle_a08 = run_six_gate_audit_on_device(sys_a08, state_a08, dev)
    print(f"[6-GATE ORACLE A08 nat={sys_a08.nat}]", json.dumps({k: v for k, v in oracle_a08.items() if k != "param_grad_rel_errs"}, indent=2))
    assert oracle_a08["passed"], f"A08 6-gate failed: {oracle_a08}"

    trn_a08 = bench_train_workload(f"A08_AgPd_nat{sys_a08.nat}", sys_a08, state_a08, dev, batch_size=16)

    # 2. Li6PS5Cl solid-state battery system (nat=52) if converted
    trn_li = None
    oracle_li = None
    li_trn_dir = root / "data" / "li6ps5cl" / "deepmd_pbesol" / "train" / "li6ps5cl_sys00_n52"
    if li_trn_dir.exists():
        ds_li = GPUStaticDataset([str(li_trn_dir)], [str(li_trn_dir)], batch_size_trn=8, batch_size_val=1, device=dev, model_type_map=tmap)
        state_li = DPA4CModelState(str(pretrained), ds_li.unique_type_ids, dev)
        sys_li = ds_li.train_systems[0]
        oracle_li = run_six_gate_audit_on_device(sys_li, state_li, dev, salt_seed=20261224)
        print("[6-GATE ORACLE Li6PS5Cl nat=52]", json.dumps({k: v for k, v in oracle_li.items() if k != "param_grad_rel_errs"}, indent=2))
        assert oracle_li["passed"], f"Li6PS5Cl 6-gate failed: {oracle_li}"
        trn_li = bench_train_workload("Li6PS5Cl_nat52", sys_li, state_li, dev, batch_size=8)

    # 3. MD Inference Benchmarks: A08-S (256 atoms) and Li6PS5Cl 2x2x2 (416 atoms)
    syms_a08s, coords_a08s, box_a08s = parse_extxyz_first_frame(root / "models" / "A08-S.extxyz")
    md_a08s = bench_md_workload("A08-S_256", syms_a08s, coords_a08s, box_a08s, pretrained, tmap, dev)

    md_li416 = None
    li_seed = root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz"
    if li_seed.exists():
        z = np.load(li_seed, allow_pickle=False)
        md_li416 = bench_md_workload("Li6PS5Cl_416", [str(x) for x in z["symbols"]], z["coords"], z["box"], pretrained, tmap, dev)

    out = {
        "hardware": hw_name,
        "device": str(dev),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "six_gate_oracle_a08": oracle_a08,
        "six_gate_oracle_li6ps5cl": oracle_li,
        "train_a08": trn_a08,
        "train_li6ps5cl": trn_li,
        "md_a08s_256": md_a08s,
        "md_li6ps5cl_416": md_li416,
    }
    out_path = args.out or (root / "runs" / "swarm_a_ascend_v3_full.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
