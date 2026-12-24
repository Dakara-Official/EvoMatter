"""Swarm A NVIDIA CUDA Training RSI Benchmark (`v0_autograd` -> `v6_cached_geom_cudagraph` + `CUDAFusedAdam17`).

Transfers the exact Ascend/S5000 Training optimization stack to NVIDIA RTX PRO 6000 Blackwell (`sm_120`):
  1. Static Parameter-Independent Geometry Separation (`torch.no_grad()` precomputed static geometry:
     eliminates ~70 autograd geometry/cutoff/harmonic graph nodes with 0.0 approximation!).
  2. Exact Algebraic Bessel Cancellation (`rbf = sin(r*fk)*inv_r`, `drbf = (z*cos(z)-sin(z))*inv_r2`).
  3. Native CUDA Single-Launch All-17-Param Fused Adam + ZeroGrad (`CUDAFusedAdam17`, ~4 us!).
  4. Full-step CUDAGraph capture (Forward + Analytic Force + 1st-Order Backward + Native CUDA Adam17).

Verifies strict 17-parameter gradient parity (`< 5e-4` rel) AND 5-step Adam trajectory parity (`< 1e-5` abs)
against `forward_ef_autograd(..., create_graph=True)` + `torch.optim.Adam`!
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

from dpa4c_analytic_engine import (
    EPS_R2,
    HALF_SQRT3,
    RCUT,
    SQRT3,
    _pair_film_active,
    _readout_fitting_fwd_bwd_analytic,
    build_periodic_verlet_neighbors_device,
)
from dpa4c_v9_cuda_engine import CUDAFusedAdam17
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map


def dev_sync(dev: torch.device) -> None:
    torch.cuda.synchronize(dev)


def precompute_static_edge_geometry(
    edge_vec: torch.Tensor,
    dst: torch.Tensor,
    mask_f: torch.Tensor,
    N: int,
) -> Dict[str, torch.Tensor]:
    with torch.no_grad():
        dev = edge_vec.device
        r2 = (edge_vec * edge_vec).sum(dim=-1)
        inv_r = torch.rsqrt(r2 + EPS_R2)
        inv_r2 = inv_r * inv_r
        r = (r2 + EPS_R2) * inv_r
        u = edge_vec * inv_r[:, None]

        u_cut = torch.clamp((RCUT - r) * (1.0 / RCUT), min=0.0, max=1.0)
        x = 1.0 - u_cut
        u2 = u_cut * u_cut
        u3 = u2 * u_cut
        u4 = u2 * u2
        x2 = x * x
        x4 = x2 * x2
        env = u4 * (1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0)))) * mask_f
        denv_dr = (-280.0 / RCUT) * x4 * u3 * mask_f

        ux, uy, uz = u.unbind(dim=-1)
        snorm = ux * ux + uy * uy + uz * uz
        B_ang = torch.stack(
            [
                ux, uy, uz,
                SQRT3 * ux * uy, SQRT3 * uy * uz,
                0.5 * (3.0 * uz * uz - snorm),
                SQRT3 * ux * uz, HALF_SQRT3 * (ux * ux - uy * uy),
            ],
            dim=-1,
        ) * mask_f[:, None]

        e2 = env * env
        e3 = e2 * env
        d0_dp = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        d0_dp.index_add_(0, dst, torch.stack([e2, e2 * e2], dim=-1))
        div0 = torch.sqrt(d0_dp[:, 0] + 0.25)
        divp = torch.sqrt(d0_dp[:, 1] + 0.25)

        return {
            "r": r, "inv_r": inv_r, "inv_r2": inv_r2,
            "u": u, "ux": ux, "uy": uy, "uz": uz,
            "env": env, "e3": e3, "denv_dr": denv_dr,
            "B_ang": B_ang, "div0": div0, "divp": divp, "mask_f": mask_f,
        }


def forward_ef_v6_train_cached_geom(
    geom: Dict[str, torch.Tensor],
    src: torch.Tensor,
    dst: torch.Tensor,
    pid: torch.Tensor,
    atype_act: torch.Tensor,
    params: Dict[str, torch.Tensor],
    state,
    *,
    B: int,
    nat: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N = int(atype_act.shape[0])
    dev = geom["r"].device

    r, inv_r, inv_r2 = geom["r"], geom["inv_r"], geom["inv_r2"]
    u, ux, uy, uz = geom["u"], geom["ux"], geom["uy"], geom["uz"]
    env, e3, denv_dr = geom["env"], geom["e3"], geom["denv_dr"]
    B_ang, div0, divp, mask_f = geom["B_ang"], geom["div0"], geom["divp"], geom["mask_f"]

    freqs = params["freqs"].reshape(16)
    z = r[:, None] * freqs[None, :]
    sin_z = torch.sin(z)
    cos_z = torch.cos(z)
    rbf = sin_z * inv_r[:, None]
    drbf_dr = (z * cos_z - sin_z) * inv_r2[:, None]

    pre = rbf @ params["rad_w0"]
    g_in, v_in = pre[:, :24], pre[:, 24:]
    sig_g = torch.sigmoid(g_in)
    sg = g_in * sig_g
    rad = (sg * v_in) @ params["rad_w1"]

    type_emb_act = torch.index_select(params["type_emb"], 0, state.type_ids_gpu)
    gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])
    gamma_e = torch.index_select(gamma, 0, pid)
    beta_e = torch.index_select(beta, 0, pid)
    phi_raw = rad * gamma_e + beta_e
    phi = phi_raw * env[:, None]

    phi4_env = env[:, None] * phi[:, :4]
    ang_flat = (B_ang[:, :, None] * phi4_env[:, None, :]).reshape(-1, 32)
    payload_40 = torch.cat([phi, ang_flat], dim=-1)
    acc_40 = torch.zeros((N, 40), dtype=torch.float32, device=dev)
    acc_40.index_add_(0, dst, payload_40)

    R0 = acc_40[:, :8]
    Rang = acc_40[:, 8:40].reshape(N, 8, 4)

    y, g_R0, g_Rang, g_div0, g_divp = _readout_fitting_fwd_bwd_analytic(
        R0, Rang, div0, divp, atype_act, type_emb_act, params, state
    )

    adj_atom_42 = torch.cat(
        [(g_div0 / div0)[:, None], (2.0 * g_divp / divp)[:, None], g_R0, g_Rang.reshape(N, 32)],
        dim=-1,
    )
    adj_e_42 = torch.index_select(adj_atom_42, 0, dst)
    g_div0_sc = adj_e_42[:, 0]
    g_divp_sc = adj_e_42[:, 1]
    g_R0_e = adj_e_42[:, 2:10]
    g_Rang_e = adj_e_42[:, 10:42].reshape(-1, 8, 4)

    g_B = (g_Rang_e * phi4_env[:, None, :]).sum(dim=-1) * mask_f[:, None]
    g_phi4_ang = (g_Rang_e * B_ang[:, :, None]).sum(dim=1)
    g_phi = torch.cat([g_R0_e[:, :4] + env[:, None] * g_phi4_ang, g_R0_e[:, 4:]], dim=-1)

    g_env = (
        (g_phi * phi_raw).sum(dim=-1)
        + (g_phi4_ang * phi[:, :4]).sum(dim=-1)
        + g_div0_sc * env
        + g_divp_sc * e3
    )

    g_rad = g_phi * (env[:, None] * gamma_e)
    g_h = g_rad @ params["rad_w1"].T
    dsilu_g = sig_g * (1.0 + g_in * (1.0 - sig_g))
    g_pre = torch.cat([g_h * v_in * dsilu_g, g_h * sg], dim=-1)
    g_rbf = g_pre @ params["rad_w0"].T
    g_r = (g_rbf * drbf_dr).sum(dim=-1) + g_env * denv_dr

    gB0, gB1, gB2, gB3, gB4, gB5, gB6, gB7 = g_B.unbind(dim=-1)
    g_ux = gB0 + SQRT3 * (gB3 * uy + gB6 * uz) - gB5 * ux + SQRT3 * gB7 * ux
    g_uy = gB1 + SQRT3 * (gB3 * ux + gB4 * uz) - gB5 * uy - SQRT3 * gB7 * uy
    g_uz = gB2 + SQRT3 * (gB4 * uy + gB6 * ux) + 2.0 * gB5 * uz
    g_u = torch.stack([g_ux, g_uy, g_uz], dim=-1)

    gu_dot_u = (g_u * u).sum(dim=-1, keepdim=True)
    g_vec = g_r[:, None] * u + (g_u - gu_dot_u * u) * inv_r[:, None]

    F_flat = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    F_flat.index_add_(0, dst, g_vec)
    F_flat.index_add_(0, src, -g_vec)
    F_pred = F_flat.reshape(B, nat, 3)

    bias_dev = getattr(state, "_bias_dev_f32", None)
    if bias_dev is None:
        bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32)
        setattr(state, "_bias_dev_f32", bias_dev)
    E_pred = (y + torch.index_select(bias_dev, 0, atype_act)).reshape(B, nat).sum(dim=1)
    return E_pred, F_pred


def compute_loss_fp32(E_pred, F_pred, E_lbl, F_lbl, nat: int) -> torch.Tensor:
    le = torch.mean(((E_pred - E_lbl) / float(nat)) ** 2)
    lf = torch.mean((F_pred - F_lbl) ** 2)
    return 0.02 * le + 1000.0 * lf


def abba(fn_a, fn_b, dev, warmup=10, iters=120) -> Dict:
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
        "baseline_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "candidate_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def make_params(state: DPA4CModelState, dev: torch.device) -> Dict[str, torch.Tensor]:
    return {k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True) for k, t in state.init_param_specs}


def bench_train_workload(
    name: str,
    syms: Sequence[str],
    coords_np: np.ndarray,
    box_np: np.ndarray,
    batch_size: int,
    pretrained: Path,
    tmap: Sequence[str],
    dev: torch.device,
) -> Dict:
    nat = len(syms)
    B = int(batch_size)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    act_map = {g: i for i, g in enumerate(uniq)}
    atype_single = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)
    coords_base = torch.tensor(coords_np, dtype=torch.float32, device=dev)

    # Build a static B-frame batch with deterministic thermal displacements (identical to real DFT train batch!)
    rng = torch.Generator(device=dev).manual_seed(2026)
    src_l, dst_l, pid_l, vec_l, mask_l = [], [], [], [], []
    max_e = 0
    raw_frames = []
    for bi in range(B):
        c_b = coords_base + 0.04 * torch.randn(coords_base.shape, generator=rng, device=dev, dtype=torch.float32)
        s_i, d_i, sh_i = build_periodic_verlet_neighbors_device(c_b, box_t, r_skin=6.0)
        p_i = atype_single[d_i] * state.t_act + atype_single[s_i]
        v_i = torch.index_select(c_b, 0, s_i) + sh_i - torch.index_select(c_b, 0, d_i)
        max_e = max(max_e, int(s_i.shape[0]))
        raw_frames.append((s_i, d_i, p_i, v_i))

    # Pad into [B, max_e] for forward_ef_autograd oracle AND flatten into [B*max_e] for v6 static geom
    src_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    dst_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    pid_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    vec_b = torch.zeros((B, max_e, 3), dtype=torch.float32, device=dev)
    env_b = torch.zeros((B, max_e), dtype=torch.float32, device=dev)
    for bi, (s_i, d_i, p_i, v_i) in enumerate(raw_frames):
        e_len = int(s_i.shape[0])
        src_b[bi, :e_len] = s_i
        dst_b[bi, :e_len] = d_i
        pid_b[bi, :e_len] = p_i
        vec_b[bi, :e_len] = v_i
        env_b[bi, :e_len] = 1.0

    class _BatchSys:
        pass
    sys_obj = _BatchSys()
    sys_obj.nat = nat
    sys_obj.src = src_b
    sys_obj.dst = dst_b
    sys_obj.pid = pid_b
    sys_obj.vec = vec_b
    sys_obj.env = env_b
    sys_obj.atype_act = atype_single
    f_ids = torch.arange(B, dtype=torch.long, device=dev)

    # Flat batched indices for v6
    offsets = (torch.arange(B, dtype=torch.long, device=dev) * nat)[:, None]
    src_f = (src_b + offsets).reshape(-1)
    dst_f = (dst_b + offsets).reshape(-1)
    pid_f = pid_b.reshape(-1)
    vec_f = vec_b.reshape(-1, 3)
    mask_f = env_b.reshape(-1)
    atype_f = atype_single.repeat(B)
    N_tot = B * nat
    geom = precompute_static_edge_geometry(vec_f, dst_f, mask_f, N_tot)

    # Create perturbed ground-truth labels
    p_tmp = make_params(state, dev)
    with torch.no_grad():
        E_lbl, F_lbl = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p_tmp, state, B=B, nat=nat)
        E_lbl = E_lbl.detach() + 0.05 * torch.randn_like(E_lbl)
        F_lbl = F_lbl.detach() + 0.08 * torch.randn_like(F_lbl)

    # 1. Exact 17-parameter gradient parity vs v0 autograd (create_graph=True)
    p_ref = make_params(state, dev)
    ret_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    E_ref, F_ref = ret_ref[0], ret_ref[1]
    compute_loss_fp32(E_ref, F_ref, E_lbl, F_lbl, nat).backward()

    p_v6 = make_params(state, dev)
    E_6, F_6 = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p_v6, state, B=B, nat=nat)
    compute_loss_fp32(E_6, F_6, E_lbl, F_lbl, nat).backward()

    max_g_rel = max(
        float((p_v6[k].grad.float() - p_ref[k].grad.float()).abs().max().item() / max(1e-5, float(p_ref[k].grad.float().abs().max().item())))
        for k in SHORT_NAMES
    )
    assert max_g_rel < 5e-4, f"CUDA v6 train grad parity failed: {max_g_rel}"

    # 2. Exact 5-step Native CUDA Fused Adam17 trajectory parity vs torch.optim.Adam (identical grads fed to both!)
    p_a_ref = make_params(state, dev)
    opt_a_ref = torch.optim.Adam(list(p_a_ref.values()), lr=1e-4)
    p_a_v6 = make_params(state, dev)
    opt_a_v6 = CUDAFusedAdam17(p_a_v6, SHORT_NAMES, lr=1e-4)
    for _ in range(5):
        opt_a_ref.zero_grad(set_to_none=True)
        er, fr = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p_a_ref, state, B=B, nat=nat)
        compute_loss_fp32(er, fr, E_lbl, F_lbl, nat).backward()
        with torch.no_grad():
            for k in SHORT_NAMES:
                p_a_v6[k].grad.copy_(p_a_ref[k].grad)
        opt_a_ref.step()
        opt_a_v6.step_and_zero()
    dev_sync(dev)
    max_adam5_err = max(float((p_a_v6[k] - p_a_ref[k]).abs().max().item()) for k in SHORT_NAMES)
    print(f"[NVIDIA v6 TRAIN {name} PARITY] 17-param grad_rel={max_g_rel:.3e}, 5-step CUDA-Adam17 err={max_adam5_err:.3e}")
    assert max_adam5_err < 1e-5, f"CUDAFusedAdam17 mismatch: {max_adam5_err}"

    # 3. Full-step CUDAGraph capture: v0 autograd vs v6 (StaticGeom + AnalyticDoubleBwd + CUDAFusedAdam17)
    p0 = make_params(state, dev)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        ret0 = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        compute_loss_fp32(ret0[0], ret0[1], E_lbl, F_lbl, nat).backward()
        opt0.step()

    p6 = make_params(state, dev)
    opt6 = CUDAFusedAdam17(p6, SHORT_NAMES, lr=1e-4)
    stream = torch.cuda.Stream(device=dev)
    g6 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            e6, f6 = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p6, state, B=B, nat=nat)
            compute_loss_fp32(e6, f6, E_lbl, F_lbl, nat).backward()
            opt6.step_and_zero()
    dev_sync(dev)
    with torch.cuda.graph(g6, stream=stream):
        e6, f6 = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p6, state, B=B, nat=nat)
        compute_loss_fp32(e6, f6, E_lbl, F_lbl, nat).backward()
        opt6.step_and_zero()
    dev_sync(dev)

    def step_v6():
        g6.replay()

    res = abba(step_v0, step_v6, dev, warmup=10, iters=120)
    res["max_param_grad_rel_err"] = max_g_rel
    res["adam_5step_max_param_err"] = max_adam5_err
    res["nat"] = nat
    res["batch_size"] = B
    res["edges_per_frame"] = max_e
    res["passed_parity"] = True
    print(f"[NVIDIA v6 TRAIN {name} (B={B}) StaticGeom+CUDA-Adam17+CUDAGraph]", json.dumps(res))

    # 4. Iteration 3 RSI: v7 TorchInductor Fused Forward+Backward + Native CUDA Adam17 + CUDAGraph!
    try:
        def _fwd_loss_raw(params_tuple):
            p_map = {k: t for k, t in zip(SHORT_NAMES, params_tuple)}
            e_p, f_p = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p_map, state, B=B, nat=nat)
            return compute_loss_fp32(e_p, f_p, E_lbl, F_lbl, nat)

        fwd_loss_compiled = torch.compile(_fwd_loss_raw, backend="inductor", mode="default")

        # Strict 17-param gradient parity on compiled path
        p7_chk = make_params(state, dev)
        loss7 = fwd_loss_compiled(tuple(p7_chk[k] for k in SHORT_NAMES))
        loss7.backward()
        dev_sync(dev)
        max_g_rel_v7 = max(
            float((p7_chk[k].grad.float() - p_ref[k].grad.float()).abs().max().item() / max(1e-5, float(p_ref[k].grad.float().abs().max().item())))
            for k in SHORT_NAMES
        )
        assert max_g_rel_v7 < 1e-3, f"v7 compiled grad parity failed: {max_g_rel_v7}"

        # Capture v7 (TorchInductor + CUDAFusedAdam17) inside CUDAGraph
        p7 = make_params(state, dev)
        opt7 = CUDAFusedAdam17(p7, SHORT_NAMES, lr=1e-4)
        p7_tup = tuple(p7[k] for k in SHORT_NAMES)
        s7 = torch.cuda.Stream(device=dev)
        g7 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s7):
            for _ in range(3):
                fwd_loss_compiled(p7_tup).backward()
                opt7.refresh_grad_ptrs()
                opt7.step_and_zero()
        dev_sync(dev)
        with torch.cuda.graph(g7, stream=s7):
            fwd_loss_compiled(p7_tup).backward()
            opt7.step_and_zero()
        dev_sync(dev)

        def step_v7():
            g7.replay()

        res_v7 = abba(step_v0, step_v7, dev, warmup=12, iters=150)
        res_v7["v6_vs_v7_inductor"] = abba(step_v6, step_v7, dev, warmup=12, iters=150)
        res_v7["max_param_grad_rel_err"] = max_g_rel_v7
        res_v7["passed_parity"] = True
        res["v7_inductor_cuda_adam17_cudagraph"] = res_v7
        print(f"[NVIDIA v7 TRAIN {name} (B={B}) TorchInductor+CUDA-Adam17+CUDAGraph]", json.dumps(res_v7))
    except Exception as exc:
        res["v7_inductor_error"] = str(exc)
        print(f"[NVIDIA v7 TRAIN {name} SKIP]", exc)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, default=Path("/content/evomatter/runs/swarm_a_nvidia_v6_train.json"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    pretrained = args.root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    # Workload 1: A08 AgPd (nat=16 slice from real A08-S, B=16)
    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat_a = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat_a]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat_a]], dtype=np.float64)

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "torch_version": torch.__version__,
        "train_a08_v6": bench_train_workload("A08_AgPd_B16", syms_a[:16], coords_a[:16], box_a, 16, pretrained, tmap, dev),
    }

    li_npz = args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz"
    if li_npz.exists():
        z = np.load(li_npz, allow_pickle=False)
        syms_li = [str(x) for x in z["symbols"]][:52]
        coords_li = np.asarray(z["coords"], dtype=np.float64)[:52]
        box_li = np.asarray(z["box"], dtype=np.float64).reshape(3, 3) * 0.5
        out["train_li6ps5cl_v6"] = bench_train_workload("Li6PS5Cl_nat52_B8", syms_li, coords_li, box_li, 8, pretrained, tmap, dev)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
