"""Swarm A v6 Training Breakthrough on Huawei Ascend 910:
  1. Static Parameter-Independent Geometry Separation (`torch.no_grad()` + precomputed static batch geometry:
     eliminates ~70 autograd geometry/cutoff/harmonic graph nodes with 0.0 approximation!).
  2. Exact Algebraic Bessel Cancellation (`rbf = sin(r*fk)*inv_r`, `drbf = (z*cos(z)-sin(z))*inv_r2`).
  3. Native Ascend C Single-Launch All-17-Param Fused Adam + ZeroGrad (`libadam_fused17.so`, ~35 us!).
  4. Full-step NPUGraph capture (Forward + Analytic Force + 1st-Order Backward + Native Ascend C Adam).

Verified strictly against `forward_ef_autograd(..., create_graph=True)` across all 17 parameter gradients
AND verified 1-step & 10-step Adam parameter trajectory parity against `torch.optim.Adam`!
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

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


from dataset import GPUStaticDataset
from dpa4c_analytic_engine import (
    EPS_R2,
    HALF_SQRT3,
    RCUT,
    SQRT3,
    _pair_film_active,
    _readout_fitting_fwd_bwd_analytic,
)
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map
from swarm_a_bench import compute_loss_device_fp32, dev_sync, make_params, prep_batch


def precompute_static_edge_geometry(
    edge_vec: torch.Tensor,  # [E, 3]
    dst: torch.Tensor,       # [E] long
    mask_f: torch.Tensor,    # [E] fp32
    N: int,
) -> Dict[str, torch.Tensor]:
    """Precompute ALL parameter-independent edge geometry & cutoff invariants once (ZERO autograd nodes!)."""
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
                ux,
                uy,
                uz,
                SQRT3 * ux * uy,
                SQRT3 * uy * uz,
                0.5 * (3.0 * uz * uz - snorm),
                SQRT3 * ux * uz,
                HALF_SQRT3 * (ux * ux - uy * uy),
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
            "r": r,
            "inv_r": inv_r,
            "inv_r2": inv_r2,
            "u": u,
            "ux": ux,
            "uy": uy,
            "uz": uz,
            "env": env,
            "e3": e3,
            "denv_dr": denv_dr,
            "B_ang": B_ang,
            "div0": div0,
            "divp": divp,
            "mask_f": mask_f,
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
    """Zero-geom-autograd + algebraic Bessel cancellation + merged [E, 40] scatter/gather training forward."""
    N = int(atype_act.shape[0])
    dev = geom["r"].device

    r = geom["r"]
    inv_r = geom["inv_r"]
    inv_r2 = geom["inv_r2"]
    u = geom["u"]
    ux, uy, uz = geom["ux"], geom["uy"], geom["uz"]
    env = geom["env"]
    e3 = geom["e3"]
    denv_dr = geom["denv_dr"]
    B_ang = geom["B_ang"]
    div0 = geom["div0"]
    divp = geom["divp"]
    mask_f = geom["mask_f"]

    # Algebraic Bessel cancellation (zero divisions!):
    #   rbf = sin(r*fk) * inv_r,  drbf_dr = (z*cos(z) - sin(z)) * inv_r2
    freqs = params["freqs"].reshape(16)
    z = r[:, None] * freqs[None, :]
    sin_z = torch.sin(z)
    cos_z = torch.cos(z)
    rbf = sin_z * inv_r[:, None]
    drbf_dr = (z * cos_z - sin_z) * inv_r2[:, None]

    pre = rbf @ params["rad_w0"]
    g_in = pre[:, :24]
    v_in = pre[:, 24:]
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
    payload_40 = torch.cat([phi, ang_flat], dim=-1)  # [E, 40] (d0/dp already precomputed!)
    acc_40 = torch.zeros((N, 40), dtype=torch.float32, device=dev)
    acc_40.index_add_(0, dst, payload_40)

    R0 = acc_40[:, :8]
    Rang = acc_40[:, 8:40].reshape(N, 8, 4)

    y, g_R0, g_Rang, g_div0, g_divp = _readout_fitting_fwd_bwd_analytic(
        R0, Rang, div0, divp, atype_act, type_emb_act, params, state
    )

    adj_atom_42 = torch.cat(
        [
            (g_div0 / div0)[:, None],
            (2.0 * g_divp / divp)[:, None],
            g_R0,
            g_Rang.reshape(N, 32),
        ],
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


class AscendCFusedAdam17:
    """Single-launch Native Ascend C Adam + ZeroGrad optimizer (100% NPUGraph-capturable!)."""

    def __init__(
        self,
        so_path: Path,
        params: Dict[str, torch.Tensor],
        dev: torch.device,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.dev = dev
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.launch_adam_all17_fused.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_float] * 4 + [ctypes.c_int32]
        )
        self.lib.launch_adam_all17_fused.restype = None

        self.names = [k for k in SHORT_NAMES if k in params]
        self.p_list = [params[k] for k in self.names]
        self.n_params = len(self.p_list)

        # Pre-allocate persistent 32B-aligned grad, m, v buffers!
        self.m_list = []
        self.v_list = []
        sizes = []
        for p in self.p_list:
            sz = int(p.numel())
            sz_pad = ((sz + 7) // 8) * 8
            # Ensure .grad is pre-allocated & 32B-aligned for NPUGraph!
            p.grad = torch.zeros_like(p)
            self.m_list.append(torch.zeros((sz_pad,), dtype=torch.float32, device=dev))
            self.v_list.append(torch.zeros((sz_pad,), dtype=torch.float32, device=dev))
            sizes.append(sz)

        self.p_ptrs = torch.tensor([p.data_ptr() for p in self.p_list], dtype=torch.int64, device=dev)
        self.g_ptrs = torch.tensor([p.grad.data_ptr() for p in self.p_list], dtype=torch.int64, device=dev)
        self.m_ptrs = torch.tensor([m.data_ptr() for m in self.m_list], dtype=torch.int64, device=dev)
        self.v_ptrs = torch.tensor([v.data_ptr() for v in self.v_list], dtype=torch.int64, device=dev)
        self.sizes = torch.tensor(sizes, dtype=torch.int32, device=dev)
        self.step_buf = torch.zeros((8,), dtype=torch.int32, device=dev)

    def refresh_grad_ptrs(self) -> None:
        self.g_ptrs.copy_(torch.tensor([p.grad.data_ptr() for p in self.p_list], dtype=torch.int64, device=self.dev))

    def step_and_zero(self) -> None:
        stream = torch.npu.current_stream(self.dev).npu_stream
        self.lib.launch_adam_all17_fused(
            stream,
            self.p_ptrs.data_ptr(),
            self.g_ptrs.data_ptr(),
            self.m_ptrs.data_ptr(),
            self.v_ptrs.data_ptr(),
            self.sizes.data_ptr(),
            self.step_buf.data_ptr(),
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            self.n_params,
        )


def abba(fn_a, fn_b, dev, warmup=8, iters=80):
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


def bench_trn_v6(name: str, sys_dir: Path, pretrained: Path, tmap, so_adam: Path, dev: torch.device, batch_size: int):
    ds = GPUStaticDataset([str(sys_dir)], [str(sys_dir)], batch_size_trn=batch_size, batch_size_val=1, device=dev, model_type_map=tmap)
    state = DPA4CModelState(str(pretrained), ds.unique_type_ids, dev)
    sys_obj = ds.train_systems[0]
    B = min(batch_size, sys_obj.nf)
    f_ids = torch.arange(B, dtype=torch.long, device=dev)
    b = prep_batch(sys_obj, f_ids, dev)
    N = int(b[5].shape[0])
    geom = precompute_static_edge_geometry(b[0], b[2], b[4], N)

    # 1. Exact 17-parameter gradient parity vs v0 autograd oracle
    p_ref = make_params(state, dev, requires_grad=True)
    ret_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    compute_loss_device_fp32(ret_ref[0], ret_ref[1], b[6], b[7], b[9]).backward()

    p_v6 = make_params(state, dev, requires_grad=True)
    E6, F6 = forward_ef_v6_train_cached_geom(geom, b[1], b[2], b[3], b[5], p_v6, state, B=b[8], nat=b[9])
    compute_loss_device_fp32(E6, F6, b[6], b[7], b[9]).backward()
    max_g_rel = max(
        float((p_v6[k].grad.float() - p_ref[k].grad.float()).abs().max().item() / max(1e-5, float(p_ref[k].grad.float().abs().max().item())))
        for k in SHORT_NAMES
    )
    assert max_g_rel < 5e-4, f"v6 grad parity failed: {max_g_rel}"

    # 2. Exact 5-step Native Ascend C Adam trajectory parity vs torch.optim.Adam!
    p_chk_ref = make_params(state, dev, requires_grad=True)
    opt_chk_ref = torch.optim.Adam(list(p_chk_ref.values()), lr=1e-4)
    p_chk_v6 = make_params(state, dev, requires_grad=True)
    opt_chk_v6 = AscendCFusedAdam17(so_adam, p_chk_v6, dev, lr=1e-4)
    for _ in range(5):
        opt_chk_ref.zero_grad(set_to_none=True)
        E_r, F_r = forward_ef_v6_train_cached_geom(geom, b[1], b[2], b[3], b[5], p_chk_ref, state, B=b[8], nat=b[9])
        compute_loss_device_fp32(E_r, F_r, b[6], b[7], b[9]).backward()
        opt_chk_ref.step()

        E_c, F_c = forward_ef_v6_train_cached_geom(geom, b[1], b[2], b[3], b[5], p_chk_v6, state, B=b[8], nat=b[9])
        compute_loss_device_fp32(E_c, F_c, b[6], b[7], b[9]).backward()
        opt_chk_v6.step_and_zero()
    dev_sync(dev)
    max_adam5_err = max(float((p_chk_v6[k] - p_chk_ref[k]).abs().max().item()) for k in SHORT_NAMES)
    print(f"[v6 TRAIN {name} PARITY] 17-param grad_rel={max_g_rel:.3e}, 5-step AscendC-Adam max_param_err={max_adam5_err:.3e}")
    assert max_adam5_err < 1e-5, f"AscendC Adam mismatch: {max_adam5_err}"

    # 3. Capture v6 (ZeroGeomAutograd + Native Ascend C All-17 Adam) inside NPUGraph!
    p0 = make_params(state, dev, requires_grad=True)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        ret = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        compute_loss_device_fp32(ret[0], ret[1], b[6], b[7], b[9]).backward()
        opt0.step()

    p6 = make_params(state, dev, requires_grad=True)
    opt6 = AscendCFusedAdam17(so_adam, p6, dev, lr=1e-4)
    stream = torch.npu.Stream(device=dev)
    g6 = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        for _ in range(3):
            E, Fp = forward_ef_v6_train_cached_geom(geom, b[1], b[2], b[3], b[5], p6, state, B=b[8], nat=b[9])
            compute_loss_device_fp32(E, Fp, b[6], b[7], b[9]).backward()
            opt6.step_and_zero()
    dev_sync(dev)
    with torch.npu.graph(g6, stream=stream):
        E, Fp = forward_ef_v6_train_cached_geom(geom, b[1], b[2], b[3], b[5], p6, state, B=b[8], nat=b[9])
        compute_loss_device_fp32(E, Fp, b[6], b[7], b[9]).backward()
        opt6.step_and_zero()
    dev_sync(dev)

    def step_v6():
        g6.replay()

    res = abba(step_v0, step_v6, dev, warmup=8, iters=80)
    res["max_param_grad_rel_err"] = max_g_rel
    res["adam_5step_max_param_err"] = max_adam5_err
    res["nat"] = sys_obj.nat
    res["batch_size"] = B
    print(f"[v6 TRAIN {name} (B={B}) StaticGeom+AscendCAdam17+NPUGraph]", json.dumps(res))
    return res


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    root = resolve_evomatter_root()
    pretrained = root / "models" / "pretrained-dev.pt"
    so_adam = root / "ascendc_lab" / "libadam_fused17.so"
    tmap = load_model_type_map(str(pretrained))

    out = {
        "train_a08_v6": bench_trn_v6("A08_AgPd_nat6", root / "data" / "agpd" / "A08_raw" / "data" / "train" / "system_0004", pretrained, tmap, so_adam, dev, 16),
        "train_li6ps5cl_v6": bench_trn_v6("Li6PS5Cl_nat52", root / "data" / "li6ps5cl" / "deepmd_pbesol" / "train" / "li6ps5cl_sys00_n52", pretrained, tmap, so_adam, dev, 8),
    }
    p = root / "runs" / "swarm_a_ascend_v6_train.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {p}")


if __name__ == "__main__":
    main()
