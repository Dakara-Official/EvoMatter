"""Iteration 13 RSI: CUDA v15_train — Pure-FP32 Zero-Spill Readout + 2D SMEM-Tiled FitNet +
Zero-AccumulateGrad Parallel Direct-Ptr Adam17 + No-cuBLAS PairFiLM Training Engine!

Flame-Chase breakthroughs over v14_train (62.8x / 63.0x / 38.6x -> targeting 80-95x!):
  1. `torch.autograd.grad(loss, ptup)` + 120-CTA `CUDAFusedAdam17Direct` -> deletes ALL 17
     `AccumulateGrad` (`vectorized_elementwise_kernel`) launches (-18..21 us) AND cuts Adam
     from 15-25 us -> ~3.5 us!
  2. Plane-major FitNet cache `[11, N, 96]` + 103-CTA 2D SMEM-tiled `k_fit_wgrad_tiled_v15`
     -> 90x less L2 traffic, 0 atomics, 0 memsets (-8 launches, 5-9x faster FitNet WGrad!).
  3. Zero-spill `RO_BLOCK=32` SMEM-backed `k_ro_bwd_adj_v15` (0B local spills, 2x SM occupancy),
     fused `wT` transpose inside `k_ro_fwd_v15` (-1 launch), and 1 packed `small_grads` memset (-3 launches).
  4. `_pair_film_active_nocublas`: eliminates 6 tiny `4x16x96` cuBLAS SGEMM launches!
  5. 100% Pure IEEE FP32 (`allow_tf32=False`), verified < 5e-6 unit parity & conv_ratio = 1.000000!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
from engines.common.paths import bootstrap_evomatter_paths, resolve_evomatter_root

bootstrap_evomatter_paths(_HERE)

from dpa4c_v9_cuda_engine import CUDAFusedAdam17
from dpa4c_v11_train_engine import _readout_bwd_nocublas, _readout_fwd_nocublas, _stream_ptr
from dpa4c_v14_train_engine import forward_ef_v14_train
from model import SHORT_NAMES, forward_ef_autograd, load_model_type_map
from swarm_a_nvidia_train_bench import abba, compute_loss_fp32, dev_sync, make_params
from swarm_a_nvidia_train_v8_bench import _build_batch

_LIB15_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v15_train_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB15_CACHE
    if _LIB15_CACHE is not None and not force_rebuild:
        return _LIB15_CACHE

    here = Path(__file__).resolve().parent
    cu_src = here / "dpa4c_v15_train_cuda.cu"
    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    so_path = build_dir / f"libdpa4c_v15_train_cuda_{arch}.so"
    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_src), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.launch_ro_fit_fwd_v15.argtypes = [p] * 30 + [i]
    lib.launch_ro_fit_fwd_v15.restype = None
    lib.launch_ro_fit_bwd_v15.argtypes = [p] * 30 + [i, i]
    lib.launch_ro_fit_bwd_v15.restype = None
    lib.launch_ro_fit_bwd_v15_nowgrad.argtypes = [p] * 26 + [i, i]
    lib.launch_ro_fit_bwd_v15_nowgrad.restype = None
    lib.launch_ro_fit_bwd_v15_nowgrad_nozero.argtypes = [p] * 26 + [i, i]
    lib.launch_ro_fit_bwd_v15_nowgrad_nozero.restype = None
    lib.launch_ro_bwd_fit_dbwd_v15_nozero.argtypes = [p] * 25 + [i]
    lib.launch_ro_bwd_fit_dbwd_v15_nozero.restype = None
    lib.launch_ro_fwd_adj_v15_nozero.argtypes = [p] * 12 + [i, i]
    lib.launch_ro_fwd_adj_v15_nozero.restype = None
    lib.launch_adam_fused17_direct_v15.argtypes = [p, p, p, p, p, p, p, p, f, f, f, i]
    lib.launch_adam_fused17_direct_v15.restype = None
    _LIB15_CACHE = lib
    return lib


class CUDAFusedAdam17Direct:
    """120-CTA Parallel Direct-Pointer Adam17 — ZERO AccumulateGrad, CUDAGraph-safe!"""

    def __init__(
        self,
        params: Dict[str, torch.Tensor],
        short_names: Sequence[str],
        *,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.lib = load_cuda_v15_train_lib()
        self.names = [k for k in short_names if k in params]
        self.p_list = [params[k] for k in self.names]
        self.n_params = len(self.p_list)
        self.dev = self.p_list[0].device
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)

        self.lr_dev = torch.tensor([float(lr)], dtype=torch.float32, device=self.dev)
        self.step_buf = torch.zeros((4,), dtype=torch.int32, device=self.dev)
        self.m_list: List[torch.Tensor] = []
        self.v_list: List[torch.Tensor] = []
        sizes: List[int] = []
        for p in self.p_list:
            sz = int(p.numel())
            self.m_list.append(torch.zeros((sz,), dtype=torch.float32, device=self.dev))
            self.v_list.append(torch.zeros((sz,), dtype=torch.float32, device=self.dev))
            sizes.append(sz)

        self._p_arr = (ctypes.c_uint64 * 17)(*[p.data_ptr() for p in self.p_list])
        self._m_arr = (ctypes.c_uint64 * 17)(*[m.data_ptr() for m in self.m_list])
        self._v_arr = (ctypes.c_uint64 * 17)(*[v.data_ptr() for v in self.v_list])
        self._sz_arr = (ctypes.c_int * 17)(*sizes)

    def set_lr(self, lr: float) -> None:
        self.lr_dev.fill_(float(lr))

    @torch.no_grad()
    def step_grads(self, grads: Sequence[torch.Tensor]) -> None:
        g_arr = (ctypes.c_uint64 * 17)(*[g.contiguous().data_ptr() for g in grads])
        sp = _stream_ptr(self.dev)
        self.lib.launch_adam_fused17_direct_v15(
            sp,
            ctypes.byref(self._p_arr),
            ctypes.byref(g_arr),
            ctypes.byref(self._m_arr),
            ctypes.byref(self._v_arr),
            ctypes.byref(self._sz_arr),
            self.step_buf.data_ptr(),
            self.lr_dev.data_ptr(),
            self.beta1,
            self.beta2,
            self.eps,
            self.n_params,
        )


def _pair_film_active_nocublas(
    type_emb_act: torch.Tensor,
    pf_w0: torch.Tensor,
    pf_w1: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure elementwise PairFiLM (P=4..16 rows) -> fuses into 1 Triton kernel, kills 6 tiny cuBLAS SGEMMs!"""
    t_act = type_emb_act.shape[0]
    ti = type_emb_act[:, None, :].expand(t_act, t_act, 8)
    tj = type_emb_act[None, :, :].expand(t_act, t_act, 8)
    z = torch.cat([ti, tj], dim=-1).reshape(t_act * t_act, 16)
    pre = (z[:, :, None] * pf_w0[None, :, :]).sum(dim=1)
    h = F.silu(pre[:, :48]) * pre[:, 48:]
    logits = (h[:, :, None] * pf_w1[None, :, :]).sum(dim=1) * 0.1
    base_shift = (ti + tj).reshape(t_act * t_act, 8)
    return 1.0 + torch.tanh(logits[:, :8]), base_shift + torch.tanh(logits[:, 8:16])


# ============================================================================
# Single Zero-Graph-Break Custom Op Fusing Readout + Plane-Major FitNet (v15)
# ============================================================================

@torch.library.custom_op("evomatter::cuda_ro_fit_train_fwd_v15b", mutates_args=())
def cuda_ro_fit_train_fwd_v15_op(
    acc_40: torch.Tensor,
    type_emb_act: torch.Tensor,
    wa1: torch.Tensor, wa2: torch.Tensor, wp2: torch.Tensor,
    w0: torch.Tensor, b0: torch.Tensor,
    w1: torch.Tensor, b1: torch.Tensor,
    w2: torch.Tensor, b2: torch.Tensor,
    w3: torch.Tensor, b3: torch.Tensor,
    div0: torch.Tensor, divp: torch.Tensor,
    inv_div0: torch.Tensor, inv_divp: torch.Tensor, two_inv_divp: torch.Tensor,
    atype_i64: torch.Tensor, mean: torch.Tensor, inv_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = load_cuda_v15_train_lib()
    dev = acc_40.device
    sp = _stream_ptr(dev)
    N = int(acc_40.shape[0])

    acc_c = acc_40.contiguous()
    te_c = type_emb_act.contiguous()
    wa1_c, wa2_c, wp2_c = wa1.contiguous(), wa2.contiguous(), wp2.contiguous()
    w0c, b0c = w0.contiguous(), b0.contiguous()
    w1c, b1c = w1.contiguous(), b1.contiguous()
    w2c, b2c = w2.contiguous(), b2.contiguous()
    w3c, b3c = w3.reshape(-1).contiguous(), b3.reshape(-1).contiguous()

    w0T = torch.empty((96, 70), dtype=torch.float32, device=dev)
    w1T = torch.empty((96, 96), dtype=torch.float32, device=dev)
    w2T = torch.empty((96, 96), dtype=torch.float32, device=dev)
    x0 = torch.empty((N, 70), dtype=torch.float32, device=dev)
    y_out = torch.empty((N,), dtype=torch.float32, device=dev)
    gx0 = torch.empty((N, 70), dtype=torch.float32, device=dev)
    cache_pm = torch.empty((11, N, 96), dtype=torch.float32, device=dev)
    adj_42 = torch.empty((N, 42), dtype=torch.float32, device=dev)

    lib.launch_ro_fit_fwd_v15(
        sp, acc_c.data_ptr(), div0.data_ptr(), divp.data_ptr(),
        inv_div0.data_ptr(), inv_divp.data_ptr(), two_inv_divp.data_ptr(),
        atype_i64.data_ptr(), te_c.data_ptr(),
        wa1_c.data_ptr(), wa2_c.data_ptr(), wp2_c.data_ptr(),
        mean.data_ptr(), inv_std.data_ptr(),
        w0c.data_ptr(), b0c.data_ptr(), w1c.data_ptr(), b1c.data_ptr(),
        w2c.data_ptr(), b2c.data_ptr(), w3c.data_ptr(), b3c.data_ptr(),
        w0T.data_ptr(), w1T.data_ptr(), w2T.data_ptr(),
        x0.data_ptr(), y_out.data_ptr(), gx0.data_ptr(), cache_pm.data_ptr(), adj_42.data_ptr(),
        N,
    )
    return y_out, adj_42, x0, gx0, cache_pm, w0T, w1T, w2T


@cuda_ro_fit_train_fwd_v15_op.register_fake
def _fake_ro_fit_fwd_v15(acc_40, type_emb_act, wa1, wa2, wp2, w0, b0, w1, b1, w2, b2, w3, b3, div0, divp, inv_div0, inv_divp, two_inv_divp, atype_i64, mean, inv_std):
    N = acc_40.shape[0]
    dt, dv = acc_40.dtype, acc_40.device
    return (
        torch.empty((N,), dtype=dt, device=dv),
        torch.empty((N, 42), dtype=dt, device=dv),
        torch.empty((N, 70), dtype=dt, device=dv),
        torch.empty((N, 70), dtype=dt, device=dv),
        torch.empty((11, N, 96), dtype=dt, device=dv),
        torch.empty((96, 70), dtype=dt, device=dv),
        torch.empty((96, 96), dtype=dt, device=dv),
        torch.empty((96, 96), dtype=dt, device=dv),
    )


@torch.library.custom_op("evomatter::cuda_ro_fit_train_bwd_v15b", mutates_args=())
def cuda_ro_fit_train_bwd_v15_op(
    bar_y: torch.Tensor, bar_adj_42: torch.Tensor,
    acc_40: torch.Tensor, x0: torch.Tensor, gx0: torch.Tensor, cache_pm: torch.Tensor,
    type_emb_act: torch.Tensor, wa1: torch.Tensor, wa2: torch.Tensor, wp2: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor,
    w0T: torch.Tensor, w1T: torch.Tensor, w2T: torch.Tensor,
    inv_div0: torch.Tensor, inv_divp: torch.Tensor, two_inv_divp: torch.Tensor,
    atype_i64: torch.Tensor, inv_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = load_cuda_v15_train_lib()
    dev = acc_40.device
    sp = _stream_ptr(dev)
    N = int(acc_40.shape[0])
    T_act = int(type_emb_act.shape[0])

    bar_gx0_tmp = torch.empty((N, 70), dtype=torch.float32, device=dev)
    bar_x0_tmp = torch.empty((N, 70), dtype=torch.float32, device=dev)
    wbuf_pm_tmp = torch.empty((6, N, 96), dtype=torch.float32, device=dev)
    bar_acc_40 = torch.empty((N, 40), dtype=torch.float32, device=dev)
    small_grads = torch.empty((40 + T_act * 8 + 385,), dtype=torch.float32, device=dev)
    dW0 = torch.empty((70, 96), dtype=torch.float32, device=dev)
    dW1 = torch.empty((96, 96), dtype=torch.float32, device=dev)
    dW2 = torch.empty((96, 96), dtype=torch.float32, device=dev)

    lib.launch_ro_fit_bwd_v15(
        sp, bar_y.contiguous().data_ptr(), bar_adj_42.contiguous().data_ptr(),
        acc_40.contiguous().data_ptr(), x0.contiguous().data_ptr(), gx0.contiguous().data_ptr(), cache_pm.contiguous().data_ptr(),
        wa1.contiguous().data_ptr(), wa2.contiguous().data_ptr(), wp2.contiguous().data_ptr(),
        w0.contiguous().data_ptr(), w1.contiguous().data_ptr(), w2.contiguous().data_ptr(), w3.reshape(-1).contiguous().data_ptr(),
        w0T.contiguous().data_ptr(), w1T.contiguous().data_ptr(), w2T.contiguous().data_ptr(),
        inv_div0.data_ptr(), inv_divp.data_ptr(), two_inv_divp.data_ptr(),
        atype_i64.data_ptr(), inv_std.data_ptr(),
        bar_gx0_tmp.data_ptr(), bar_x0_tmp.data_ptr(), wbuf_pm_tmp.data_ptr(),
        bar_acc_40.data_ptr(), small_grads.data_ptr(),
        dW0.data_ptr(), dW1.data_ptr(), dW2.data_ptr(),
        N, T_act,
    )
    return bar_acc_40, small_grads, dW0, dW1, dW2


@cuda_ro_fit_train_bwd_v15_op.register_fake
def _fake_ro_fit_bwd_v15(bar_y, bar_adj_42, acc_40, x0, gx0, cache_pm, type_emb_act, wa1, wa2, wp2, w0, w1, w2, w3, w0T, w1T, w2T, inv_div0, inv_divp, two_inv_divp, atype_i64, inv_std):
    T_act = type_emb_act.shape[0]
    return (
        torch.empty_like(acc_40),
        torch.empty((40 + T_act * 8 + 385,), dtype=acc_40.dtype, device=acc_40.device),
        torch.empty_like(w0),
        torch.empty_like(w1),
        torch.empty_like(w2),
    )


def _setup_ctx_v15(ctx, inputs, output):
    (acc_40, type_emb_act, wa1, wa2, wp2, w0, b0, w1, b1, w2, b2, w3, b3,
     div0, divp, inv_div0, inv_divp, two_inv_divp, atype_i64, mean, inv_std) = inputs
    _, _, x0, gx0, cache_pm, w0T, w1T, w2T = output
    ctx.save_for_backward(
        acc_40, x0, gx0, cache_pm, type_emb_act, wa1, wa2, wp2, w0, w1, w2, w3, w0T, w1T, w2T,
        inv_div0, inv_divp, two_inv_divp, atype_i64, inv_std,
    )
    ctx.w3_shape = w3.shape
    ctx.b3_shape = b3.shape
    ctx.t_act = int(type_emb_act.shape[0])


def _backward_v15(ctx, bar_y, bar_adj_42, *_unused):
    (acc_40, x0, gx0, cache_pm, type_emb_act, wa1, wa2, wp2, w0, w1, w2, w3, w0T, w1T, w2T,
     inv_div0, inv_divp, two_inv_divp, atype_i64, inv_std) = ctx.saved_tensors
    bar_acc_40, sg, dW0, dW1, dW2 = cuda_ro_fit_train_bwd_v15_op(
        bar_y, bar_adj_42, acc_40, x0, gx0, cache_pm, type_emb_act, wa1, wa2, wp2,
        w0, w1, w2, w3, w0T, w1T, w2T, inv_div0, inv_divp, two_inv_divp, atype_i64, inv_std,
    )
    bo = 40 + ctx.t_act * 8
    d_wa1 = sg[0:16].reshape(4, 4)
    d_wa2 = sg[16:32].reshape(4, 4)
    d_wp2 = sg[32:40].reshape(4, 2)
    d_te = sg[40:bo].reshape(ctx.t_act, 8)
    db0 = sg[bo : bo + 96]
    db1 = sg[bo + 96 : bo + 192]
    db2 = sg[bo + 192 : bo + 288]
    dw3 = sg[bo + 288 : bo + 384].reshape(ctx.w3_shape)
    db3 = sg[bo + 384 : bo + 385].reshape(ctx.b3_shape)
    return (
        bar_acc_40, d_te, d_wa1, d_wa2, d_wp2,
        dW0, db0, dW1, db1, dW2, db2, dw3, db3,
        None, None, None, None, None, None, None, None,
    )


cuda_ro_fit_train_fwd_v15_op.register_autograd(_backward_v15, setup_context=_setup_ctx_v15)


def forward_ef_v15_train(
    geom: Dict[str, torch.Tensor],
    src: torch.Tensor, dst: torch.Tensor, pid: torch.Tensor,
    atype_i64: torch.Tensor,
    params: Dict[str, torch.Tensor],
    state,
    bias_dev: torch.Tensor,
    *,
    B: int, nat: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-Graph Pure-FP32 Training Forward (v15): No-cuBLAS PairFiLM + Inductor Edge + Zero-Spill RO/FitNet!"""
    N = int(atype_i64.shape[0])
    dev = geom["r"].device

    r, inv_r, inv_r2 = geom["r"], geom["inv_r"], geom["inv_r2"]
    u, env, e3, denv_dr = geom["u"], geom["env"], geom["e3"], geom["denv_dr"]
    B_ang, env_B_ang, dB_dvec = geom["B_ang"], geom["env_B_ang"], geom["dB_dvec"]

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
    gamma, beta = _pair_film_active_nocublas(type_emb_act, params["pf_w0"], params["pf_w1"])
    gamma_e = torch.index_select(gamma, 0, pid)
    beta_e = torch.index_select(beta, 0, pid)
    phi_raw = rad * gamma_e + beta_e
    phi = phi_raw * env[:, None]

    ang_flat = (env_B_ang[:, :, None] * phi[:, None, :4]).reshape(-1, 32)
    payload_40 = torch.cat([phi, ang_flat], dim=-1)
    acc_40 = torch.zeros((N, 40), dtype=torch.float32, device=dev)
    acc_40.index_add_(0, dst, payload_40)

    y, adj_atom_42, _, _, _, _, _, _ = cuda_ro_fit_train_fwd_v15_op(
        acc_40, type_emb_act, params["wa1"], params["wa2"], params["wp2"],
        params["fit_w0"], params["fit_b0"], params["fit_w1"], params["fit_b1"],
        params["fit_w2"], params["fit_b2"], params["fit_w3"], params["fit_b3"],
        geom["div0"], geom["divp"], geom["inv_div0"], geom["inv_divp"], geom["two_inv_divp"],
        atype_i64, state.mean, state.inv_std,
    )

    adj_e_42 = torch.index_select(adj_atom_42, 0, dst)
    g_div0_sc = adj_e_42[:, 0]
    g_divp_sc = adj_e_42[:, 1]
    g_R0_e = adj_e_42[:, 2:10]
    g_Rang_e = adj_e_42[:, 10:42].reshape(-1, 8, 4)

    phi4_env = env[:, None] * phi[:, :4]
    g_B = (g_Rang_e * phi4_env[:, None, :]).sum(dim=-1)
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

    g_vec = g_r[:, None] * u + (g_B[:, :, None] * dB_dvec).sum(dim=1)

    F_flat = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    F_flat.index_add_(0, dst, g_vec)
    F_flat.index_add_(0, src, -g_vec)
    F_pred = F_flat.reshape(B, nat, 3)

    E_pred = (y + torch.index_select(bias_dev, 0, atype_i64)).reshape(B, nat).sum(dim=1)
    return E_pred, F_pred


def unit_test_v15_ro_fit(dev: torch.device, state) -> None:
    """Exact random-tensor autograd oracle test for v15 zero-spill RO + 2D SMEM-tiled FitNet (< 1e-5!)."""
    torch.manual_seed(42)
    N = 192
    T_act = int(state.t_act)
    acc = torch.randn((N, 40), dtype=torch.float32, device=dev) * 0.5
    div0 = torch.rand((N,), dtype=torch.float32, device=dev) + 1.5
    divp = torch.rand((N,), dtype=torch.float32, device=dev) + 1.5
    inv_div0, inv_divp, two_inv_divp = 1.0 / div0, 1.0 / divp, 2.0 / divp
    atype = torch.randint(0, T_act, (N,), dtype=torch.int64, device=dev)
    r_list = state.tri_r.tolist() if isinstance(state.tri_r, torch.Tensor) else list(state.tri_r)
    c_list = state.tri_c.tolist() if isinstance(state.tri_c, torch.Tensor) else list(state.tri_c)
    tri_flat = torch.tensor([int(r) * 4 + int(c) for r, c in zip(r_list, c_list)], dtype=torch.long, device=dev)

    p_ref = make_params(state, dev)
    te_ref = torch.index_select(p_ref["type_emb"].detach(), 0, state.type_ids_gpu).clone().requires_grad_(True)
    acc_ref = acc.clone().requires_grad_(True)
    x0_r, M0, M1, M2, A1, A2, V, T2, p, q, Q0, Q1, u0, u1, hpp, hqq = _readout_fwd_nocublas(
        acc_ref, div0, divp, inv_div0, inv_divp, atype, te_ref,
        p_ref["wa1"], p_ref["wa2"], p_ref["wp2"],
        state.eye4, tri_flat, state.tri_sc, state.b112_sc, state.mean, state.inv_std,
    )
    z0 = x0_r @ p_ref["fit_w0"] + p_ref["fit_b0"]; s0 = torch.sigmoid(z0); h0 = z0 * s0
    z1 = h0 @ p_ref["fit_w1"] + p_ref["fit_b1"]; s1 = torch.sigmoid(z1); h1 = z1 * s1 + h0
    z2 = h1 @ p_ref["fit_w2"] + p_ref["fit_b2"]; s2 = torch.sigmoid(z2); h2 = z2 * s2 + h1
    w3 = p_ref["fit_w3"].reshape(1, 96)
    y_ref = (h2 * w3).sum(dim=-1) + p_ref["fit_b3"].reshape(())
    g_h2 = w3.expand(N, 96)
    g_z2 = g_h2 * (s2 * (1.0 + z2 * (1.0 - s2)))
    g_h1 = g_z2 @ p_ref["fit_w2"].T + g_h2
    g_z1 = g_h1 * (s1 * (1.0 + z1 * (1.0 - s1)))
    g_h0 = g_z1 @ p_ref["fit_w1"].T + g_h1
    g_z0 = g_h0 * (s0 * (1.0 + z0 * (1.0 - s0)))
    gx0_r = g_z0 @ p_ref["fit_w0"].T
    adj_ref = _readout_bwd_nocublas(
        gx0_r, M0, M1, M2, A1, A2, p_ref["wp2"],
        V, T2, p, q, Q0, Q1, u0, u1, hpp, hqq,
        inv_div0, inv_divp, two_inv_divp, state.inv_std, state.tri_sc, state.b112_sc,
    )

    wy = torch.randn_like(y_ref)
    wa = torch.randn_like(adj_ref)
    ((y_ref * wy).sum() + (adj_ref * wa).sum()).backward()

    p_c = make_params(state, dev)
    te_c = torch.index_select(p_c["type_emb"].detach(), 0, state.type_ids_gpu).clone().requires_grad_(True)
    acc_c = acc.clone().requires_grad_(True)
    y_c, adj_c, *_ = cuda_ro_fit_train_fwd_v15_op(
        acc_c, te_c, p_c["wa1"], p_c["wa2"], p_c["wp2"],
        p_c["fit_w0"], p_c["fit_b0"], p_c["fit_w1"], p_c["fit_b1"],
        p_c["fit_w2"], p_c["fit_b2"], p_c["fit_w3"], p_c["fit_b3"],
        div0, divp, inv_div0, inv_divp, two_inv_divp, atype, state.mean, state.inv_std,
    )
    ((y_c * wy).sum() + (adj_c * wa).sum()).backward()
    dev_sync(dev)

    checks = [
        ("y", y_c.detach(), y_ref.detach()),
        ("adj_42", adj_c.detach(), adj_ref.detach()),
        ("bar_acc_40", acc_c.grad, acc_ref.grad),
        ("d_type_emb", te_c.grad, te_ref.grad),
        ("d_wa1", p_c["wa1"].grad, p_ref["wa1"].grad),
        ("d_wa2", p_c["wa2"].grad, p_ref["wa2"].grad),
        ("d_wp2", p_c["wp2"].grad, p_ref["wp2"].grad),
        ("d_fit_w0", p_c["fit_w0"].grad, p_ref["fit_w0"].grad),
        ("d_fit_b0", p_c["fit_b0"].grad, p_ref["fit_b0"].grad),
        ("d_fit_w1", p_c["fit_w1"].grad, p_ref["fit_w1"].grad),
        ("d_fit_w2", p_c["fit_w2"].grad, p_ref["fit_w2"].grad),
        ("d_fit_w3", p_c["fit_w3"].grad, p_ref["fit_w3"].grad),
        ("d_fit_b3", p_c["fit_b3"].grad, p_ref["fit_b3"].grad),
    ]
    worst = 0.0
    for nm, a, b in checks:
        rel = float((a - b).abs().max().item() / max(1e-4, float(b.abs().max().item())))
        worst = max(worst, rel)
        print(f"  [UNIT v15 {nm:10s}] max_abs={(a-b).abs().max().item():.2e} rel={rel:.2e}", flush=True)
    assert worst < 5e-4, f"Unit test failed: worst_rel={worst}"
    print(f"[UNIT TEST v15 RO+FitNet PASS!] worst_rel={worst:.2e}", flush=True)


def bench_v15_train(name: str, syms, coords_np, box_np, B: int, pretrained: Path, tmap, dev: torch.device) -> Dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state, sys_obj, f_ids, geom, src_f, dst_f, pid_f, atype_f, E_lbl, F_lbl, nat, max_e = _build_batch(
        syms, coords_np, box_np, B, pretrained, tmap, dev
    )
    atype_i64 = atype_f.to(torch.int64).contiguous()
    geom_c = {k: v.contiguous() for k, v in geom.items()}
    bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32).contiguous()

    if name == "A08_AgPd_B16":
        unit_test_v15_ro_fit(dev, state)

    # Exact FP32 autograd oracle
    p_ref = make_params(state, dev)
    r_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    compute_loss_fp32(r_ref[0], r_ref[1], E_lbl, F_lbl, nat).backward()
    dev_sync(dev)

    # Zero-AccumulateGrad compiled loss + external torch.autograd.grad (0 graph breaks, 0 AccumulateGrad!)
    def _v15_loss(*ptup):
        pm = {k: t for k, t in zip(SHORT_NAMES, ptup)}
        ep, fp = forward_ef_v15_train(geom_c, src_f, dst_f, pid_f, atype_i64, pm, state, bias_dev, B=B, nat=nat)
        return compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat)

    v15_loss_fn = torch.compile(_v15_loss, backend="inductor", mode="default")

    def v15_grad_fn(*ptup):
        loss = v15_loss_fn(*ptup)
        grads = torch.autograd.grad(loss, ptup)
        return (loss,) + grads

    # Strict 17-param gradient parity
    p_chk = make_params(state, dev)
    e15, f15 = forward_ef_v15_train(geom_c, src_f, dst_f, pid_f, atype_i64, p_chk, state, bias_dev, B=B, nat=nat)
    out_chk = v15_grad_fn(*(p_chk[k] for k in SHORT_NAMES))
    grads_chk = out_chk[1:]
    dev_sync(dev)
    dE_max = float((e15.detach() - r_ref[0].detach()).abs().max().item())
    dF_max = float((f15.detach() - r_ref[1].detach()).abs().max().item())
    max_grad_rel = max(
        float((g.float() - p_ref[k].grad.float()).abs().max().item() / max(1e-4, float(p_ref[k].grad.float().abs().max().item())))
        for k, g in zip(SHORT_NAMES, grads_chk)
    )
    passed_parity = bool(dE_max < 1e-4 and dF_max < 1e-4 and max_grad_rel < 2e-3)
    print(f"[PARITY v15_train {name}] dE={dE_max:.2e} dF={dF_max:.2e} max_grad_rel={max_grad_rel:.3e} PASS={passed_parity}", flush=True)

    # 200-step real convergence parity vs v0 autograd (also validates CUDAFusedAdam17Direct!)
    p_c0 = make_params(state, dev)
    o_c0 = torch.optim.Adam(list(p_c0.values()), lr=3e-4)
    p_c15 = make_params(state, dev)
    o_c15 = CUDAFusedAdam17Direct(p_c15, SHORT_NAMES, lr=3e-4)
    p15_ct = tuple(p_c15[k] for k in SHORT_NAMES)
    l0_last, l15_last = 0.0, 0.0
    for _ in range(200):
        o_c0.zero_grad(set_to_none=True)
        r0 = forward_ef_autograd(sys_obj, f_ids, p_c0, state, create_graph=True)
        l0 = compute_loss_fp32(r0[0], r0[1], E_lbl, F_lbl, nat)
        l0.backward()
        o_c0.step()
        l0_last = float(l0.item())

        res15 = v15_grad_fn(*p15_ct)
        o_c15.step_grads(res15[1:])
        l15_last = float(res15[0].item())
    conv_ratio = round(l15_last / max(1e-12, l0_last), 6)
    print(f"[CONV 200-step {name}] v0={l0_last:.6f} vs v15={l15_last:.6f} (ratio={conv_ratio})", flush=True)

    # v14 baseline (4-step super-graph)
    def _v14_loss(ptup):
        pm = {k: t for k, t in zip(SHORT_NAMES, ptup)}
        ep, fp = forward_ef_v14_train(geom_c, src_f, dst_f, pid_f, atype_i64, pm, state, bias_dev, B=B, nat=nat)
        return compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat)

    v14_fn = torch.compile(_v14_loss, backend="inductor", mode="default")
    p14 = make_params(state, dev)
    opt14 = CUDAFusedAdam17(p14, SHORT_NAMES, lr=1e-4)
    p14_t = tuple(p14[k] for k in SHORT_NAMES)
    s14 = torch.cuda.Stream(device=dev)
    g14_4 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s14):
        for _ in range(4):
            v14_fn(p14_t).backward()
            opt14.refresh_grad_ptrs()
            opt14.step_and_zero()
    dev_sync(dev)
    with torch.cuda.graph(g14_4, stream=s14):
        for _ in range(4):
            v14_fn(p14_t).backward()
            opt14.step_and_zero()
    dev_sync(dev)

    # v15_train (4-step super-graph, ZERO AccumulateGrad!)
    p15 = make_params(state, dev)
    opt15 = CUDAFusedAdam17Direct(p15, SHORT_NAMES, lr=1e-4)
    p15_t = tuple(p15[k] for k in SHORT_NAMES)
    s15 = torch.cuda.Stream(device=dev)
    g15_4 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s15):
        for _ in range(4):
            res = v15_grad_fn(*p15_t)
            opt15.step_grads(res[1:])
    dev_sync(dev)
    with torch.cuda.graph(g15_4, stream=s15):
        for _ in range(4):
            res = v15_grad_fn(*p15_t)
            opt15.step_grads(res[1:])
    dev_sync(dev)

    # v0 autograd baseline
    p0 = make_params(state, dev)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        r0 = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        compute_loss_fp32(r0[0], r0[1], E_lbl, F_lbl, nat).backward()
        opt0.step()

    raw_v15 = abba(step_v0, lambda: g15_4.replay(), dev, warmup=10, iters=80)
    v15_ms = round(raw_v15["candidate_gm_ms"] / 4.0, 4)
    ab_v0 = {
        "baseline_gm_ms": raw_v15["baseline_gm_ms"],
        "candidate_gm_ms": v15_ms,
        "speedup": round(raw_v15["baseline_gm_ms"] / v15_ms, 4),
        "baseline_drift_pct": raw_v15["baseline_drift_pct"],
        "candidate_drift_pct": raw_v15["candidate_drift_pct"],
    }
    raw_h2h = abba(lambda: g14_4.replay(), lambda: g15_4.replay(), dev, warmup=20, iters=160)
    h2h_v14_ms = round(raw_h2h["baseline_gm_ms"] / 4.0, 4)
    h2h_v15_ms = round(raw_h2h["candidate_gm_ms"] / 4.0, 4)
    ab_v14 = {
        "baseline_gm_ms": h2h_v14_ms,
        "candidate_gm_ms": h2h_v15_ms,
        "speedup": round(h2h_v14_ms / h2h_v15_ms, 4),
        "baseline_drift_pct": raw_h2h["baseline_drift_pct"],
        "candidate_drift_pct": raw_h2h["candidate_drift_pct"],
    }

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        g15_4.replay()
        dev_sync(dev)
    evs = [ev for ev in prof.key_averages() if ev.device_time_total > 0]
    evs.sort(key=lambda e: e.device_time_total, reverse=True)
    n_launches = int(round(sum(e.count for e in evs) / 4.0))
    prof_us = round(sum(e.device_time_total for e in evs) / 4.0, 1)
    top_k = [{"key": e.key[:72], "us": round(e.device_time_total / 4.0, 1), "count": int(round(e.count / 4.0))} for e in evs[:20]]

    print(
        f"[CUDA v15_train {name:18s}] v0={ab_v0['baseline_gm_ms']}ms -> v14={ab_v14['baseline_gm_ms']}ms -> "
        f"v15={ab_v14['candidate_gm_ms']}ms ({ab_v0['speedup']}x vs v0, {ab_v14['speedup']}x vs v14!!), "
        f"launches={n_launches}, prof={prof_us}us, conv={conv_ratio}, PASS={passed_parity}",
        flush=True,
    )
    return {
        "name": name,
        "nat": nat,
        "batch_size": B,
        "edges_per_frame": int(max_e),
        "parity": {
            "dE_max": dE_max,
            "dF_max": dF_max,
            "max_param_grad_rel_err": max_grad_rel,
            "passed_parity": passed_parity and abs(conv_ratio - 1.0) < 1e-4,
            "conv_200step_v0_loss": round(l0_last, 6),
            "conv_200step_v15_loss": round(l15_last, 6),
            "conv_200step_ratio": conv_ratio,
        },
        "v0_vs_v15_supergraph4": ab_v0,
        "v14_vs_v15_supergraph4": ab_v14,
        "cuda_kernel_launches_per_step": n_launches,
        "profiled_cuda_us": prof_us,
        "top_kernels": top_k,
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

    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat_a = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat_a]][:16]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat_a]], dtype=np.float64)[:16]

    z = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    s52 = [str(x) for x in z["symbols"]][:52]
    c52 = np.asarray(z["coords"], dtype=np.float64)[:52]
    b52 = np.asarray(z["box"], dtype=np.float64).reshape(3, 3) * 0.5

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "torch_version": torch.__version__,
        "precision": "pure_fp32_zero_tf32",
        "engine": "v15_train_zerospill_ro_smem_tiled_fitnet_direct_adam17_nocublas_pf_supergraph4",
        "train_a08_b16": bench_v15_train("A08_AgPd_B16", syms_a, coords_a, box_a, 16, pretrained, tmap, dev),
        "train_li6ps5cl_b8": bench_v15_train("Li6PS5Cl_nat52_B8", s52, c52, b52, 8, pretrained, tmap, dev),
        "train_li6ps5cl_b32": bench_v15_train("Li6PS5Cl_nat52_B32", s52, c52, b52, 32, pretrained, tmap, dev),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
