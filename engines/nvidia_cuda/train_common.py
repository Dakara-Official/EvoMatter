"""Shared Native CUDA Training Helpers (`engines/nvidia_cuda/train_common.py`).

Clean, self-contained Python training infrastructure for EvoMatter's production CUDA training
engine (`dpa4c_v22_train_engine.py`, backed by `dpa4c_v22_train_cuda.cu`), with ZERO imports
from legacy `v8..v21` modules:
  - `load_cuda_v22_train_lib`: compiles & loads the unified `libdpa4c_v22_train_cuda_<arch>.so`
    shared library exposing all 23 active training, Direct-Adam17, and device-scheduled loader APIs.
  - `_stream_ptr`, `dev_sync`: CUDA stream handle & synchronization helpers.
  - `precompute_static_edge_geometry`, `precompute_v8_static_geometry`: exact algebraic
    parameter-independent geometry & spherical-harmonic Jacobian `dB_dvec[E, 8, 3]` precomputation.
  - `ensure_sorted_dst_batch`, `pad_batch_exact_zero_sorted`, `_pack_system_slab_pool`:
    sorted-destination packing and 16B-aligned multi-system GPU slab pools for CUDAGraphs.
  - `CUDAFusedAdam17Direct`: 120-CTA parallel direct-pointer all-17-parameter fused Adam.
  - `compute_loss_fp32`, `make_params`, `abba`, `_build_batch`: parity & benchmark helpers.
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allow lightweight CPU/CI imports without PyTorch installed
    torch = None  # type: ignore[assignment]

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
from engines.common.paths import bootstrap_evomatter_paths

bootstrap_evomatter_paths(_HERE)

from dpa4c_analytic_engine import (
    EPS_R2,
    HALF_SQRT3,
    RCUT,
    SQRT3,
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from infer_common import _no_grad, _require_torch, compile_or_load_cuda_so
from model import DPA4CModelState

_LIB22_CACHE: Optional[ctypes.CDLL] = None


def _stream_ptr(dev: torch.device) -> int:
    """Return raw `cudaStream_t` pointer for the active PyTorch CUDA stream."""
    _require_torch()
    return int(torch.cuda.current_stream(dev).cuda_stream)


def dev_sync(dev: torch.device) -> None:
    """Synchronize the given CUDA device."""
    _require_torch()
    torch.cuda.synchronize(dev)


def load_cuda_v22_train_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load the single self-contained `libdpa4c_v22_train_cuda_<arch>.so`."""
    global _LIB22_CACHE
    if _LIB22_CACHE is not None and not force_rebuild:
        return _LIB22_CACHE

    lib = compile_or_load_cuda_so(
        "dpa4c_v22_train_cuda.cu",
        force_rebuild=force_rebuild,
        verbose_ptxas=True,
    )
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

    # Core v18 fused forward / loss / 2nd-order backward launchers
    lib.launch_pair_film_fwd_and_zero_v18.argtypes = [p] * 14 + [p, i] * 10 + [i]
    lib.launch_edge_fwd_v18.argtypes = [p] * 15 + [i, i]
    lib.launch_ro_fit_fwd_v18.argtypes = [p] * 30 + [i]
    lib.launch_edge_force_fwd_v18.argtypes = [p] * 21 + [i, i]
    lib.launch_loss_and_grad_v18.argtypes = [p] * 13 + [i, i]
    lib.launch_force_bwd_rad_v18.argtypes = [p] * 15 + [i]
    lib.launch_force_bwd_adj_v18.argtypes = [p] * 20 + [i, i]
    lib.launch_edge_bwd_v18.argtypes = [p] * 16 + [i, i]

    # Large-E (no RBF cache) and large-P (>32) fallback launchers
    lib.launch_edge_fwd_v17_nozero.argtypes = [p] * 14 + [i, i]
    lib.launch_edge_force_fwd_v17_nozero.argtypes = [p] * 22 + [i, i]
    lib.launch_force_bwd_rad_v17_nozero.argtypes = [p] * 15 + [i]
    lib.launch_edge_bwd_v17.argtypes = [p] * 18 + [i, i]
    lib.launch_pair_film_bwd_v17.argtypes = [p] * 11 + [i, i]

    # Mid-N RO-Bwd + Fit-DBwd & 120-CTA Direct-Ptr Fused Adam17
    lib.launch_ro_bwd_fit_dbwd_v15_nozero.argtypes = [p] * 25 + [i]
    lib.launch_adam_fused17_direct_v15.argtypes = [p, p, p, p, p, p, p, p, f, f, f, i]

    # Aux-stream Split-N FitNet WGrad & zero-copy device-scheduled batch loader
    lib.launch_fit_wgrad_split_v18_nozero.argtypes = [p] * 8 + [i]
    lib.launch_load_batch_and_sched_v19.argtypes = [p] * 9 + [i] * 5 + [f] * 6

    # v21 4-lane RO-Fwd-Adj, 768-thr Pair-FiLM Bwd & SMEM Force-Bwd-Adj
    lib.launch_ro_fwd_adj_v21.argtypes = [p] * 12 + [i, i]
    lib.launch_pair_film_bwd_v21.argtypes = [p] * 11 + [i, i]
    lib.launch_force_bwd_adj_v21.argtypes = [p] * 20 + [i, i]

    # v22 4-lane RO-Bwd-Adj, FitNet Double-Bwd & low-SMEM contention-free Edge-Bwd
    lib.launch_ro_bwd_adj_v22.argtypes = [p] * 14 + [i]
    lib.launch_fit_double_bwd_v22.argtypes = [p] * 13 + [i]
    lib.launch_edge_bwd_v22.argtypes = [p] * 16 + [i, i]

    for fn_name in (
        "launch_pair_film_fwd_and_zero_v18",
        "launch_edge_fwd_v18",
        "launch_ro_fit_fwd_v18",
        "launch_edge_force_fwd_v18",
        "launch_loss_and_grad_v18",
        "launch_force_bwd_rad_v18",
        "launch_force_bwd_adj_v18",
        "launch_edge_bwd_v18",
        "launch_edge_fwd_v17_nozero",
        "launch_edge_force_fwd_v17_nozero",
        "launch_force_bwd_rad_v17_nozero",
        "launch_edge_bwd_v17",
        "launch_pair_film_bwd_v17",
        "launch_ro_bwd_fit_dbwd_v15_nozero",
        "launch_adam_fused17_direct_v15",
        "launch_fit_wgrad_split_v18_nozero",
        "launch_load_batch_and_sched_v19",
        "launch_ro_fwd_adj_v21",
        "launch_pair_film_bwd_v21",
        "launch_force_bwd_adj_v21",
        "launch_ro_bwd_adj_v22",
        "launch_fit_double_bwd_v22",
        "launch_edge_bwd_v22",
    ):
        getattr(lib, fn_name).restype = None

    _LIB22_CACHE = lib
    return lib


class CUDAFusedAdam17Direct:
    """120-CTA Parallel Direct-Pointer All-17-Parameter Fused Adam — ZERO AccumulateGrad, CUDAGraph-safe!"""

    def __init__(
        self,
        params: Dict[str, torch.Tensor],
        short_names: Sequence[str],
        *,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        _require_torch()
        self.lib = load_cuda_v22_train_lib()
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

    @_no_grad()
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


def precompute_static_edge_geometry(
    edge_vec: torch.Tensor,
    dst: torch.Tensor,
    mask_f: torch.Tensor,
    N: int,
) -> Dict[str, torch.Tensor]:
    """Precompute parameter-independent edge distances, cutoffs, spherical harmonics, and divisors."""
    _require_torch()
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


def precompute_v8_static_geometry(
    edge_vec: torch.Tensor,
    dst: torch.Tensor,
    mask_f: torch.Tensor,
    N: int,
) -> Dict[str, torch.Tensor]:
    """Precompute ALL static geometry INCLUDING exact Jacobian `dB_dvec[E, 8, 3]` (0.0 approximation!)."""
    geom = precompute_static_edge_geometry(edge_vec, dst, mask_f, N)
    with torch.no_grad():
        u = geom["u"]
        ux, uy, uz = geom["ux"], geom["uy"], geom["uz"]
        inv_r = geom["inv_r"]
        env = geom["env"]
        B_ang = geom["B_ang"]
        mask = geom["mask_f"]

        z0 = torch.zeros_like(ux)
        o1 = torch.ones_like(ux)
        dB_du = torch.stack(
            [
                torch.stack([o1, z0, z0], dim=-1),
                torch.stack([z0, o1, z0], dim=-1),
                torch.stack([z0, z0, o1], dim=-1),
                torch.stack([SQRT3 * uy, SQRT3 * ux, z0], dim=-1),
                torch.stack([z0, SQRT3 * uz, SQRT3 * uy], dim=-1),
                torch.stack([-ux, -uy, 2.0 * uz], dim=-1),
                torch.stack([SQRT3 * uz, z0, SQRT3 * ux], dim=-1),
                torch.stack([SQRT3 * ux, -SQRT3 * uy, z0], dim=-1),
            ],
            dim=1,
        )  # [E, 8, 3]
        dot_u = (dB_du * u[:, None, :]).sum(dim=-1, keepdim=True)
        dB_dvec = (dB_du - dot_u * u[:, None, :]) * (inv_r * mask)[:, None, None]

        geom["dB_dvec"] = dB_dvec.contiguous()
        geom["env_B_ang"] = (env[:, None] * B_ang).contiguous()
        geom["inv_div0"] = (1.0 / geom["div0"]).contiguous()
        geom["inv_divp"] = (1.0 / geom["divp"]).contiguous()
        geom["two_inv_divp"] = (2.0 / geom["divp"]).contiguous()
    return geom


def ensure_sorted_dst_batch(
    geom: Dict[str, torch.Tensor],
    src_f: torch.Tensor,
    dst_f: torch.Tensor,
    pid_f: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guarantee non-decreasing `dst` order so Hillis-Steele warp-segmented scatter is 100% exact."""
    _require_torch()
    dst_i32 = dst_f.to(torch.int32).contiguous()
    src_i32 = src_f.to(torch.int32).contiguous()
    pid_i32 = pid_f.to(torch.int32).contiguous()
    if dst_i32.numel() <= 1 or bool(torch.all(dst_i32[1:] >= dst_i32[:-1]).item()):
        return {k: v.contiguous() for k, v in geom.items()}, src_i32, dst_i32, pid_i32
    perm = torch.argsort(dst_i32, stable=True)
    edge_keys = {"r", "inv_r", "inv_r2", "u", "env", "e3", "denv_dr", "B_ang", "env_B_ang", "dB_dvec"}
    g_out = {k: (v.index_select(0, perm).contiguous() if k in edge_keys else v.contiguous()) for k, v in geom.items()}
    return (
        g_out,
        src_i32.index_select(0, perm).contiguous(),
        dst_i32.index_select(0, perm).contiguous(),
        pid_i32.index_select(0, perm).contiguous(),
    )


def pad_batch_exact_zero_sorted(
    geom: Dict[str, torch.Tensor],
    src_f: torch.Tensor,
    dst_f: torch.Tensor,
    pid_f: torch.Tensor,
    E_pad: int,
    nat_total: int,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort by `dst` and append exact-zero-contribution dummy edges at `dst=(nat_total-1)`."""
    _require_torch()
    g_s, s_s, d_s, p_s = ensure_sorted_dst_batch(geom, src_f, dst_f, pid_f)
    E = int(s_s.shape[0])
    if E == E_pad:
        return g_s, s_s, d_s, p_s
    pad = E_pad - E
    dev = s_s.device

    def _p(t: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        shape = (pad,) + tuple(t.shape[1:])
        ext = torch.full(shape, fill, dtype=t.dtype, device=dev)
        return torch.cat([t, ext], dim=0).contiguous()

    g_out = {
        "r": _p(g_s["r"], 1.0),
        "inv_r": _p(g_s["inv_r"], 1.0),
        "inv_r2": _p(g_s["inv_r2"], 1.0),
        "u": _p(g_s["u"], 0.0),
        "env": _p(g_s["env"], 0.0),
        "e3": _p(g_s["e3"], 0.0),
        "denv_dr": _p(g_s["denv_dr"], 0.0),
        "B_ang": _p(g_s["B_ang"], 0.0),
        "env_B_ang": _p(g_s["env_B_ang"], 0.0),
        "dB_dvec": _p(g_s["dB_dvec"], 0.0),
        "div0": g_s["div0"].contiguous(),
        "divp": g_s["divp"].contiguous(),
        "inv_div0": g_s["inv_div0"].contiguous(),
        "inv_divp": g_s["inv_divp"].contiguous(),
        "two_inv_divp": g_s["two_inv_divp"].contiguous(),
    }
    z_src = torch.zeros((pad,), dtype=torch.int32, device=dev)
    z_dst = torch.full((pad,), int(nat_total - 1), dtype=torch.int32, device=dev)
    z_pid = torch.zeros((pad,), dtype=torch.int32, device=dev)
    return (
        g_out,
        torch.cat([s_s, z_src], dim=0).contiguous(),
        torch.cat([d_s, z_dst], dim=0).contiguous(),
        torch.cat([p_s, z_pid], dim=0).contiguous(),
    )


def _pack_system_slab_pool(
    sys_batches: List[Tuple], geom_keys: Tuple[str, ...], dev: torch.device
) -> Dict:
    """Pack all padded batches of a system into 16B-aligned contiguous float/int32 pools
    and return zero-copy views into one static destination slab for device-scheduled CUDAGraphs!"""
    _require_torch()
    gp0, sp0, dp0, pp0, at0, el0, fl0, Bi, ni = sys_batches[0]
    f_specs = []
    f_off = 0
    for k in geom_keys:
        t = gp0[k]
        n = t.numel()
        f_specs.append((k, f_off, n, tuple(t.shape)))
        f_off += (n + 3) & ~3  # 16B align each sub-tensor
    el_off = f_off; el_n = el0.numel(); el_sh = tuple(el0.shape); f_off += (el_n + 3) & ~3
    fl_off = f_off; fl_n = fl0.numel(); fl_sh = tuple(fl0.shape); f_off += (fl_n + 3) & ~3
    f_stride = f_off

    i_specs = []
    i_off = 0
    for nm, t in (("src", sp0), ("dst", dp0), ("pid", pp0)):
        n = t.numel()
        i_specs.append((nm, i_off, n, tuple(t.shape)))
        i_off += (n + 3) & ~3
    i_stride = i_off

    n_chunks = len(sys_batches)
    f_pool = torch.zeros((n_chunks, f_stride), dtype=torch.float32, device=dev)
    i_pool = torch.zeros((n_chunks, i_stride), dtype=torch.int32, device=dev)
    for ci, (gp, sp_t, dp_t, pp_t, _, el, fl, _, _) in enumerate(sys_batches):
        for k, off, n, _ in f_specs:
            f_pool[ci, off : off + n].copy_(gp[k].reshape(-1))
        f_pool[ci, el_off : el_off + el_n].copy_(el.reshape(-1))
        f_pool[ci, fl_off : fl_off + fl_n].copy_(fl.reshape(-1))
        for nm, off, n, _ in i_specs:
            src_t = sp_t if nm == "src" else (dp_t if nm == "dst" else pp_t)
            i_pool[ci, off : off + n].copy_(src_t.reshape(-1))

    f_dst = f_pool[0].clone()
    i_dst = i_pool[0].clone()
    sg = {k: f_dst[off : off + n].view(sh) for (k, off, n, sh) in f_specs}
    sel = f_dst[el_off : el_off + el_n].view(el_sh)
    sfl = f_dst[fl_off : fl_off + fl_n].view(fl_sh)
    i_views = {nm: i_dst[off : off + n].view(sh) for (nm, off, n, sh) in i_specs}
    return {
        "f_pool": f_pool, "i_pool": i_pool, "f_dst": f_dst, "i_dst": i_dst,
        "f_stride": f_stride, "i_stride": i_stride, "n_chunks": n_chunks,
        "sg": sg, "ss": i_views["src"], "sd": i_views["dst"], "sp": i_views["pid"],
        "sat": at0.clone(), "sel": sel, "sfl": sfl, "B": Bi, "nat": ni,
    }


pack_system_slab_pool = _pack_system_slab_pool


def compute_loss_fp32(E_pred, F_pred, E_lbl, F_lbl, nat: int) -> torch.Tensor:
    _require_torch()
    le = torch.mean(((E_pred - E_lbl) / float(nat)) ** 2)
    lf = torch.mean((F_pred - F_lbl) ** 2)
    return 0.02 * le + 1000.0 * lf


def make_params(state: DPA4CModelState, dev: torch.device) -> Dict[str, torch.Tensor]:
    _require_torch()
    return {
        k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True)
        for k, t in state.init_param_specs
    }


def abba(fn_a, fn_b, dev: torch.device, warmup: int = 10, iters: int = 120) -> Dict:
    """4-Leg Paired ABBA timing harness (`A1 -> B1 -> B2 -> A2`)."""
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


def _build_batch(syms, coords_np, box_np, B: int, pretrained: Path, tmap, dev: torch.device):
    """Construct a deterministic thermal-displaced training batch for parity & ABBA benchmarking."""
    _require_torch()
    nat = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    act_map = {g: i for i, g in enumerate(uniq)}
    atype_single = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)
    coords_base = torch.tensor(coords_np, dtype=torch.float32, device=dev)

    rng = torch.Generator(device=dev).manual_seed(2026)
    max_e = 0
    raw_frames = []
    for _ in range(B):
        c_b = coords_base + 0.04 * torch.randn(coords_base.shape, generator=rng, device=dev, dtype=torch.float32)
        s_i, d_i, sh_i = build_periodic_verlet_neighbors_device(c_b, box_t, r_skin=6.0)
        p_i = atype_single[d_i] * state.t_act + atype_single[s_i]
        v_i = torch.index_select(c_b, 0, s_i) + sh_i - torch.index_select(c_b, 0, d_i)
        max_e = max(max_e, int(s_i.shape[0]))
        raw_frames.append((s_i, d_i, p_i, v_i))

    src_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    dst_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    pid_b = torch.zeros((B, max_e), dtype=torch.long, device=dev)
    vec_b = torch.zeros((B, max_e, 3), dtype=torch.float32, device=dev)
    env_b = torch.zeros((B, max_e), dtype=torch.float32, device=dev)
    for bi, (s_i, d_i, p_i, v_i) in enumerate(raw_frames):
        el = int(s_i.shape[0])
        src_b[bi, :el] = s_i
        dst_b[bi, :el] = d_i
        pid_b[bi, :el] = p_i
        vec_b[bi, :el] = v_i
        env_b[bi, :el] = 1.0

    class _BatchSys:
        pass

    sys_obj = _BatchSys()
    sys_obj.nat = nat
    sys_obj.src, sys_obj.dst, sys_obj.pid, sys_obj.vec, sys_obj.env = src_b, dst_b, pid_b, vec_b, env_b
    sys_obj.atype_act = atype_single
    f_ids = torch.arange(B, dtype=torch.long, device=dev)

    offsets = (torch.arange(B, dtype=torch.long, device=dev) * nat)[:, None]
    src_f = (src_b + offsets).reshape(-1)
    dst_f = (dst_b + offsets).reshape(-1)
    pid_f = pid_b.reshape(-1)
    vec_f = vec_b.reshape(-1, 3)
    mask_f = env_b.reshape(-1)
    atype_f = atype_single.repeat(B)
    geom = precompute_v8_static_geometry(vec_f, dst_f, mask_f, B * nat)

    p_tmp = make_params(state, dev)
    with torch.no_grad():
        E_lbl, F_lbl = forward_ef_analytic_edges(
            vec_f, src_f, dst_f, pid_f, mask_f, atype_f, p_tmp, state, B=B, nat=nat, eflag=True
        )
        E_lbl = E_lbl.detach().to(torch.float32) + 0.05 * torch.randn_like(E_lbl, dtype=torch.float32)
        F_lbl = F_lbl.detach().to(torch.float32) + 0.08 * torch.randn_like(F_lbl, dtype=torch.float32)

    return state, sys_obj, f_ids, geom, src_f, dst_f, pid_f, atype_f, E_lbl, F_lbl, nat, max_e
