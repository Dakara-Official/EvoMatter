"""Python Wrapper for Native CUDA C++ v9 2-Kernel Zero-Atomic DPA4C Engine + Fused 17-Param Adam.

Compiles `dpa4c_v9_cuda.cu` on first use (auto-detecting `sm_120` / `sm_90` / `sm_80` via `torch.cuda`),
loads `libdpa4c_v9_cuda.so` via `ctypes` (zero PyTorch C++ ABI coupling), and provides:
  - `CUDAv9Engine`: Drop-in weight-agnostic engine compatible with `DeviceDPA4CMDSimulator` & `CUDAGraph`!
    Swapping Swarm B post-trained checkpoints calls `update_weights(new_params)` (< 3 ms, 0 recompiles).
  - `CUDAFusedAdam17`: Single-launch all-17-param fused Adam + ZeroGrad (CUDAGraph-capturable!).
"""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from dpa4c_analytic_engine import _pair_film_active
from triton_dpa4c_kernel import build_radial_hermite_spline_fp64

_LIB_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v9_library(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load `libdpa4c_v9_cuda.so` for the active CUDA GPU architecture."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE

    here = Path(__file__).resolve().parent
    cu_src = here / "dpa4c_v9_cuda.cu"
    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    so_path = build_dir / f"libdpa4c_v9_cuda_{arch}.so"

    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        cmd = [
            "nvcc", "-O3", "-std=c++17", f"-arch={arch}",
            "--shared", "-Xcompiler", "-fPIC",
            str(cu_src), "-o", str(so_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.launch_dpa4c_v9_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_dpa4c_v9_cuda.restype = ctypes.c_int

    lib.launch_adam_fused17_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_adam_fused17_cuda.restype = ctypes.c_int

    lib.launch_md_baoab_pre_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_md_baoab_pre_cuda.restype = ctypes.c_int

    lib.launch_md_baoab_post_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_md_baoab_post_cuda.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


class CUDAv9Engine:
    """Native CUDA C++ 2-Kernel Zero-Atomic DPA4C Engine (100% Weight-Agnostic & CUDAGraph-safe)."""

    def __init__(
        self,
        *,
        nat: int,
        atype_act: torch.Tensor,
        params: Dict[str, torch.Tensor],
        state,
        device: torch.device,
        m_bins: int = 512,
    ) -> None:
        self.lib = load_cuda_v9_library()
        self.nat = int(nat)
        self.dev = device
        self.state = state
        self.t_act = int(state.t_act)
        self.m_bins = int(m_bins)

        self.atype_i32 = atype_act.to(device=device, dtype=torch.int32).contiguous()
        self.mean = state.mean.to(device=device, dtype=torch.float32).contiguous()
        self.inv_std = state.inv_std.to(device=device, dtype=torch.float32).contiguous()
        self.bias_f64 = state.out_bias_act.to(device=device, dtype=torch.float64).contiguous()

        # Scratch & output device buffers (static addresses for zero-recapture CUDAGraph!)
        self.adj42 = torch.zeros((self.nat, 42), dtype=torch.float32, device=device)
        self.y_out = torch.zeros((self.nat,), dtype=torch.float64, device=device)
        self.F_out = torch.zeros((self.nat, 3), dtype=torch.float32, device=device)

        # Static-capacity CSR buffers
        self.row_ptr = torch.zeros((self.nat + 1,), dtype=torch.int32, device=device)
        self._edge_cap = 0
        self.nbr_j: Optional[torch.Tensor] = None
        self.nbr_sh: Optional[torch.Tensor] = None

        # Preallocated weight buffers (updated in-place by `update_weights` -> 0 recompiles!)
        self.spline_tbl = torch.empty((self.m_bins, 4, 8), dtype=torch.float32, device=device)
        self.gamma_tbl = torch.empty((self.t_act * self.t_act, 8), dtype=torch.float32, device=device)
        self.beta_tbl = torch.empty((self.t_act * self.t_act, 8), dtype=torch.float32, device=device)
        self.type_emb_act = torch.empty((self.t_act, 8), dtype=torch.float32, device=device)
        self.A1 = torch.empty((4, 4), dtype=torch.float32, device=device)
        self.A2 = torch.empty((4, 4), dtype=torch.float32, device=device)
        self.wp2 = torch.empty((4, 2), dtype=torch.float32, device=device)
        self.fit_w0 = torch.empty((70, 96), dtype=torch.float32, device=device)
        self.fit_b0 = torch.empty((96,), dtype=torch.float32, device=device)
        self.fit_w1 = torch.empty((96, 96), dtype=torch.float32, device=device)
        self.fit_b1 = torch.empty((96,), dtype=torch.float32, device=device)
        self.fit_w2 = torch.empty((96, 96), dtype=torch.float32, device=device)
        self.fit_b2 = torch.empty((96,), dtype=torch.float32, device=device)
        self.fit_w3 = torch.empty((96,), dtype=torch.float32, device=device)
        self.fit_w2_T = torch.empty((96, 96), dtype=torch.float32, device=device)
        self.fit_w1_T = torch.empty((96, 96), dtype=torch.float32, device=device)
        self.fit_w0_T = torch.empty((96, 70), dtype=torch.float32, device=device)
        self.fit_b3: float = 0.0

        self.update_weights(params)

    @torch.no_grad()
    def update_weights(self, params: Dict[str, torch.Tensor]) -> None:
        """Refresh weights & CPU FP64 Hermite spline IN-PLACE (< 3 ms, ZERO kernel recompiles!)."""
        sp = build_radial_hermite_spline_fp64(
            params["freqs"], params["rad_w0"], params["rad_w1"],
            rcut=6.0, m_bins=self.m_bins, device=self.dev,
        )
        self.spline_tbl.copy_(sp)
        te = torch.index_select(params["type_emb"].to(self.dev, torch.float32), 0, self.state.type_ids_gpu)
        gam, bet = _pair_film_active(te, params["pf_w0"].to(self.dev, torch.float32), params["pf_w1"].to(self.dev, torch.float32))
        self.type_emb_act.copy_(te)
        self.gamma_tbl.copy_(gam)
        self.beta_tbl.copy_(bet)
        self.A1.copy_(params["wa1"].to(self.dev, torch.float32) + self.state.eye4)
        self.A2.copy_(params["wa2"].to(self.dev, torch.float32) + self.state.eye4)
        self.wp2.copy_(params["wp2"].to(self.dev, torch.float32))
        w0 = params["fit_w0"].to(self.dev, torch.float32).contiguous()
        w1 = params["fit_w1"].to(self.dev, torch.float32).contiguous()
        w2 = params["fit_w2"].to(self.dev, torch.float32).contiguous()
        self.fit_w0.copy_(w0)
        self.fit_b0.copy_(params["fit_b0"].to(self.dev, torch.float32).reshape(96))
        self.fit_w1.copy_(w1)
        self.fit_b1.copy_(params["fit_b1"].to(self.dev, torch.float32).reshape(96))
        self.fit_w2.copy_(w2)
        self.fit_b2.copy_(params["fit_b2"].to(self.dev, torch.float32).reshape(96))
        self.fit_w3.copy_(params["fit_w3"].to(self.dev, torch.float32).reshape(96))
        self.fit_w2_T.copy_(w2.T.contiguous())
        self.fit_w1_T.copy_(w1.T.contiguous())
        self.fit_w0_T.copy_(w0.T.contiguous())
        self.fit_b3 = float(params["fit_b3"].reshape(()).item())

    @torch.no_grad()
    def update_neighbors_from_edges(
        self,
        src: torch.Tensor,  # [E] long/int32 (neighbor j)
        dst: torch.Tensor,  # [E] long/int32 (center atom i)
        sh: torch.Tensor,   # [E, 3] fp32
    ) -> bool:
        """Convert periodic edge list `(src=j, dst=i, sh)` into static-capacity CSR on GPU.

        Returns True iff internal capacity grew (requiring CUDAGraph recapture).
        """
        E = int(dst.shape[0])
        grew = (self.nbr_j is None) or (E > self._edge_cap)
        if grew:
            cap = int(max(E * 1.25, E + 2048))
            self._edge_cap = cap
            self.nbr_j = torch.zeros((cap,), dtype=torch.int32, device=self.dev)
            self.nbr_sh = torch.zeros((cap, 3), dtype=torch.float32, device=self.dev)

        order = torch.argsort(dst)
        dst_s = dst.index_select(0, order)
        src_s = src.index_select(0, order).to(torch.int32)
        sh_s = sh.index_select(0, order).to(torch.float32)

        counts = torch.bincount(dst_s.to(torch.long), minlength=self.nat).to(torch.int32)
        self.row_ptr[0] = 0
        torch.cumsum(counts, dim=0, out=self.row_ptr[1:])
        self.nbr_j[:E].copy_(src_s)
        self.nbr_sh[:E].copy_(sh_s)
        return grew

    @torch.no_grad()
    def launch(self, coords: torch.Tensor, *, eflag: bool = False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Launch K1 + K2 (2 native CUDA kernels, 0 atomics, 0 PyTorch ops!). CUDAGraph-safe!"""
        assert self.nbr_j is not None and self.nbr_sh is not None, "Call update_neighbors_from_edges first"
        coords_c = coords if (coords.is_contiguous() and coords.dtype == torch.float32) else coords.to(torch.float32).contiguous()
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
        rc = self.lib.launch_dpa4c_v9_cuda(
            coords_c.data_ptr(),
            self.atype_i32.data_ptr(),
            self.row_ptr.data_ptr(),
            self.nbr_j.data_ptr(),
            self.nbr_sh.data_ptr(),
            self.spline_tbl.data_ptr(),
            self.gamma_tbl.data_ptr(),
            self.beta_tbl.data_ptr(),
            self.type_emb_act.data_ptr(),
            self.A1.data_ptr(),
            self.A2.data_ptr(),
            self.wp2.data_ptr(),
            self.mean.data_ptr(),
            self.inv_std.data_ptr(),
            self.fit_w0.data_ptr(),
            self.fit_b0.data_ptr(),
            self.fit_w1.data_ptr(),
            self.fit_b1.data_ptr(),
            self.fit_w2.data_ptr(),
            self.fit_b2.data_ptr(),
            self.fit_w3.data_ptr(),
            float(self.fit_b3),
            self.fit_w2_T.data_ptr(),
            self.fit_w1_T.data_ptr(),
            self.fit_w0_T.data_ptr(),
            self.bias_f64.data_ptr(),
            self.adj42.data_ptr(),
            self.y_out.data_ptr(),
            self.F_out.data_ptr(),
            self.nat,
            self.t_act,
            self.m_bins,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_dpa4c_v9_cuda failed with cudaError={rc}")
        if not eflag:
            return None, self.F_out
        return self.y_out.sum().reshape(1), self.F_out

    @torch.no_grad()
    def launch_fused_md_step(
        self,
        coords: torch.Tensor,
        vel: torch.Tensor,
        inv_mass_1d: torch.Tensor,
        noise_scale_1d: torch.Tensor,
        noise_slab: torch.Tensor,
        step_buf: torch.Tensor,
        *,
        half_dt: float,
        c1: float,
        is_nvt: bool,
        slab_len: int,
    ) -> None:
        """Execute ONE complete BAOAB/Velocity-Verlet MD step (k4 -> K1 -> K2 -> k5) in 4 native CUDA launches!

        100% CUDAGraph-capturable with ZERO intermediate PyTorch ops or host syncs.
        Reads/writes `coords`, `vel`, and `self.F_out` in-place!
        """
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
        rc1 = self.lib.launch_md_baoab_pre_cuda(
            coords.data_ptr(), vel.data_ptr(), self.F_out.data_ptr(),
            inv_mass_1d.data_ptr(), noise_scale_1d.data_ptr(),
            noise_slab.data_ptr(), step_buf.data_ptr(),
            float(half_dt), float(c1), 1 if is_nvt else 0, int(slab_len), self.nat, stream_ptr,
        )
        if rc1 != 0:
            raise RuntimeError(f"launch_md_baoab_pre_cuda failed: {rc1}")
        self.launch(coords, eflag=False)
        rc2 = self.lib.launch_md_baoab_post_cuda(
            vel.data_ptr(), self.F_out.data_ptr(), inv_mass_1d.data_ptr(),
            step_buf.data_ptr(), float(half_dt), self.nat, stream_ptr,
        )
        if rc2 != 0:
            raise RuntimeError(f"launch_md_baoab_post_cuda failed: {rc2}")


class CUDAFusedAdam17:
    """Single-launch Native CUDA Fused 17-Parameter Adam + ZeroGrad (100% CUDAGraph-capturable!)."""

    def __init__(
        self,
        params: Dict[str, torch.Tensor],
        short_names: Sequence[str],
        *,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.lib = load_cuda_v9_library()
        self.names = [k for k in short_names if k in params]
        self.p_list = [params[k] for k in self.names]
        self.n_params = len(self.p_list)
        self.dev = self.p_list[0].device
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)

        self.m_list: List[torch.Tensor] = []
        self.v_list: List[torch.Tensor] = []
        sizes: List[int] = []
        for p in self.p_list:
            sz = int(p.numel())
            p.grad = torch.zeros_like(p)
            self.m_list.append(torch.zeros((sz,), dtype=torch.float32, device=self.dev))
            self.v_list.append(torch.zeros((sz,), dtype=torch.float32, device=self.dev))
            sizes.append(sz)

        self.p_ptrs = torch.tensor([p.data_ptr() for p in self.p_list], dtype=torch.int64, device=self.dev)
        self.g_ptrs = torch.tensor([p.grad.data_ptr() for p in self.p_list], dtype=torch.int64, device=self.dev)
        self.m_ptrs = torch.tensor([m.data_ptr() for m in self.m_list], dtype=torch.int64, device=self.dev)
        self.v_ptrs = torch.tensor([v.data_ptr() for v in self.v_list], dtype=torch.int64, device=self.dev)
        self.sizes = torch.tensor(sizes, dtype=torch.int32, device=self.dev)
        self.step_buf = torch.zeros((8,), dtype=torch.int32, device=self.dev)

    def refresh_grad_ptrs(self) -> None:
        self.g_ptrs.copy_(torch.tensor([p.grad.data_ptr() for p in self.p_list], dtype=torch.int64, device=self.dev))

    @torch.no_grad()
    def step_and_zero(self) -> None:
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
        rc = self.lib.launch_adam_fused17_cuda(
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
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_adam_fused17_cuda failed with cudaError={rc}")
