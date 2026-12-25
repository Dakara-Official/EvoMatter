"""Python Wrapper for Native CUDA C++ v13 (LDG.E.128 float4 + Aligned adj44 + Parity-Fused K2 + APB=8).

Iter-9 RSI upgrade over `CUDAv10Engine` (`dpa4c_v10_cuda.cu`):
  - Reuses `CUDAv10Engine`'s native O(N) Linked-Cell Verlet & fused BAOAB/NVE MD integrator
  - Replaces K1 + K2 with `libdpa4c_v13_cuda_<arch>.so`:
      * `adj44` 16-byte aligned layout (11 x `float4` `LDG.E.128` gather in K2 -> 3.8x fewer load instructions)
      * 8 x `float4` `LDG.E.128` Hermite spline + 4 x `float4` Pair-FiLM loads in K1 & K2
      * Exact spherical-harmonic parity-fused K2 (`B(-u) = (-B0..-B2, +B3..+B7)`) -> ONE B[8] & ONE projection
      * `APB = 8` specialization for N >= 4,096 (8x FittingNet L2 weight reuse + 8-way parallel Readout)
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from dpa4c_v10_cuda_engine import CUDAv10Engine

_LIB13_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v13_library(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB13_CACHE
    if _LIB13_CACHE is not None and not force_rebuild:
        return _LIB13_CACHE

    here = Path(__file__).resolve().parent
    cu_src = here / "dpa4c_v13_cuda.cu"
    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    so_path = build_dir / f"libdpa4c_v13_cuda_{arch}.so"

    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_src), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.launch_dpa4c_v13_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_dpa4c_v13_cuda.restype = ctypes.c_int

    _LIB13_CACHE = lib
    return lib


class CUDAv13Engine(CUDAv10Engine):
    """Native CUDA v13 LDG.E.128 + Parity-Fused K2 + APB=1/2/4/8 Engine (100% Weight-Agnostic)."""

    def __init__(
        self,
        *,
        nat: int,
        atype_act: torch.Tensor,
        params: Dict[str, torch.Tensor],
        state,
        device: torch.device,
        m_bins: int = 512,
        apb: Optional[int] = None,
    ) -> None:
        if apb is None:
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            if nat >= sm_count * 24:
                apb = 8
            elif nat >= sm_count * 4:
                apb = 4
            elif nat >= sm_count * 2:
                apb = 2
            else:
                apb = 1
        super().__init__(nat=nat, atype_act=atype_act, params=params, state=state, device=device, m_bins=m_bins, apb=apb)
        self.lib13 = load_cuda_v13_library()
        # 16-byte aligned adj44 buffer (11 x float4 per atom!)
        self.adj44 = torch.zeros((self.nat, 44), dtype=torch.float32, device=device)

    @torch.no_grad()
    def launch(self, coords: torch.Tensor, *, eflag: bool = False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        assert self.nbr_j is not None and self.nbr_sh is not None
        coords_c = coords if (coords.is_contiguous() and coords.dtype == torch.float32) else coords.to(torch.float32).contiguous()
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
        rc = self.lib13.launch_dpa4c_v13_cuda(
            coords_c.data_ptr(), self.atype_i32.data_ptr(), self.row_ptr.data_ptr(),
            self.nbr_j.data_ptr(), self.nbr_sh.data_ptr(),
            self.spline_tbl.data_ptr(), self.gamma_tbl.data_ptr(), self.beta_tbl.data_ptr(),
            self.type_emb_act.data_ptr(), self.A1.data_ptr(), self.A2.data_ptr(),
            self.wp2.data_ptr(), self.mean.data_ptr(), self.inv_std.data_ptr(),
            self.fit_w0.data_ptr(), self.fit_b0.data_ptr(), self.fit_w1.data_ptr(), self.fit_b1.data_ptr(),
            self.fit_w2.data_ptr(), self.fit_b2.data_ptr(), self.fit_w3.data_ptr(), float(self.fit_b3),
            self.fit_w2_T.data_ptr(), self.fit_w1_T.data_ptr(), self.fit_w0_T.data_ptr(),
            self.bias_f64.data_ptr(), self.adj44.data_ptr(), self.y_out.data_ptr(), self.F_out.data_ptr(),
            self.nat, self.t_act, self.m_bins, self.apb, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_dpa4c_v13_cuda failed with cudaError={rc}")
        if not eflag:
            return None, self.F_out
        return self.y_out.sum().reshape(1), self.F_out
