"""Standalone Python Driver for Native CUDA C++ v13 (LDG.E.128 float4 + Aligned adj44 + Parity-Fused K2 + APB=8).

100% self-contained production CUDA inference & single-replica MD engine (ZERO dependencies on
legacy `v9`/`v10` modules or OpenAI Triton):
  - Single compiled shared library `libdpa4c_v13_cuda_<arch>.so` bundling:
      * K1 + K2 (`launch_dpa4c_v13_cuda`): 16-byte aligned `adj44` (`11 x float4`), `8 x float4`
        Hermite spline & `4 x float4` Pair-FiLM `LDG.E.128` loads, spherical-harmonic parity-fused
        K2 (`B(-u) = (-B0..-B2, +B3..+B7)`), and `APB = 1/2/4/8` multi-atom L2 weight reuse
      * Native CUDA Direct-MIC (`N <= 1024`) & strict O(N) Linked-Cell (`N > 1024`) periodic CSR
        Verlet neighbor builder
      * Fused single-replica BAOAB / NVE MD integrator (`launch_v10_md_baoab_{pre,post}`)
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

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

from infer_common import (
    CUDANativeInferBase,
    _no_grad,
    bind_infer_aux_symbols,
    compile_or_load_cuda_so,
)

_LIB13_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v13_library(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load the self-contained `libdpa4c_v13_cuda_<arch>.so` library."""
    global _LIB13_CACHE
    if _LIB13_CACHE is not None and not force_rebuild:
        return _LIB13_CACHE

    lib = compile_or_load_cuda_so("dpa4c_v13_cuda.cu", force_rebuild=force_rebuild)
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
    bind_infer_aux_symbols(lib)

    _LIB13_CACHE = lib
    return lib


class CUDAv13Engine(CUDANativeInferBase):
    """Standalone Native CUDA v13 LDG.E.128 + Parity-Fused K2 + APB=1/2/4/8 Engine (100% Weight-Agnostic)."""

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
        if torch is None:
            raise RuntimeError("PyTorch with CUDA support is required to instantiate CUDAv13Engine.")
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
        lib13 = load_cuda_v13_library()
        super().__init__(
            lib=lib13,
            nat=nat,
            atype_act=atype_act,
            params=params,
            state=state,
            device=device,
            m_bins=m_bins,
            apb=apb,
        )
        self.lib13 = lib13
        # 16-byte aligned adj44 buffer (11 x float4 per atom!)
        self.adj44 = torch.zeros((self.nat, 44), dtype=torch.float32, device=device)

    @_no_grad()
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
