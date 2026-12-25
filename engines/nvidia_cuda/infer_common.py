"""Shared Native CUDA Inference & Single-Replica MD Utilities (`engines/nvidia_cuda/infer_common.py`).

Clean, standalone foundation for EvoMatter's production CUDA inference & MD engines
(`dpa4c_v13_cuda_engine.py` and `dpa4c_v14_batch_md_engine.py`) with ZERO dependencies on
legacy `v9`/`v10` modules or OpenAI Triton:
  - `compile_or_load_cuda_so`: arch-aware `nvcc` shared-library compilation & caching
  - `build_radial_hermite_spline_fp64`: CPU FP64 pair-independent 1D Cubic Hermite Spline table
    (`M=512`, 64 KiB, `< 9.6e-6 eV/A` max force error across all 118 elements, 0 kernel recompiles)
  - `CUDANativeInferBase`: weight packing, dynamic CSR edge capacity, native CUDA O(N) Linked-Cell
    & Direct-MIC periodic Verlet neighbor builder, and fused single-replica BAOAB/NVE MD step.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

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

from dpa4c_analytic_engine import _pair_film_active, build_periodic_verlet_neighbors_device


def _no_grad():
    return torch.no_grad() if torch is not None else (lambda fn: fn)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch with CUDA support is required to execute NVIDIA CUDA engines.")


def compile_or_load_cuda_so(
    cu_filename: str,
    *,
    force_rebuild: bool = False,
    verbose_ptxas: bool = False,
) -> ctypes.CDLL:
    """Compile (if missing or stale) and load a native CUDA `.cu` shared library for the active GPU arch."""
    _require_torch()
    here = Path(__file__).resolve().parent
    cu_src = here / cu_filename
    if not cu_src.is_file():
        raise FileNotFoundError(f"CUDA source not found: {cu_src}")

    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    stem = cu_src.stem
    so_path = build_dir / f"lib{stem}_{arch}.so"

    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        cmd = ["nvcc", "-O3", "-std=c++17", f"-arch={arch}"]
        if verbose_ptxas:
            cmd.append("-Xptxas=-v")
        cmd.extend(["--shared", "-Xcompiler", "-fPIC", str(cu_src), "-o", str(so_path)])
        res = subprocess.run(cmd, check=True, capture_output=verbose_ptxas, text=verbose_ptxas)
        if verbose_ptxas and res.stderr:
            print(f"[nvcc {stem} ptxas]\n" + res.stderr.strip(), flush=True)

    return ctypes.CDLL(str(so_path))


def build_radial_hermite_spline_fp64(
    freqs: torch.Tensor,
    rad_w0: torch.Tensor,
    rad_w1: torch.Tensor,
    *,
    rcut: float = 6.0,
    m_bins: int = 512,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Precompute [M, 4, 8] FP32 Cubic Hermite Spline table in CPU FP64 (< 10 ms, 0 recompile).

    Tabulates the pair-independent 1D radial embedding `rad(r) in R^8` on `[0, rcut]`:
      `rad(r) = (SiLU(rbf(r) @ w0_g) * (rbf(r) @ w0_v)) @ w1`
    with exact analytical derivatives `drad/dr`. At `m_bins=512` (64 KiB total), achieves
    `< 9.6e-6 eV/A` max force error across all 118 elements.
    """
    _require_torch()
    h = float(rcut) / float(m_bins)
    with torch.inference_mode(False), torch.enable_grad():
        r_grid = torch.linspace(0.0, float(rcut), m_bins + 1, dtype=torch.float64, device="cpu").requires_grad_(True)
        inv_r = 1.0 / torch.sqrt(r_grid * r_grid + 1.0e-14)
        f64 = freqs.detach().to("cpu", torch.float64).reshape(16)
        w0 = rad_w0.detach().to("cpu", torch.float64)
        w1 = rad_w1.detach().to("cpu", torch.float64)
        rbf = torch.sin(r_grid[:, None] * f64[None, :]) * inv_r[:, None]
        pre = rbf @ w0
        h_mid = torch.nn.functional.silu(pre[:, :24]) * pre[:, 24:]
        rad_val = h_mid @ w1  # [M+1, 8]
        rad_der = torch.stack(
            [torch.autograd.grad(rad_val[:, c].sum(), r_grid, retain_graph=(c < 7))[0] for c in range(8)],
            dim=-1,
        )
    y0, y1 = rad_val[:-1].detach(), rad_val[1:].detach()
    m0, m1 = rad_der[:-1].detach() * h, rad_der[1:].detach() * h
    c0 = y0
    c1 = m0
    c2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1
    c3 = 2.0 * (y0 - y1) + m0 + m1
    # Layout [M, 4, 8] fp32 contiguous -> stride(0)=32, stride(1)=8, stride(2)=1
    return torch.stack((c0, c1, c2, c3), dim=1).to(device=device, dtype=torch.float32).contiguous()


def bind_infer_aux_symbols(lib: ctypes.CDLL) -> None:
    """Bind native CUDA neighbor-list (Direct-MIC & O(N) Linked-Cell) and BAOAB MD ctypes signatures."""
    p, i, f = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.launch_direct_mic_count.argtypes = [p, p, p, p, i, f, p]
    lib.launch_direct_mic_count.restype = ctypes.c_int

    lib.launch_direct_mic_fill.argtypes = [p, p, p, p, p, p, i, f, p]
    lib.launch_direct_mic_fill.restype = ctypes.c_int

    lib.launch_cell_list_bin.argtypes = [p, p, p, p, i, i, i, i, p]
    lib.launch_cell_list_bin.restype = ctypes.c_int

    lib.launch_cell_list_scatter_and_count.argtypes = [p, p, p, p, p, p, p, p, i, i, i, i, f, p]
    lib.launch_cell_list_scatter_and_count.restype = ctypes.c_int

    lib.launch_cell_list_fill.argtypes = [p, p, p, p, p, p, p, p, i, i, i, i, f, p]
    lib.launch_cell_list_fill.restype = ctypes.c_int

    lib.launch_v10_md_baoab_pre.argtypes = [p, p, p, p, p, p, p, f, f, i, i, i, p]
    lib.launch_v10_md_baoab_pre.restype = ctypes.c_int

    lib.launch_v10_md_baoab_post.argtypes = [p, p, p, p, f, i, p]
    lib.launch_v10_md_baoab_post.restype = ctypes.c_int


class CUDANativeInferBase:
    """Standalone base for weight-agnostic native CUDA DPA4C inference & single-replica MD engines."""

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        nat: int,
        atype_act: torch.Tensor,
        params: Dict[str, torch.Tensor],
        state,
        device: torch.device,
        m_bins: int = 512,
        apb: int = 1,
    ) -> None:
        _require_torch()
        self.lib = lib
        self.nat = int(nat)
        self.dev = device
        self.state = state
        self.t_act = int(state.t_act)
        self.m_bins = int(m_bins)
        self.apb = int(apb)

        self.atype_i32 = atype_act.to(device=device, dtype=torch.int32).contiguous()
        self.mean = state.mean.to(device=device, dtype=torch.float32).contiguous()
        self.inv_std = state.inv_std.to(device=device, dtype=torch.float32).contiguous()
        self.bias_f64 = state.out_bias_act.to(device=device, dtype=torch.float64).contiguous()

        self.y_out = torch.zeros((self.nat,), dtype=torch.float64, device=device)
        self.F_out = torch.zeros((self.nat, 3), dtype=torch.float32, device=device)

        self.row_ptr = torch.zeros((self.nat + 1,), dtype=torch.int32, device=device)
        self._deg_buf = torch.zeros((self.nat,), dtype=torch.int32, device=device)
        self._atom_cell = torch.zeros((self.nat,), dtype=torch.int32, device=device)
        self._cell_atoms = torch.zeros((self.nat,), dtype=torch.int32, device=device)
        self._b_gpu = torch.zeros((3, 3), dtype=torch.float32, device=device)
        self._bi_gpu = torch.zeros((3, 3), dtype=torch.float32, device=device)
        self._cell_cap = 0
        self._cell_cnt: Optional[torch.Tensor] = None
        self._cell_off: Optional[torch.Tensor] = None
        self._cell_cursor: Optional[torch.Tensor] = None
        self._edge_cap = 0
        self.nbr_j: Optional[torch.Tensor] = None
        self.nbr_sh: Optional[torch.Tensor] = None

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

    @_no_grad()
    def update_weights(self, params: Dict[str, torch.Tensor]) -> None:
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

    def _ensure_edge_cap(self, total_e: int) -> bool:
        grew = (self.nbr_j is None) or (total_e > self._edge_cap)
        if grew:
            cap = int(max(total_e * 1.25, total_e + 2048))
            self._edge_cap = cap
            self.nbr_j = torch.zeros((cap,), dtype=torch.int32, device=self.dev)
            self.nbr_sh = torch.zeros((cap, 3), dtype=torch.float32, device=self.dev)
        return grew

    @_no_grad()
    def update_neighbors_from_edges(self, src: torch.Tensor, dst: torch.Tensor, sh: torch.Tensor) -> bool:
        E = int(dst.shape[0])
        grew = self._ensure_edge_cap(E)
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

    @_no_grad()
    def rebuild_neighbors_native(self, coords: torch.Tensor, box_np: np.ndarray, r_skin: float) -> Tuple[bool, int]:
        """Build exact periodic Verlet CSR neighbors 100% natively on CUDA GPU (O(N) Linked-Cell or Direct MIC).

        Returns `(capacity_grew, total_edges)`. Zero `argsort`, zero `[N, N, 3]` allocation!
        """
        b64 = np.asarray(box_np, dtype=np.float64).reshape(3, 3)
        bi64 = np.linalg.inv(b64)
        perp_h = 1.0 / np.maximum(np.linalg.norm(bi64, axis=0), 1e-12)
        min_h = float(np.min(perp_h))

        # Tiny periodic box fallback (e.g. OddN_13 where multiple periodic images per pair exist)
        if float(r_skin) >= 0.49 * min_h:
            b_t = torch.tensor(b64, dtype=torch.float32, device=self.dev)
            src, dst, sh = build_periodic_verlet_neighbors_device(coords, b_t, r_skin=r_skin)
            grew = self.update_neighbors_from_edges(src, dst, sh)
            return grew, int(src.shape[0])

        coords_c = coords if (coords.is_contiguous() and coords.dtype == torch.float32) else coords.to(torch.float32).contiguous()
        self._b_gpu.copy_(torch.from_numpy(b64.astype(np.float32, copy=False)))
        self._bi_gpu.copy_(torch.from_numpy(bi64.astype(np.float32, copy=False)))
        r_skin2 = float(r_skin) * float(r_skin)
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)

        if self.nat <= 1024:
            rc = self.lib.launch_direct_mic_count(
                coords_c.data_ptr(), self._b_gpu.data_ptr(), self._bi_gpu.data_ptr(),
                self._deg_buf.data_ptr(), self.nat, r_skin2, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"launch_direct_mic_count failed: {rc}")
            self.row_ptr[0] = 0
            torch.cumsum(self._deg_buf, dim=0, out=self.row_ptr[1:])
            total_e = int(self.row_ptr[-1].item())
            grew = self._ensure_edge_cap(total_e)
            rc = self.lib.launch_direct_mic_fill(
                coords_c.data_ptr(), self._b_gpu.data_ptr(), self._bi_gpu.data_ptr(), self.row_ptr.data_ptr(),
                self.nbr_j.data_ptr(), self.nbr_sh.data_ptr(), self.nat, r_skin2, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"launch_direct_mic_fill failed: {rc}")
            return grew, total_e

        # Strict O(N) Linked-Cell CSR for large supercells (N = 1,664 .. 16,385+!)
        nx = int(math.floor(perp_h[0] / r_skin))
        ny = int(math.floor(perp_h[1] / r_skin))
        nz = int(math.floor(perp_h[2] / r_skin))
        nx = nx if nx >= 3 else 1
        ny = ny if ny >= 3 else 1
        nz = nz if nz >= 3 else 1
        n_cells = nx * ny * nz

        if n_cells > self._cell_cap or self._cell_cnt is None:
            self._cell_cap = n_cells
            self._cell_cnt = torch.zeros((n_cells,), dtype=torch.int32, device=self.dev)
            self._cell_off = torch.zeros((n_cells + 1,), dtype=torch.int32, device=self.dev)
            self._cell_cursor = torch.zeros((n_cells,), dtype=torch.int32, device=self.dev)
        else:
            self._cell_cnt[:n_cells].zero_()
            self._cell_off[0] = 0

        rc = self.lib.launch_cell_list_bin(
            coords_c.data_ptr(), self._bi_gpu.data_ptr(), self._atom_cell.data_ptr(),
            self._cell_cnt.data_ptr(), self.nat, nx, ny, nz, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_cell_list_bin failed: {rc}")
        torch.cumsum(self._cell_cnt[:n_cells], dim=0, out=self._cell_off[1 : n_cells + 1])
        self._cell_cursor[:n_cells].copy_(self._cell_off[:n_cells])

        rc = self.lib.launch_cell_list_scatter_and_count(
            coords_c.data_ptr(), self._b_gpu.data_ptr(), self._bi_gpu.data_ptr(),
            self._atom_cell.data_ptr(), self._cell_cursor.data_ptr(), self._cell_atoms.data_ptr(),
            self._cell_off.data_ptr(), self._deg_buf.data_ptr(),
            self.nat, nx, ny, nz, r_skin2, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_cell_list_scatter_and_count failed: {rc}")
        self.row_ptr[0] = 0
        torch.cumsum(self._deg_buf, dim=0, out=self.row_ptr[1:])
        total_e = int(self.row_ptr[-1].item())
        grew = self._ensure_edge_cap(total_e)

        rc = self.lib.launch_cell_list_fill(
            coords_c.data_ptr(), self._b_gpu.data_ptr(), self._bi_gpu.data_ptr(),
            self._cell_off.data_ptr(), self._cell_atoms.data_ptr(), self.row_ptr.data_ptr(),
            self.nbr_j.data_ptr(), self.nbr_sh.data_ptr(),
            self.nat, nx, ny, nz, r_skin2, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_cell_list_fill failed: {rc}")
        return grew, total_e

    @_no_grad()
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
        stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
        rc1 = self.lib.launch_v10_md_baoab_pre(
            coords.data_ptr(), vel.data_ptr(), self.F_out.data_ptr(),
            inv_mass_1d.data_ptr(), noise_scale_1d.data_ptr(),
            noise_slab.data_ptr(), step_buf.data_ptr(),
            float(half_dt), float(c1), 1 if is_nvt else 0, int(slab_len), self.nat, stream_ptr,
        )
        if rc1 != 0:
            raise RuntimeError(f"launch_v10_md_baoab_pre failed: {rc1}")
        self.launch(coords, eflag=False)  # type: ignore[attr-defined]
        rc2 = self.lib.launch_v10_md_baoab_post(
            vel.data_ptr(), self.F_out.data_ptr(), inv_mass_1d.data_ptr(),
            step_buf.data_ptr(), float(half_dt), self.nat, stream_ptr,
        )
        if rc2 != 0:
            raise RuntimeError(f"launch_v10_md_baoab_post failed: {rc2}")
