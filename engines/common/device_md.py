"""Device-Resident Velocity-Verlet NVE & BAOAB Langevin NVT MD Engine for EvoMatter.

Eliminates the LAMMPS Python-callback bottleneck (72.7 ms/step on neXus001) by keeping
coordinates, velocities, forces, and periodic Verlet neighbor lists 100% resident on
Ascend 910 / NVIDIA CUDA HBM, using:
  - Closed-form analytic force kernel (`forward_ef_analytic_edges`, ZERO torch.autograd.grad)
  - `eflag=False` on non-audit steps (`dw_e0e1 == 0` exact force parity)
  - Periodic Verlet skin neighbor list (`r_skin = 6.8 A`, rebuild only when max_disp > skin/2)
  - Exact unwrapped coordinates tracking for artifact-free MSD & Einstein diffusion
  - Exact BAOAB Langevin thermostat & Velocity-Verlet NVE conservation audit
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allow lightweight CPU/CI imports without PyTorch installed
    torch = None  # type: ignore[assignment]

try:
    from dpa4c_analytic_engine import (
        RCUT,
        build_periodic_verlet_neighbors_device,
        forward_ef_analytic_edges,
    )
except ImportError:
    from .dpa4c_analytic_engine import (
        RCUT,
        build_periodic_verlet_neighbors_device,
        forward_ef_analytic_edges,
    )


def _no_grad():
    return torch.no_grad() if torch is not None else (lambda fn: fn)

# Physical constants in metal units (eV, A, fs, AMU, K)
KB_EV_PER_K = 8.617333262e-5
# 1 eV / (AMU * A) = 9.648533212e-3 A / fs^2
FORCE_TO_ACCEL = 0.009648533212331001
# Kinetic energy: 0.5 * m[AMU] * v[A/fs]^2 / FORCE_TO_ACCEL -> eV
AMU_A2_FS2_TO_EV = 1.0 / FORCE_TO_ACCEL

ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.008, "Li": 6.941, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085,
    "P": 30.9738, "S": 32.06, "Cl": 35.45, "K": 39.098, "Ti": 47.867,
    "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ge": 72.630, "Br": 79.904, "Y": 88.9059, "Zr": 91.224, "Nb": 92.9064,
    "Pd": 106.42, "Ag": 107.8682, "Sn": 118.710,
    "I": 126.904, "La": 138.905, "Ta": 180.9479, "Pt": 195.084, "Au": 196.967,
}


def dev_sync(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@dataclass
class MDTrajectoryResult:
    symbols: List[str]
    box_a: np.ndarray              # [3, 3]
    times_ps: np.ndarray           # [T]
    unwrapped_coords_a: np.ndarray # [T, N, 3]
    temperatures_k: np.ndarray     # [T]
    potential_e_ev: np.ndarray     # [T]
    kinetic_e_ev: np.ndarray       # [T]
    total_e_ev: np.ndarray         # [T]
    n_steps: int
    dt_fs: float
    wall_time_s: float
    ms_per_step: float
    n_neighbor_rebuilds: int
    nve_drift_ev_per_atom_per_ps: float


def compute_rdf_from_trajectory(
    unwrapped_coords_a: np.ndarray,
    box_a: np.ndarray,
    symbols: Sequence[str],
    pair: Optional[Tuple[str, str]] = None,
    r_max: float = 6.0,
    n_bins: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute radial distribution function g(r) using minimum-image convention (orthorhombic/triclinic)."""
    coords = np.asarray(unwrapped_coords_a, dtype=np.float64)
    box = np.asarray(box_a, dtype=np.float64)
    box_inv = np.linalg.inv(box)
    vol = abs(float(np.linalg.det(box)))
    syms = list(symbols)
    nat = len(syms)
    if pair is None:
        idx_a = np.arange(nat)
        idx_b = np.arange(nat)
        same_set = True
    else:
        idx_a = np.array([i for i, s in enumerate(syms) if s == pair[0]], dtype=np.int64)
        idx_b = np.array([i for i, s in enumerate(syms) if s == pair[1]], dtype=np.int64)
        same_set = pair[0] == pair[1]

    edges = np.linspace(0.0, r_max, n_bins + 1)
    hist = np.zeros(n_bins, dtype=np.float64)
    stride = max(1, len(coords) // 40)
    used_frames = coords[::stride]
    for frame in used_frames:
        pa = frame[idx_a]
        pb = frame[idx_b]
        diff = pb[None, :, :] - pa[:, None, :]  # [Na, Nb, 3]
        frac = diff @ box_inv
        frac -= np.round(frac)
        cart = frac @ box
        dist = np.linalg.norm(cart, axis=-1)
        if same_set:
            dist = dist[dist > 1e-6]
        else:
            dist = dist.reshape(-1)
        h, _ = np.histogram(dist, bins=edges)
        hist += h

    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    n_pairs = len(idx_a) * (len(idx_b) - (1 if same_set else 0))
    rho = max(1, n_pairs) / vol
    norm = len(used_frames) * rho * shell_vol
    g_r = np.divide(hist, norm, out=np.zeros_like(hist), where=norm > 0)
    return r_centers, g_r


class DeviceDPA4CMDSimulator:
    """Fast device-resident NVE/NVT MD simulator backed by EvoMatter's analytic DPA4C engine."""

    def __init__(
        self,
        *,
        symbols: Sequence[str],
        box_a: np.ndarray,
        params: Dict[str, torch.Tensor],
        state,
        atype_act: torch.Tensor,
        device: torch.device,
        r_skin: float = 6.8,
        force_fn=None,
        use_graph: bool = True,
        ascendc_engine=None,
        native_engine=None,
    ) -> None:
        self.symbols = list(symbols)
        self.nat = len(self.symbols)
        self.dev = device
        self.params = {k: v.detach() for k, v in params.items()}
        self.state = state
        self.atype_act = atype_act.to(device=device, dtype=torch.long)
        self.box = torch.tensor(box_a, dtype=torch.float32, device=device)
        self.box_np = np.asarray(box_a, dtype=np.float64)
        self.r_skin = float(r_skin)
        self.skin_thresh2 = float(((r_skin - RCUT) * 0.45) ** 2)
        self.force_fn = force_fn if force_fn is not None else forward_ef_analytic_edges
        self.use_graph = bool(use_graph)
        self.ascendc_engine = native_engine if native_engine is not None else ascendc_engine

        masses = [ATOMIC_MASSES.get(s, 28.0) for s in self.symbols]
        self.mass = torch.tensor(masses, dtype=torch.float32, device=device)  # [N]
        self.inv_mass = (FORCE_TO_ACCEL / self.mass)[:, None]                 # [N, 1]

        # Pre-move out_bias_act once on device
        self.bias_fp32 = state.out_bias_act.to(device=device, dtype=torch.float32)

        self.src: Optional[torch.Tensor] = None
        self.dst: Optional[torch.Tensor] = None
        self.sh: Optional[torch.Tensor] = None
        self.pid: Optional[torch.Tensor] = None
        self.mask_f: Optional[torch.Tensor] = None
        self.ref_coords: Optional[torch.Tensor] = None
        self.n_rebuilds = 0
        # Static-capacity zero-recapture graph buffers (OPT-INF-005!)
        self._graph = None
        self._graph_stream = None
        self._static_coords: Optional[torch.Tensor] = None
        self._static_forces: Optional[torch.Tensor] = None
        self._edge_cap: int = 0
        self._cap_src: Optional[torch.Tensor] = None
        self._cap_dst: Optional[torch.Tensor] = None
        self._cap_sh: Optional[torch.Tensor] = None
        self._cap_pid: Optional[torch.Tensor] = None
        self._cap_mask_f: Optional[torch.Tensor] = None
        self.n_graph_captures: int = 0

    def _capture_force_graph(self, coords: torch.Tensor) -> None:
        if self._graph is not None:
            dev_sync(self.dev)
            self._graph = None
        self._static_coords = None
        self._static_forces = None
        if not self.use_graph or (self.ascendc_engine is None and self._cap_src is None):
            return
        try:
            if self.ascendc_engine is not None and self.dev.type == "npu" and hasattr(torch.npu, "NPUGraph"):
                stream = self._graph_stream or torch.npu.Stream(device=self.dev)
                self._graph_stream = stream
                static_c = coords.detach().clone().contiguous()
                g = torch.npu.NPUGraph()
                with torch.npu.stream(stream):
                    for _ in range(2):
                        self.ascendc_engine.launch(static_c, eflag=False)
                torch.npu.synchronize()
                with torch.npu.graph(g, stream=stream):
                    _, F_g = self.ascendc_engine.launch(static_c, eflag=False)
                torch.npu.synchronize()
                self._graph = g
                self._static_coords = static_c
                self._static_forces = F_g
                self.n_graph_captures += 1
            elif self.ascendc_engine is not None and self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
                stream = self._graph_stream or torch.cuda.Stream(device=self.dev)
                self._graph_stream = stream
                static_c = coords.detach().clone().contiguous()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.ascendc_engine.launch(static_c, eflag=False)
                torch.cuda.synchronize()
                with torch.cuda.graph(g, stream=stream):
                    _, F_g = self.ascendc_engine.launch(static_c, eflag=False)
                torch.cuda.synchronize()
                self._graph = g
                self._static_coords = static_c
                self._static_forces = F_g
                self.n_graph_captures += 1
            elif self.dev.type == "npu" and hasattr(torch.npu, "NPUGraph"):
                stream = self._graph_stream or torch.npu.Stream(device=self.dev)
                self._graph_stream = stream
                static_c = coords.detach().clone()
                g = torch.npu.NPUGraph()
                with torch.npu.stream(stream):
                    for _ in range(2):
                        v = torch.index_select(static_c, 0, self._cap_src) + self._cap_sh - torch.index_select(static_c, 0, self._cap_dst)
                        _, _ = self.force_fn(
                            v, self._cap_src, self._cap_dst, self._cap_pid, self._cap_mask_f, self.atype_act,
                            self.params, self.state, B=1, nat=self.nat, eflag=False,
                        )
                torch.npu.synchronize()
                with torch.npu.graph(g, stream=stream):
                    v = torch.index_select(static_c, 0, self._cap_src) + self._cap_sh - torch.index_select(static_c, 0, self._cap_dst)
                    _, F_g = self.force_fn(
                        v, self._cap_src, self._cap_dst, self._cap_pid, self._cap_mask_f, self.atype_act,
                        self.params, self.state, B=1, nat=self.nat, eflag=False,
                    )
                torch.npu.synchronize()
                self._graph = g
                self._static_coords = static_c
                self._static_forces = F_g.reshape(self.nat, 3)
                self.n_graph_captures += 1
            elif self.dev.type == "cuda":
                stream = self._graph_stream or torch.cuda.Stream(device=self.dev)
                self._graph_stream = stream
                static_c = coords.detach().clone()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        v = torch.index_select(static_c, 0, self._cap_src) + self._cap_sh - torch.index_select(static_c, 0, self._cap_dst)
                        _, _ = self.force_fn(
                            v, self._cap_src, self._cap_dst, self._cap_pid, self._cap_mask_f, self.atype_act,
                            self.params, self.state, B=1, nat=self.nat, eflag=False,
                        )
                torch.cuda.synchronize()
                with torch.cuda.graph(g, stream=stream):
                    v = torch.index_select(static_c, 0, self._cap_src) + self._cap_sh - torch.index_select(static_c, 0, self._cap_dst)
                    _, F_g = self.force_fn(
                        v, self._cap_src, self._cap_dst, self._cap_pid, self._cap_mask_f, self.atype_act,
                        self.params, self.state, B=1, nat=self.nat, eflag=False,
                    )
                torch.cuda.synchronize()
                self._graph = g
                self._static_coords = static_c
                self._static_forces = F_g.reshape(self.nat, 3)
                self.n_graph_captures += 1
        except Exception:
            self._graph = None
            self._static_coords = None
            self._static_forces = None

    def _rebuild_neighbors(self, coords: torch.Tensor) -> None:
        if self.ascendc_engine is not None and hasattr(self.ascendc_engine, "rebuild_neighbors_native"):
            grew, _ = self.ascendc_engine.rebuild_neighbors_native(coords, self.box_np, self.r_skin)
            self.ref_coords = coords.detach().clone()
            self.n_rebuilds += 1
            if self.use_graph and ((self._graph is None) or grew):
                self._capture_force_graph(coords)
            return

        src, dst, sh = build_periodic_verlet_neighbors_device(coords, self.box, r_skin=self.r_skin)
        pid = self.atype_act[dst] * self.state.t_act + self.atype_act[src]
        E = int(src.shape[0])
        self.src = src
        self.dst = dst
        self.sh = sh
        self.pid = pid
        self.mask_f = torch.ones((E,), dtype=torch.float32, device=self.dev)
        self.ref_coords = coords.detach().clone()
        self.n_rebuilds += 1

        if self.ascendc_engine is not None:
            grew = self.ascendc_engine.update_neighbors_from_edges(src, dst, sh)
            if self.use_graph and ((self._graph is None) or grew):
                self._capture_force_graph(coords)
            return

        if not self.use_graph:
            return

        need_capture = (self._graph is None) or (E > self._edge_cap)
        if need_capture:
            cap = int(max(E * 1.25, E + 2048))
            self._edge_cap = cap
            self._cap_src = torch.zeros((cap,), dtype=torch.long, device=self.dev)
            self._cap_dst = torch.zeros((cap,), dtype=torch.long, device=self.dev)
            self._cap_sh = torch.zeros((cap, 3), dtype=torch.float32, device=self.dev)
            self._cap_pid = torch.zeros((cap,), dtype=torch.long, device=self.dev)
            self._cap_mask_f = torch.zeros((cap,), dtype=torch.float32, device=self.dev)

        # Update static-capacity buffers IN-PLACE (zero NPUGraph recapture on rebuild!)
        self._cap_src[:E].copy_(src)
        self._cap_dst[:E].copy_(dst)
        self._cap_sh[:E].copy_(sh)
        self._cap_pid[:E].copy_(pid)
        self._cap_mask_f[:E].fill_(1.0)
        if E < self._edge_cap:
            self._cap_src[E:].zero_()
            self._cap_dst[E:].zero_()
            self._cap_sh[E:].zero_()
            self._cap_pid[E:].zero_()
            self._cap_mask_f[E:].zero_()

        if need_capture:
            self._capture_force_graph(coords)

    def _maybe_rebuild(self, coords: torch.Tensor) -> None:
        if self.ref_coords is None:
            self._rebuild_neighbors(coords)
            return
        d = coords - self.ref_coords
        max_d2 = float((d * d).sum(dim=-1).max().item())
        if max_d2 > self.skin_thresh2:
            self._rebuild_neighbors(coords)

    @_no_grad()
    def eval_ef(self, coords: torch.Tensor, eflag: bool = False) -> Tuple[Optional[float], torch.Tensor]:
        assert self.src is not None and self.dst is not None and self.sh is not None
        if (not eflag) and (self._graph is not None) and (self._static_coords is not None) and (self._static_forces is not None):
            self._static_coords.copy_(coords)
            self._graph.replay()
            return None, self._static_forces
        if self.ascendc_engine is not None:
            E_t, F_t = self.ascendc_engine.launch(coords.contiguous(), eflag=eflag)
            e_val = float(E_t.item()) if (eflag and E_t is not None) else None
            return e_val, F_t.clone() if eflag else F_t
        edge_vec = torch.index_select(coords, 0, self.src) + self.sh - torch.index_select(coords, 0, self.dst)
        E_t, F_t = self.force_fn(
            edge_vec, self.src, self.dst, self.pid, self.mask_f, self.atype_act,
            self.params, self.state, B=1, nat=self.nat, eflag=eflag,
        )
        e_val = float(E_t.reshape(()).item()) if (eflag and E_t is not None) else None
        return e_val, F_t.reshape(self.nat, 3)

    def _kinetic_energy_ev(self, vel: torch.Tensor) -> float:
        ke = 0.5 * torch.sum(self.mass[:, None] * vel * vel) * AMU_A2_FS2_TO_EV
        return float(ke.item())

    def _init_velocities(self, temperature_k: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        # Maxwell-Boltzmann sigma_v = sqrt(kB * T * FORCE_TO_ACCEL / m) in A/fs
        sigma = torch.sqrt(KB_EV_PER_K * max(1.0, float(temperature_k)) * self.inv_mass.cpu())  # [N, 1]
        v = torch.randn((self.nat, 3), generator=g, dtype=torch.float32) * sigma
        # Remove net center-of-mass momentum
        m_cpu = self.mass.cpu()[:, None]
        v_cm = (v * m_cpu).sum(dim=0, keepdim=True) / m_cpu.sum()
        v = v - v_cm
        # Rescale to exact target T
        v_dev = v.to(self.dev)
        ke = self._kinetic_energy_ev(v_dev)
        target_ke = 1.5 * max(1, self.nat - 1) * KB_EV_PER_K * float(temperature_k)
        if ke > 1e-12:
            v_dev = v_dev * math.sqrt(target_ke / ke)
        return v_dev

    @_no_grad()
    def run(
        self,
        *,
        init_coords_a: np.ndarray,
        n_steps: int,
        dt_fs: float = 1.0,
        temperature_k: float = 300.0,
        ensemble: str = "nvt",  # "nvt" (BAOAB Langevin) or "nve" (Velocity Verlet)
        gamma_per_fs: float = 0.01,  # 100 fs damping time
        dump_interval: int = 25,
        check_skin_interval: int = 10,
        seed: int = 42,
        equil_steps: int = 0,
    ) -> MDTrajectoryResult:
        coords = torch.tensor(init_coords_a, dtype=torch.float32, device=self.dev).contiguous()
        vel = self._init_velocities(temperature_k, seed=seed).contiguous()
        self.n_rebuilds = 0
        self._rebuild_neighbors(coords)

        # BAOAB Langevin constants
        c1 = math.exp(-gamma_per_fs * dt_fs) if ensemble == "nvt" else 1.0
        c2_base = math.sqrt(max(0.0, 1.0 - c1 * c1))
        sigma_v = torch.sqrt(KB_EV_PER_K * max(1.0, float(temperature_k)) * self.inv_mass)  # [N, 1]
        noise_scale = c2_base * sigma_v
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
        # Exact zero-COM-momentum Langevin orthogonal projector: P = I - u u^T, u_i = sqrt(m_i / M).
        # Guarantees sum_i m_i * (sigma_i * xi_i) == 0 identically while preserving exact 3(N-1) DOF variance!
        m_cpu = self.mass.cpu()
        u_com = torch.sqrt(m_cpu / m_cpu.sum())[None, :, None]  # [1, N, 1]

        def _gen_zero_com_noise(slab_n: int) -> torch.Tensor:
            xi = torch.randn((slab_n, self.nat, 3), generator=rng, dtype=torch.float32)
            if self.nat > 1:
                xi = xi - (xi * u_com).sum(dim=1, keepdim=True) * u_com
            return xi

        # Fast-Path: Full Native CUDA Fused BAOAB/NVE Multi-Step Super-Graph (M x (k4 -> K1 -> K2 -> k5)!)
        if (
            self.ascendc_engine is not None
            and self.use_graph
            and self.dev.type == "cuda"
            and hasattr(self.ascendc_engine, "launch_fused_md_step")
        ):
            eng = self.ascendc_engine
            inv_mass_1d = self.inv_mass.reshape(-1).contiguous()
            noise_scale_1d = noise_scale.reshape(-1).contiguous()
            substeps = 5 if (
                n_steps % 5 == 0
                and equil_steps % 5 == 0
                and dump_interval % 5 == 0
                and check_skin_interval % 5 == 0
            ) else 1
            slab_len = 500  # divisible by 5 & 1
            noise_slab = _gen_zero_com_noise(slab_len).to(self.dev).contiguous()
            step_buf = torch.zeros((4,), dtype=torch.int32, device=self.dev)
            half_dt = 0.5 * dt_fs
            is_nvt = ensemble == "nvt"
            md_stream = torch.cuda.Stream(device=self.dev)
            has_native_nb = hasattr(eng, "rebuild_neighbors_native")

            def _capture_full_md_graph():
                torch.cuda.synchronize(self.dev)
                c_bak = coords.clone()
                v_bak = vel.clone()
                f_bak = eng.F_out.clone()
                s_bak = step_buf.clone()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(md_stream):
                    for _ in range(2):
                        eng.launch_fused_md_step(
                            coords, vel, inv_mass_1d, noise_scale_1d, noise_slab, step_buf,
                            half_dt=half_dt, c1=c1, is_nvt=is_nvt, slab_len=slab_len,
                        )
                torch.cuda.synchronize(self.dev)
                coords.copy_(c_bak)
                vel.copy_(v_bak)
                eng.F_out.copy_(f_bak)
                step_buf.copy_(s_bak)
                with torch.cuda.graph(g, stream=md_stream):
                    for _ in range(substeps):
                        eng.launch_fused_md_step(
                            coords, vel, inv_mass_1d, noise_scale_1d, noise_slab, step_buf,
                            half_dt=half_dt, c1=c1, is_nvt=is_nvt, slab_len=slab_len,
                        )
                torch.cuda.synchronize(self.dev)
                coords.copy_(c_bak)
                vel.copy_(v_bak)
                eng.F_out.copy_(f_bak)
                step_buf.copy_(s_bak)
                self.n_graph_captures += 1
                return g

            def _maybe_rebuild_fused():
                nonlocal md_graph
                d = coords - self.ref_coords
                if float((d * d).sum(dim=-1).max().item()) > self.skin_thresh2:
                    if has_native_nb:
                        grew, _ = eng.rebuild_neighbors_native(coords, self.box_np, self.r_skin)
                    else:
                        src, dst, sh = build_periodic_verlet_neighbors_device(coords, self.box, r_skin=self.r_skin)
                        self.src, self.dst, self.sh = src, dst, sh
                        grew = eng.update_neighbors_from_edges(src, dst, sh)
                    self.ref_coords = coords.detach().clone()
                    self.n_rebuilds += 1
                    if grew:
                        md_graph = _capture_full_md_graph()

            # Initialize F_out at t=0 and capture fused MD CUDAGraph
            self.n_graph_captures = 0
            eng.launch(coords, eflag=True)
            md_graph = _capture_full_md_graph()

            slab_used = 0
            for step in range(substeps, equil_steps + 1, substeps):
                if is_nvt and slab_used >= slab_len:
                    noise_slab.copy_(_gen_zero_com_noise(slab_len), non_blocking=True)
                    slab_used = 0
                md_graph.replay()
                slab_used += substeps
                if step % check_skin_interval == 0:
                    _maybe_rebuild_fused()

            # Production trajectory
            times_list: List[float] = []
            coords_list: List[np.ndarray] = []
            temps_list: List[float] = []
            pe_list: List[float] = []
            ke_list: List[float] = []

            e_init_t, _ = eng.launch(coords, eflag=True)
            ke_init = self._kinetic_energy_ev(vel)
            dof = 3.0 * max(1, self.nat - 1)
            times_list.append(0.0)
            coords_list.append(coords.detach().cpu().numpy().copy())
            pe_list.append(float(e_init_t.item()))
            ke_list.append(ke_init)
            temps_list.append(2.0 * ke_init / (dof * KB_EV_PER_K))

            dev_sync(self.dev)
            t0 = time.perf_counter()

            for step in range(substeps, n_steps + 1, substeps):
                if is_nvt and slab_used >= slab_len:
                    noise_slab.copy_(_gen_zero_com_noise(slab_len), non_blocking=True)
                    slab_used = 0
                md_graph.replay()
                slab_used += substeps
                if step % check_skin_interval == 0:
                    _maybe_rebuild_fused()
                if (step % dump_interval == 0) or (step == n_steps):
                    e_val = float(eng.y_out.sum().item())
                    ke = self._kinetic_energy_ev(vel)
                    times_list.append(step * dt_fs / 1000.0)
                    coords_list.append(coords.detach().cpu().numpy().copy())
                    pe_list.append(e_val)
                    ke_list.append(ke)
                    temps_list.append(2.0 * ke / (dof * KB_EV_PER_K))

            dev_sync(self.dev)
            wall_s = time.perf_counter() - t0
            pe_arr = np.asarray(pe_list, dtype=np.float64)
            ke_arr = np.asarray(ke_list, dtype=np.float64)
            tot_arr = pe_arr + ke_arr
            t_arr = np.asarray(times_list, dtype=np.float64)
            total_ps = max(1e-6, float(t_arr[-1]))
            drift = float(np.max(np.abs(tot_arr - tot_arr[0]))) / (self.nat * total_ps)
            return MDTrajectoryResult(
                symbols=self.symbols,
                box_a=self.box_np,
                times_ps=t_arr,
                unwrapped_coords_a=np.stack(coords_list, axis=0),
                temperatures_k=np.asarray(temps_list, dtype=np.float64),
                potential_e_ev=pe_arr,
                kinetic_e_ev=ke_arr,
                total_e_ev=tot_arr,
                n_steps=n_steps,
                dt_fs=dt_fs,
                wall_time_s=wall_s,
                ms_per_step=(wall_s * 1000.0 / max(1, n_steps)),
                n_neighbor_rebuilds=self.n_rebuilds,
                nve_drift_ev_per_atom_per_ps=drift,
            )

        # Slab-batched RNG (eliminates per-step CPU->NPU H2D noise transfer overhead!)
        noise_slab = None
        slab_len = 512
        slab_idx = slab_len

        def _next_xi() -> torch.Tensor:
            nonlocal noise_slab, slab_idx
            if slab_idx >= slab_len or noise_slab is None:
                noise_slab = _gen_zero_com_noise(slab_len).to(self.dev)
                slab_idx = 0
            x = noise_slab[slab_idx]
            slab_idx += 1
            return x

        e0, forces = self.eval_ef(coords, eflag=True)
        half_dt = 0.5 * dt_fs

        # Optional equilibration (not recorded in production MSD)
        for step in range(equil_steps):
            vel.add_(forces * self.inv_mass, alpha=half_dt)
            coords.add_(vel, alpha=half_dt)
            if ensemble == "nvt":
                vel.mul_(c1).add_(noise_scale * _next_xi())
            coords.add_(vel, alpha=half_dt)
            if (step + 1) % check_skin_interval == 0:
                self._maybe_rebuild(coords)
            _, forces = self.eval_ef(coords, eflag=False)
            vel.add_(forces * self.inv_mass, alpha=half_dt)

        # Production trajectory
        times_list: List[float] = []
        coords_list: List[np.ndarray] = []
        temps_list: List[float] = []
        pe_list: List[float] = []
        ke_list: List[float] = []

        e_init, forces = self.eval_ef(coords, eflag=True)
        ke_init = self._kinetic_energy_ev(vel)
        dof = 3.0 * max(1, self.nat - 1)
        times_list.append(0.0)
        coords_list.append(coords.detach().cpu().numpy().copy())
        pe_list.append(float(e_init or 0.0))
        ke_list.append(ke_init)
        temps_list.append(2.0 * ke_init / (dof * KB_EV_PER_K))

        dev_sync(self.dev)
        t0 = time.perf_counter()

        for step in range(1, n_steps + 1):
            # B: half velocity kick
            vel.add_(forces * self.inv_mass, alpha=half_dt)
            # A: half drift
            coords.add_(vel, alpha=half_dt)
            # O: Ornstein-Uhlenbeck thermostat (NVT only)
            if ensemble == "nvt":
                vel.mul_(c1).add_(noise_scale * _next_xi())
            # A: second half drift
            coords.add_(vel, alpha=half_dt)

            if step % check_skin_interval == 0:
                self._maybe_rebuild(coords)

            need_dump = (step % dump_interval == 0) or (step == n_steps)
            e_val, forces = self.eval_ef(coords, eflag=need_dump)
            # B: second half velocity kick
            vel.add_(forces * self.inv_mass, alpha=half_dt)

            if need_dump:
                ke = self._kinetic_energy_ev(vel)
                times_list.append(step * dt_fs / 1000.0)
                coords_list.append(coords.detach().cpu().numpy().copy())
                pe_list.append(float(e_val or 0.0))
                ke_list.append(ke)
                temps_list.append(2.0 * ke / (dof * KB_EV_PER_K))

        dev_sync(self.dev)
        wall_s = time.perf_counter() - t0
        pe_arr = np.asarray(pe_list, dtype=np.float64)
        ke_arr = np.asarray(ke_list, dtype=np.float64)
        tot_arr = pe_arr + ke_arr
        t_arr = np.asarray(times_list, dtype=np.float64)
        total_ps = max(1e-6, float(t_arr[-1]))
        drift = float(np.max(np.abs(tot_arr - tot_arr[0]))) / (self.nat * total_ps)

        return MDTrajectoryResult(
            symbols=self.symbols,
            box_a=self.box_np,
            times_ps=t_arr,
            unwrapped_coords_a=np.stack(coords_list, axis=0),
            temperatures_k=np.asarray(temps_list, dtype=np.float64),
            potential_e_ev=pe_arr,
            kinetic_e_ev=ke_arr,
            total_e_ev=tot_arr,
            n_steps=n_steps,
            dt_fs=dt_fs,
            wall_time_s=wall_s,
            ms_per_step=(wall_s * 1000.0 / max(1, n_steps)),
            n_neighbor_rebuilds=self.n_rebuilds,
            nve_drift_ev_per_atom_per_ps=drift,
        )
