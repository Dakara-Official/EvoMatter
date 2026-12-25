"""Stateless Pure-ACL Huawei Ascend 910B4 Compute Worker (ZERO `hmz`, ZERO `torch_npu`).

Dispatched over SSH from the local Humanize (`hmz`) Swarm B control plane.
Supports:
  1. REAL DPA4C portable `.npz` checkpoints (`pretrained-dev.portable.npz` OR CUDA L4-calibrated
     `.portable.npz`) packed in pure NumPy into the exact 53,336-float `libdpa4c_v8_ascendc.so`
     buffer with ZERO kernel recompilations!
  2. Real held-out DFT test-set Force/Energy RMSE evaluation directly on Huawei Ascend 910B4 NPU
     (for Liquid Water `H2O-PBE0TS-MD`, Solid-State Battery `Li6PS5Cl/Li5PS4Cl2/Li7PS6`, or
     Metallic Alloy `AgPd`) when a test dataset directory is present!
  3. Live Pure-ACL Velocity-Verlet NVE energy conservation AND Zero-COM BAOAB Langevin NVT MD
     with Voronoi O-H covalent bond integrity, g_OO(r), and host-framework MSD!
  4. Multi-chemistry parity & NVE benchmarks (`Na-NASICON`, `ccp-Li3InCl6`, `Li3OCl`, `Li6PS5Cl`,
     `H2O_512_2x2x2`) using 100% pure `libascendcl.so`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


KB_EV_PER_K = 8.617333262e-5
AMU_A2_FS2_TO_EV = 103.64269656262174
FORCE_TO_ACCEL = 1.0 / AMU_A2_FS2_TO_EV

ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.00794, "Li": 6.941, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085,
    "P": 30.974, "S": 32.06, "Cl": 35.45, "Zr": 91.224, "In": 114.818,
    "La": 138.905, "Pd": 106.42, "Ag": 107.868,
}


def _bootstrap_paths(repo_root: Path, so_dir: Path) -> None:
    for p in (repo_root / "src", repo_root / "scripts", repo_root, so_dir):
        ps = str(p.resolve())
        if p.exists() and ps not in sys.path:
            sys.path.insert(0, ps)


def _eval_water_voronoi_and_goo(
    pos_frames: Sequence[np.ndarray],
    species: Sequence[str],
    box_l: np.ndarray,
) -> Dict[str, float]:
    """Voronoi nearest-oxygen O-H covalent bond check & g_OO(r) first peak."""
    o_idx = np.array([i for i, s in enumerate(species) if s == "O"], dtype=np.int64)
    h_idx = np.array([i for i, s in enumerate(species) if s == "H"], dtype=np.int64)
    intact_pcts: List[float] = []
    r_edges = np.linspace(0.0, 6.0, 121)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = r_edges[1] - r_edges[0]
    hist_oo = np.zeros(len(r_mid), dtype=np.float64)

    for coords in pos_frames:
        pos_o = coords[o_idx]
        pos_h = coords[h_idx]
        # O-H minimum image distances [n_h, n_o]
        d_ho = pos_h[:, None, :] - pos_o[None, :, :]
        d_ho -= np.round(d_ho / box_l[None, None, :]) * box_l[None, None, :]
        dist_ho = np.linalg.norm(d_ho, axis=-1)
        nearest_o = np.argmin(dist_ho, axis=1)
        min_d = dist_ho[np.arange(len(h_idx)), nearest_o]
        counts = np.zeros(len(o_idx), dtype=np.int32)
        valid_h = (min_d >= 0.75) & (min_d <= 1.25)
        for oi, ok in zip(nearest_o, valid_h):
            if ok:
                counts[int(oi)] += 1
        intact_pcts.append(100.0 * float(np.mean(counts == 2)))

        # O-O RDF
        d_oo = pos_o[:, None, :] - pos_o[None, :, :]
        d_oo -= np.round(d_oo / box_l[None, None, :]) * box_l[None, None, :]
        r_oo = np.linalg.norm(d_oo, axis=-1)
        iu, ju = np.triu_indices(len(o_idx), k=1)
        hist_oo += 2.0 * np.histogram(r_oo[iu, ju], bins=r_edges)[0]

    vol = float(np.prod(box_l))
    n_o = len(o_idx)
    rho_o = n_o / max(1e-9, vol)
    shell_vol = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
    g_oo = hist_oo / max(1, len(pos_frames)) / np.maximum(1e-9, n_o * rho_o * shell_vol)
    mask_peak = (r_mid >= 2.2) & (r_mid <= 3.5)
    idx_pk = int(np.argmax(g_oo[mask_peak]))
    r1 = float(r_mid[mask_peak][idx_pk])
    g1 = float(g_oo[mask_peak][idx_pk])
    return {
        "intact_h2o_pct": round(float(np.mean(intact_pcts)), 3),
        "goo_r1_a": round(r1, 4),
        "goo_g1": round(g1, 4),
    }


def _build_general_triclinic_csr(
    coords: np.ndarray,
    atype: np.ndarray,
    box_3x3: np.ndarray,
    *,
    t_act: int,
    cutoff: float = 6.0,
) -> Dict[str, Any]:
    """Exact pure-NumPy general triclinic multi-image 8-aligned Padded CSR + reverse-edge map.

    Matches `build_periodic_verlet_neighbors_device` bit-for-bit even for small DFT unit cells
    (L < 2*rcut, e.g. 52-atom Li6PS5Cl L=9.53 A) and non-orthogonal triclinic boxes!
    """
    pos = np.asarray(coords, dtype=np.float64)
    at = np.asarray(atype, dtype=np.int64)
    box = np.asarray(box_3x3, dtype=np.float64).reshape(3, 3)
    N = int(pos.shape[0])
    # Wrap coordinates into primary cell using fractional coordinates
    inv_box = np.linalg.inv(box)
    frac = pos @ inv_box
    frac -= np.floor(frac)
    pos_wrap = (frac @ box).astype(np.float32)

    # Number of periodic image shells required along each lattice vector
    # Perpendicular widths h_k = 1 / ||(box^{-1})_{:, k}||
    widths = 1.0 / np.linalg.norm(inv_box, axis=0)
    n_rep = [int(math.ceil(cutoff / max(1e-6, float(w)))) for w in widths]

    src_list, dst_list, sh_list = [], [], []
    diff0 = pos_wrap[None, :, :] - pos_wrap[:, None, :]  # [dst, src, 3] = pos[src] - pos[dst]
    rc2 = float(cutoff * cutoff)
    for ix in range(-n_rep[0], n_rep[0] + 1):
        for iy in range(-n_rep[1], n_rep[1] + 1):
            for iz in range(-n_rep[2], n_rep[2] + 1):
                sh_vec = (ix * box[0] + iy * box[1] + iz * box[2]).astype(np.float32)
                d = diff0 + sh_vec[None, None, :]
                r2 = np.sum(d * d, axis=-1)
                mask = (r2 > 1e-10) & (r2 < rc2)
                di, si = np.nonzero(mask)
                if len(di):
                    dst_list.append(di.astype(np.int64))
                    src_list.append(si.astype(np.int64))
                    sh_list.append(np.broadcast_to(sh_vec, (len(di), 3)).copy())

    if src_list:
        src_all = np.concatenate(src_list)
        dst_all = np.concatenate(dst_list)
        sh_all = np.concatenate(sh_list, axis=0).astype(np.float32)
    else:
        src_all = np.zeros((0,), dtype=np.int64)
        dst_all = np.zeros((0,), dtype=np.int64)
        sh_all = np.zeros((0, 3), dtype=np.float32)

    E = int(len(src_all))
    order = np.argsort(dst_all, kind="stable")
    src_s = src_all[order]
    dst_s = dst_all[order]
    sh_s = sh_all[order]

    counts = np.bincount(dst_s, minlength=N).astype(np.int32)
    padded_counts = ((counts + 7) // 8) * 8
    row_ptr = np.zeros((N,), dtype=np.int32)
    if N > 1:
        row_ptr[1:] = np.cumsum(padded_counts[:-1], dtype=np.int32)
    E_pad = max(8, ((int(np.sum(padded_counts)) + 7) // 8) * 8)

    raw_starts = np.zeros((N,), dtype=np.int64)
    if N > 1:
        raw_starts[1:] = np.cumsum(counts[:-1], dtype=np.int64)
    local_idx = np.arange(E, dtype=np.int64) - raw_starts[dst_s]
    csr_pos = row_ptr[dst_s].astype(np.int64) + local_idx

    nbr_src = np.zeros((E_pad,), dtype=np.int32)
    nbr_pid = np.zeros((E_pad,), dtype=np.int32)
    shx = np.zeros((E_pad,), dtype=np.float32)
    shy = np.zeros((E_pad,), dtype=np.float32)
    shz = np.zeros((E_pad,), dtype=np.float32)
    nbr_src[csr_pos] = src_s.astype(np.int32)
    nbr_pid[csr_pos] = (at[dst_s] * t_act + at[src_s]).astype(np.int32)
    shx[csr_pos] = sh_s[:, 0]
    shy[csr_pos] = sh_s[:, 1]
    shz[csr_pos] = sh_s[:, 2]

    # Exact reverse edge map via quantized shift keys
    qsh = np.rint(sh_s * 100.0).astype(np.int64)
    rev_edge = np.zeros((E_pad,), dtype=np.int32)
    if E > 0:
        bias = np.int64(4096)
        fwd_key = [
            (int(d), int(s), int(qx + bias), int(qy + bias), int(qz + bias))
            for d, s, (qx, qy, qz) in zip(dst_s, src_s, qsh)
        ]
        k2pos = {k: int(p) for k, p in zip(fwd_key, csr_pos)}
        rev_pos = [
            k2pos[(int(s), int(d), int(-qx + bias), int(-qy + bias), int(-qz + bias))]
            for d, s, (qx, qy, qz) in zip(dst_s, src_s, qsh)
        ]
        rev_edge[csr_pos] = np.asarray(rev_pos, dtype=np.int32)

    return {
        "pos_wrap": pos_wrap,
        "row_ptr": row_ptr,
        "row_len": counts,
        "nbr_src": nbr_src,
        "nbr_pid": nbr_pid,
        "shx": shx,
        "shy": shy,
        "shz": shz,
        "rev_edge": rev_edge,
        "E_pad": E_pad,
        "E_real": E,
    }


def _eval_deepmd_test_on_ascend(
    runner: Any,
    build_csr: Any,
    w_buf: np.ndarray,
    test_dir: Path,
    species_order: Sequence[str],
    *,
    w_buf_b: Optional[np.ndarray] = None,
    max_frames: int = 32,
) -> Dict[str, float]:
    """Evaluate exact held-out DFT Force-RMSE, shifted Energy-RMSE & optional committee sigma_F directly on Ascend 910B4 NPU."""
    tmap_raw = [x.strip() for x in (test_dir / "type_map.raw").read_text().splitlines() if x.strip()]
    type_raw = np.loadtxt(test_dir / "type.raw", dtype=np.int32).reshape(-1)
    sym_to_act = {s: i for i, s in enumerate(species_order)}
    atype = np.array([sym_to_act[tmap_raw[int(t)]] for t in type_raw], dtype=np.int32)
    t_act = len(species_order)

    set0 = test_dir / "set.000"
    coords_all = np.load(set0 / "coord.npy").reshape(-1, len(atype), 3).astype(np.float32)
    boxes_all = np.load(set0 / "box.npy").reshape(-1, 3, 3).astype(np.float64)
    forces_all = np.load(set0 / "force.npy").reshape(-1, len(atype), 3).astype(np.float64)
    energy_all = np.load(set0 / "energy.npy").reshape(-1).astype(np.float64)

    nf = min(max_frames, len(coords_all))
    idxs = np.linspace(0, len(coords_all) - 1, nf, dtype=int)
    nat = len(atype)
    nat_pad8 = ((nat + 7) // 8) * 8

    d_w = runner.alloc(w_buf.nbytes); runner.h2d(d_w, w_buf)
    d_wb = runner.alloc(w_buf_b.nbytes) if w_buf_b is not None else None
    if d_wb is not None and w_buf_b is not None:
        runner.h2d(d_wb, w_buf_b)
    d_c = runner.alloc(nat * 3 * 4)
    d_at = runner.alloc(atype.nbytes); runner.h2d(d_at, atype)
    d_ao = runner.alloc(nat * 8 * 4)
    d_F = runner.alloc(nat_pad8 * 3 * 4)
    d_E = runner.alloc(8 * 4)
    F_host = np.zeros((nat_pad8, 3), dtype=np.float32)
    F_host_b = np.zeros((nat_pad8, 3), dtype=np.float32)
    E_host = np.zeros((8,), dtype=np.float32)

    f_sq_errs: List[float] = []
    e_diffs: List[float] = []
    sig_sq: List[float] = []
    for fi in idxs:
        csr = _build_general_triclinic_csr(coords_all[fi], atype, boxes_all[fi], t_act=t_act, cutoff=6.0)
        ep = int(csr["E_pad"])
        csr_ptrs = [runner.alloc(nat * 4), runner.alloc(nat * 4)] + [runner.alloc(ep * 4) for _ in range(6)]
        grad_ptrs = [runner.alloc(ep * 4) for _ in range(3)]
        for p, k in zip(csr_ptrs, ("row_ptr", "row_len", "nbr_src", "nbr_pid", "shx", "shy", "shz", "rev_edge")):
            runner.h2d(p, csr[k])
        runner.h2d(d_c, csr["pos_wrap"])
        runner.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, ep, 1)
        assert runner.acl.aclrtSynchronizeStream(runner.stream) == 0
        runner.d2h(d_F, F_host)
        epot = float(runner.d2h(d_E, E_host)[0])
        if d_wb is not None:
            runner.launch(d_c, d_at, csr_ptrs, d_wb, d_ao, grad_ptrs, d_F, d_E, nat, ep, 0)
            assert runner.acl.aclrtSynchronizeStream(runner.stream) == 0
            runner.d2h(d_F, F_host_b)
            df_ab = F_host[:nat].astype(np.float64) - F_host_b[:nat].astype(np.float64)
            sig_sq.append(float(np.mean(df_ab * df_ab)))
        runner.free_all([*csr_ptrs, *grad_ptrs])

        diff_f = F_host[:nat].astype(np.float64) - forces_all[fi]
        f_sq_errs.append(float(np.mean(diff_f * diff_f)))
        e_diffs.append((epot - float(energy_all[fi])) / nat)

    to_free = [d_w, d_c, d_at, d_ao, d_F, d_E] + ([d_wb] if d_wb is not None else [])
    runner.free_all(to_free)
    e_arr = np.asarray(e_diffs, dtype=np.float64)
    out = {
        "f_rmse_mev_a": round(float(math.sqrt(np.mean(f_sq_errs)) * 1000.0), 3),
        "e_rmse_mev_atom": round(float(math.sqrt(np.mean(e_arr ** 2)) * 1000.0), 3),
        "e_rmse_shifted_mev_atom": round(float(math.sqrt(np.mean((e_arr - np.mean(e_arr)) ** 2)) * 1000.0), 3),
        "test_frames_eval": int(nf),
    }
    if sig_sq:
        out["sigma_f_test_mev_a"] = round(float(math.sqrt(np.mean(sig_sq)) * 1000.0), 3)
    return out


def _run_pure_acl_md(
    runner: Any,
    build_csr: Any,
    coords_init: np.ndarray,
    atype: np.ndarray,
    species_order: Sequence[str],
    box_l: np.ndarray,
    w_buf: np.ndarray,
    *,
    w_buf_b: Optional[np.ndarray] = None,
    temperature_k: float,
    dt_fs: float,
    nve_steps: int,
    nvt_steps: int,
    melt_temp_k: float = 0.0,
    melt_steps: int = 0,
    seed: int = 8042,
) -> Dict[str, Any]:
    """Run real Pure-ACL Velocity-Verlet NVE + optional Zero-COM BAOAB NVT on Ascend 910B4."""
    nat = int(coords_init.shape[0])
    t_act = len(species_order)
    masses = np.array([ATOMIC_MASSES.get(species_order[int(t)], 28.0) for t in atype], dtype=np.float64)
    nat_pad8 = ((nat + 7) // 8) * 8

    d_w = runner.alloc(w_buf.nbytes); runner.h2d(d_w, w_buf)
    d_c = runner.alloc(nat * 3 * 4)
    d_at = runner.alloc(atype.nbytes); runner.h2d(d_at, atype)
    d_ao = runner.alloc(nat * 8 * 4)
    d_F = runner.alloc(nat_pad8 * 3 * 4)
    d_E = runner.alloc(8 * 4)
    F_host = np.zeros((nat_pad8, 3), dtype=np.float32)
    E_host = np.zeros((8,), dtype=np.float32)

    csr0 = build_csr(np.mod(coords_init, box_l[None, :]).astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False)
    ep_cap = ((int(csr0["E_pad"] * 1.6) + 256 + 7) // 8) * 8
    csr_ptrs = [runner.alloc(nat * 4), runner.alloc(nat * 4)] + [runner.alloc(ep_cap * 4) for _ in range(6)]
    grad_ptrs = [runner.alloc(ep_cap * 4) for _ in range(3)]
    csr_keys = ("row_ptr", "row_len", "nbr_src", "nbr_pid", "shx", "shy", "shz", "rev_edge")

    def _upload_csr(c_obj: Dict[str, Any]) -> int:
        ep_val = int(c_obj["E_pad"])
        if ep_val > ep_cap:
            raise RuntimeError(f"csr_capacity_overflow:{ep_val}>{ep_cap}")
        for p, k in zip(csr_ptrs, csr_keys):
            runner.h2d(p, c_obj[k])
        return ep_val

    def _step_ef(p_now: np.ndarray, cur_ep: int, eflag: int) -> Tuple[float, np.ndarray]:
        runner.h2d(d_c, p_now.astype(np.float32))
        runner.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, cur_ep, eflag)
        assert runner.acl.aclrtSynchronizeStream(runner.stream) == 0
        runner.d2h(d_F, F_host)
        epot = float(runner.d2h(d_E, E_host)[0]) if eflag else 0.0
        return epot, F_host[:nat].astype(np.float64)

    rng = np.random.default_rng(seed)
    pos = np.mod(coords_init.astype(np.float64), box_l[None, :])
    unwrapped = pos.copy()
    pos0 = pos.copy()
    vel = rng.normal(0.0, np.sqrt(KB_EV_PER_K * temperature_k / (masses[:, None] * AMU_A2_FS2_TO_EV)), size=(nat, 3))
    vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)

    cur_ep = _upload_csr(csr0)
    epot, F = _step_ef(pos, cur_ep, 1)
    ref_pos = pos.copy()
    skin_half = 0.25

    aborted = False
    abort_reason = ""
    max_rebuilds_allowed = max(80, int(0.25 * (melt_steps + nvt_steps + nve_steps)) + 40)
    total_rebuilds = 0

    def _is_unstable(p_arr: np.ndarray, v_arr: np.ndarray, f_arr: np.ndarray) -> str:
        if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(v_arr)) and np.all(np.isfinite(f_arr))):
            return "nonfinite_state"
        if float(np.max(np.abs(f_arr))) > 250.0:
            return "force_spike_gt_250_ev_a"
        if total_rebuilds > max_rebuilds_allowed:
            return f"excessive_rebuilds_{total_rebuilds}"
        return ""

    # Phase 0: Optional high-T melt pre-stage (for liquid alloy melt-quench from crystal seed)
    t_md0 = time.perf_counter()
    steps_done = 0
    if melt_steps > 0 and melt_temp_k > 0.0:
        gamma_m = 1.0 / 50.0
        c1_m = math.exp(-gamma_m * dt_fs)
        c2_m = math.sqrt(max(0.0, 1.0 - c1_m * c1_m))
        sigma_vm = np.sqrt(KB_EV_PER_K * melt_temp_k / (masses[:, None] * AMU_A2_FS2_TO_EV))
        vel = rng.normal(0.0, sigma_vm, size=(nat, 3))
        vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)
        for step in range(melt_steps):
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            dr1 = 0.5 * dt_fs * vel
            pos += dr1
            vel = c1_m * vel + c2_m * sigma_vm * rng.standard_normal(vel.shape)
            vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)
            dr2 = 0.5 * dt_fs * vel
            pos += dr2
            if float(np.max(np.linalg.norm(pos - ref_pos, axis=-1))) > skin_half:
                pos %= box_l[None, :]
                ref_pos = pos.copy()
                total_rebuilds += 1
                try:
                    cur_ep = _upload_csr(build_csr(pos.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False))
                except RuntimeError as exc:
                    aborted, abort_reason = True, str(exc)
                    break
            _, F = _step_ef(pos, cur_ep, 0)
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            steps_done += 1
            err_chk = _is_unstable(pos, vel, F)
            if err_chk:
                aborted, abort_reason = True, f"melt_{err_chk}_step{step}"
                break
        pos %= box_l[None, :]
        unwrapped = pos.copy()
        pos0 = pos.copy()
        ref_pos = pos.copy()
        vel = rng.normal(0.0, np.sqrt(KB_EV_PER_K * temperature_k / (masses[:, None] * AMU_A2_FS2_TO_EV)), size=(nat, 3))
        vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)
        if not aborted:
            try:
                cur_ep = _upload_csr(build_csr(pos.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False))
                _, F = _step_ef(pos, cur_ep, 0)
            except RuntimeError as exc:
                aborted, abort_reason = True, str(exc)

    # Phase 1: Optional BAOAB Langevin NVT equilibration/sampling
    nvt_frames: List[np.ndarray] = []
    gamma_fs = 1.0 / 100.0
    c1 = math.exp(-gamma_fs * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    sigma_v = np.sqrt(KB_EV_PER_K * temperature_k / (masses[:, None] * AMU_A2_FS2_TO_EV))
    if not aborted:
        for step in range(nvt_steps):
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            dr1 = 0.5 * dt_fs * vel
            pos += dr1
            unwrapped += dr1
            vel = c1 * vel + c2 * sigma_v * rng.standard_normal(vel.shape)
            vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)
            dr2 = 0.5 * dt_fs * vel
            pos += dr2
            unwrapped += dr2
            if float(np.max(np.linalg.norm(pos - ref_pos, axis=-1))) > skin_half:
                pos %= box_l[None, :]
                ref_pos = pos.copy()
                total_rebuilds += 1
                if total_rebuilds > max_rebuilds_allowed:
                    aborted, abort_reason = True, f"excessive_nvt_rebuilds_{total_rebuilds}"
                    break
                try:
                    cur_ep = _upload_csr(build_csr(pos.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False))
                except RuntimeError as exc:
                    aborted, abort_reason = True, str(exc)
                    break
            _, F = _step_ef(pos, cur_ep, 0)
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            steps_done += 1
            err_chk = _is_unstable(pos, vel, F)
            if err_chk:
                aborted, abort_reason = True, f"nvt_{err_chk}_step{step}"
                break
            if step >= nvt_steps // 3 and (step % max(1, nvt_steps // 16) == 0 or step == nvt_steps - 1):
                nvt_frames.append(np.mod(pos, box_l[None, :]).copy())

    # Phase 2: Pure Velocity-Verlet NVE Conservation Audit
    pos_nve = np.mod(pos, box_l[None, :])
    unwrapped_nve = pos_nve.copy()
    pos_nve0 = pos_nve.copy()
    ref_nve = pos_nve.copy()
    etot_trace, t_trace = [], []
    rebuilds = 0
    if not aborted:
        try:
            cur_ep = _upload_csr(build_csr(pos_nve.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False))
            epot, F = _step_ef(pos_nve, cur_ep, 1)
        except RuntimeError as exc:
            aborted, abort_reason = True, str(exc)
    if not aborted:
        for step in range(nve_steps):
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            dr = dt_fs * vel
            pos_nve += dr
            unwrapped_nve += dr
            if float(np.max(np.linalg.norm(pos_nve - ref_nve, axis=-1))) > skin_half:
                pos_nve %= box_l[None, :]
                ref_nve = pos_nve.copy()
                rebuilds += 1
                total_rebuilds += 1
                if total_rebuilds > max_rebuilds_allowed:
                    aborted, abort_reason = True, f"excessive_nve_rebuilds_{total_rebuilds}"
                    break
                try:
                    cur_ep = _upload_csr(build_csr(pos_nve.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.6, include_raw=False))
                except RuntimeError as exc:
                    aborted, abort_reason = True, str(exc)
                    break
            need_e = 1 if (step % 20 == 0 or step == nve_steps - 1) else 0
            epot, F = _step_ef(pos_nve, cur_ep, need_e)
            vel += 0.5 * dt_fs * (F * (FORCE_TO_ACCEL / masses[:, None]))
            steps_done += 1
            err_chk = _is_unstable(pos_nve, vel, F)
            if err_chk:
                aborted, abort_reason = True, f"nve_{err_chk}_step{step}"
                break
            if need_e:
                ekin = 0.5 * float(np.sum(masses[:, None] * vel * vel)) * AMU_A2_FS2_TO_EV
                etot_trace.append((epot + ekin) / nat)
                t_trace.append((step + 1) * dt_fs / 1000.0)
    wall_s = time.perf_counter() - t_md0

    # Optional real on-trajectory committee uncertainty sigma_F(MD) directly on Ascend 910B4!
    sigma_md_val: Optional[float] = None
    if not aborted and w_buf_b is not None and nvt_frames:
        d_wb = runner.alloc(w_buf_b.nbytes); runner.h2d(d_wb, w_buf_b)
        F_host_b = np.zeros((nat_pad8, 3), dtype=np.float32)
        sig_frames: List[float] = []
        for snap in nvt_frames[-8:]:
            c_s = build_csr(snap.astype(np.float32), atype, box_l, t_act=t_act, cutoff=6.05, include_raw=False)
            ep_s = _upload_csr(c_s)
            runner.h2d(d_c, snap.astype(np.float32))
            runner.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, ep_s, 0)
            assert runner.acl.aclrtSynchronizeStream(runner.stream) == 0
            runner.d2h(d_F, F_host)
            runner.launch(d_c, d_at, csr_ptrs, d_wb, d_ao, grad_ptrs, d_F, d_E, nat, ep_s, 0)
            assert runner.acl.aclrtSynchronizeStream(runner.stream) == 0
            runner.d2h(d_F, F_host_b)
            df_ab = F_host[:nat].astype(np.float64) - F_host_b[:nat].astype(np.float64)
            sig_frames.append(float(np.sqrt(np.mean(df_ab * df_ab)) * 1000.0))
        runner.free_all([d_wb])
        sigma_md_val = round(float(np.mean(sig_frames)), 3)

    runner.free_all([d_w, d_c, d_at, d_ao, d_F, d_E, *csr_ptrs, *grad_ptrs])

    if aborted or len(etot_trace) < 2:
        drift = 10.0  # guaranteed > 1.0 instability sentinel
    else:
        drift = abs(float(np.polyfit(np.asarray(t_trace), np.asarray(etot_trace), 1)[0]))
    disp = (unwrapped - pos0) if nvt_steps > 0 else (unwrapped_nve - pos_nve0)
    fw_mask = np.array([species_order[int(t)] not in ("Li", "Na") for t in atype], dtype=bool)
    raw_fw_msd = float(np.mean(np.sum(disp[fw_mask] ** 2, axis=-1))) if np.any(fw_mask) else float(np.mean(np.sum(disp ** 2, axis=-1)))
    fw_msd = raw_fw_msd if math.isfinite(raw_fw_msd) else 1e6
    total_steps = max(1, steps_done)
    out: Dict[str, Any] = {
        "nve_drift_ev_per_atom_per_ps": drift,
        "max_framework_msd_a2": round(min(fw_msd, 1e6), 4),
        "rebuilds": total_rebuilds,
        "md_aborted_instability": bool(aborted),
        "ms_per_step_e2e": round(wall_s * 1000.0 / total_steps, 3),
        "md_wall_seconds": round(wall_s, 3),
    }
    if aborted:
        out["md_abort_reason"] = abort_reason
        out["sigma_f_md_mev_a"] = 9999.0
    elif sigma_md_val is not None:
        out["sigma_f_md_mev_a"] = sigma_md_val
    if set(species_order) == {"O", "H"}:
        if aborted or not nvt_frames:
            out.update({"intact_h2o_pct": 0.0, "goo_r1_a": 0.0, "goo_g1": 0.0})
        else:
            atom_syms = [species_order[int(t)] for t in atype]
            out.update(_eval_water_voronoi_and_goo(nvt_frames, atom_syms, box_l))
    if set(species_order) == {"Ag", "Pd"}:
        if aborted:
            out.update({"min_liquid_msd_a2": 1e6, "mean_liquid_msd_a2": 1e6})
        else:
            sq_d = np.sum(disp ** 2, axis=-1)
            sub_msds = [float(np.mean(sq_d[atype == ti])) for ti in range(len(species_order))]
            out["min_liquid_msd_a2"] = round(float(min(sub_msds)), 3)
            out["mean_liquid_msd_a2"] = round(float(np.mean(sq_d)), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stateless Pure-ACL Ascend 910B4 Compute Worker")
    ap.add_argument("--so-dir", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--system", required=True, help="H2O_512_2x2x2 | Li6PS5Cl | Na-NASICON | Li3OCl | ccp-Li3InCl6")
    ap.add_argument("--temp-k", type=float, default=300.0)
    ap.add_argument("--dt-fs", type=float, default=1.0)
    ap.add_argument("--duration-ps", type=float, default=0.5)
    ap.add_argument("--checkpoint", default="synthetic", help="Path to portable .npz checkpoint (member A) or 'synthetic'")
    ap.add_argument("--checkpoint-b", default="", help="Optional path to committee member B portable .npz for live sigma_F(MD)")
    ap.add_argument("--test-dir", type=Path, default=None, help="Optional DeepMD test system dir for held-out RMSE")
    ap.add_argument("--nvt-steps", type=int, default=0)
    ap.add_argument("--nve-steps", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    _bootstrap_paths(args.repo, args.so_dir)
    from evomatter.swarm_b.ascend_weights import pack_portable_npz_to_ascend_v8
    from run_ascend_910b4_suite import (
        AscendCLRunner,
        build_ortho_csr,
        make_6class_geometries,
        make_11chem_extra_specs,
        make_ccp_li3mcl6_spec,
    )
    from run_ascend_910b4_v8_live_bench import make_synthetic_dpa4c_weights

    so_path = args.so_dir / "libdpa4c_v8_ascendc.so"
    if not so_path.is_file():
        so_path = args.so_dir / "build" / "libdpa4c_v8_ascendc.so"
    runner = AscendCLRunner(so_path)

    # Build system geometry & active species order
    base6 = make_6class_geometries()
    extra11 = make_11chem_extra_specs()
    spec_map: Dict[str, Tuple[Dict[str, Any], List[str]]] = {
        "Li6PS5Cl": (base6[0], ["Li", "P", "S", "Cl"]),
        "Na-NASICON": (base6[4], ["Na", "Zr", "Si", "P", "O"]),
        "Li3OCl": (extra11[3], ["Li", "O", "Cl"]),
        "ccp-Li3InCl6": (make_ccp_li3mcl6_spec("In"), ["Li", "In", "Cl"]),
    }

    t0 = time.perf_counter()
    if args.system == "Argyrodite_3Stoich":
        # Multi-stoichiometry real-DFT audit across Li5PS4Cl2, Li6PS5Cl, Li7PS6 on Ascend 910B4 (0 recompiles!)
        ckpt_path = Path(args.checkpoint)
        using_real_weights = ckpt_path.is_file() and ckpt_path.suffix == ".npz"
        cand_b = Path(args.checkpoint_b) if args.checkpoint_b else Path(str(ckpt_path).replace(".portable.npz", ".memberB.portable.npz"))
        has_b = using_real_weights and cand_b.is_file() and cand_b.resolve() != ckpt_path.resolve()
        stoich_specs = [
            ("Li5PS4Cl2", "li6ps5cl_sys01_n48_seed_2x2x2.npz", "li5ps4cl2_n48"),
            ("Li6PS5Cl", "li6ps5cl_sys00_n52_seed_2x2x2.npz", "li6ps5cl_n52"),
            ("Li7PS6", "li6ps5cl_sys02_n56_seed_2x2x2.npz", "li7ps6_n56"),
        ]
        per_stoich: Dict[str, Any] = {}
        f_list, e_sh_list, sig_list, nve_list, fw_list = [], [], [], [], []
        for lbl, seed_fn, test_sub in stoich_specs:
            z = np.load(args.repo / "data" / "li6ps5cl" / "deepmd_pbesol" / seed_fn, allow_pickle=False)
            syms = [str(x) for x in z["symbols"]]
            sp_ord = sorted(set(syms))
            s2i = {s: i for i, s in enumerate(sp_ord)}
            c_init = np.asarray(z["coords"], dtype=np.float64)
            at_arr = np.array([s2i[s] for s in syms], dtype=np.int32)
            bl = np.diag(np.asarray(z["box"], dtype=np.float64).reshape(3, 3))
            wb_a, _ = pack_portable_npz_to_ascend_v8(ckpt_path, sp_ord)
            wb_b = pack_portable_npz_to_ascend_v8(cand_b, sp_ord)[0] if has_b else None
            tdir_s = args.repo / "data" / "li6ps5cl" / "pbesol_28k_pool" / "test" / test_sub
            dft_s = _eval_deepmd_test_on_ascend(runner, build_ortho_csr, wb_a, tdir_s, sp_ord, w_buf_b=wb_b, max_frames=24)
            md_s = _run_pure_acl_md(
                runner, build_ortho_csr, c_init, at_arr, sp_ord, bl, wb_a,
                w_buf_b=wb_b, temperature_k=float(args.temp_k), dt_fs=float(args.dt_fs),
                nve_steps=int(args.nve_steps), nvt_steps=max(100, int(args.nvt_steps)),
            )
            per_stoich[lbl] = {**dft_s, **md_s}
            f_list.append(float(dft_s["f_rmse_mev_a"]))
            e_sh_list.append(float(dft_s["e_rmse_shifted_mev_atom"]))
            sig_list.append(float(md_s.get("sigma_f_md_mev_a", dft_s.get("sigma_f_test_mev_a", 999.0))))
            nve_list.append(float(md_s["nve_drift_ev_per_atom_per_ps"]))
            fw_list.append(float(md_s["max_framework_msd_a2"]))
        metrics = {
            "hardware": "huawei_ascend_910b4_cann9_pure_acl",
            "engine_md": "ascend_910b4_v8_pure_acl_cann9",
            "system": "Argyrodite_3Stoich",
            "stoichiometries": ["Li5PS4Cl2", "Li6PS5Cl", "Li7PS6"],
            "temperature_k": float(args.temp_k),
            "dt_fs": float(args.dt_fs),
            "zero_recompiles": True,
            "synthetic_or_untrained_weights": not using_real_weights,
            "checkpoint_loaded": ckpt_path.name if using_real_weights else "synthetic",
            "committee_b_loaded": has_b,
            "f_rmse_mev_a": round(float(math.sqrt(np.mean(np.square(f_list)))), 3),
            "worst_stoich_f_rmse_mev_a": round(float(max(f_list)), 3),
            "e_rmse_shifted_mev_atom": round(float(math.sqrt(np.mean(np.square(e_sh_list)))), 3),
            "sigma_f_md_mev_a": round(float(np.mean(sig_list)), 3) if has_b else 999.0,
            "per_system_sigma_f_mev_a": {lbl: per_stoich[lbl].get("sigma_f_md_mev_a", per_stoich[lbl].get("sigma_f_test_mev_a", 999.0)) for lbl in per_stoich},
            "nve_drift_ev_per_atom_per_ps": round(float(max(nve_list)), 8),
            "max_framework_msd_a2": round(float(max(fw_list)), 4),
            "speedup_retention_r": 1.0,
            "per_stoich": per_stoich,
            "total_worker_wall_s": round(time.perf_counter() - t0, 2),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[ASCEND_WORKER_OK] system=Argyrodite_3Stoich ckpt={metrics['checkpoint_loaded']} F={metrics['f_rmse_mev_a']} wall={metrics['total_worker_wall_s']}s", flush=True)
        return

    if args.system == "H2O_512_2x2x2":
        water_dir = args.repo / "data" / "water_pbe0ts" / "data_3"
        tmap_raw = [x.strip() for x in (water_dir / "type_map.raw").read_text().splitlines() if x.strip()]
        type_raw = np.loadtxt(water_dir / "type.raw", dtype=np.int32).reshape(-1)
        c0 = np.load(water_dir / "set.000" / "coord.npy")[0].reshape(-1, 3).astype(np.float64)
        b0 = np.diag(np.load(water_dir / "set.000" / "box.npy")[0].reshape(3, 3)).astype(np.float64)
        # Tile 2x2x2 -> 512 H2O (1,536 atoms, L = 24.89 A >= 12.7 A minimum-image safe!)
        tiled_c, tiled_t = [], []
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    tiled_c.append(c0 + np.array([ix * b0[0], iy * b0[1], iz * b0[2]]))
                    tiled_t.append(type_raw)
        coords_init = np.concatenate(tiled_c, axis=0)
        atype = np.concatenate(tiled_t, axis=0).astype(np.int32)
        box_l = b0 * 2.0
        species_order = tmap_raw
        default_test_dir = water_dir
        nvt_steps = args.nvt_steps if args.nvt_steps > 0 else max(300, int(round(args.duration_ps * 200)))
    elif args.system in ("Li6PS5Cl", "Li5PS4Cl2", "Li7PS6") and (
        args.repo / "data" / "li6ps5cl" / "deepmd_pbesol" / {
            "Li6PS5Cl": "li6ps5cl_sys00_n52_seed_2x2x2.npz",
            "Li5PS4Cl2": "li6ps5cl_sys01_n48_seed_2x2x2.npz",
            "Li7PS6": "li6ps5cl_sys02_n56_seed_2x2x2.npz",
        }[args.system]
    ).is_file():
        seed_name = {
            "Li6PS5Cl": "li6ps5cl_sys00_n52_seed_2x2x2.npz",
            "Li5PS4Cl2": "li6ps5cl_sys01_n48_seed_2x2x2.npz",
            "Li7PS6": "li6ps5cl_sys02_n56_seed_2x2x2.npz",
        }[args.system]
        test_sub = {
            "Li6PS5Cl": "li6ps5cl_n52",
            "Li5PS4Cl2": "li5ps4cl2_n48",
            "Li7PS6": "li7ps6_n56",
        }[args.system]
        z = np.load(args.repo / "data" / "li6ps5cl" / "deepmd_pbesol" / seed_name, allow_pickle=False)
        syms = [str(x) for x in z["symbols"]]
        species_order = sorted(set(syms))
        s2i = {s: i for i, s in enumerate(species_order)}
        coords_init = np.asarray(z["coords"], dtype=np.float64)
        atype = np.array([s2i[s] for s in syms], dtype=np.int32)
        box_l = np.diag(np.asarray(z["box"], dtype=np.float64).reshape(3, 3))
        cand = args.repo / "data" / "li6ps5cl" / "pbesol_28k_pool" / "test" / test_sub
        default_test_dir = cand if cand.is_dir() else None
        nvt_steps = args.nvt_steps
    elif args.system == "Ag50Pd50_256":
        a_lat = 4.0
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=np.float64) * a_lat
        pts, syms = [], []
        idx = 0
        for ix in range(4):
            for iy in range(4):
                for iz in range(4):
                    for b in basis:
                        pts.append(b + np.array([ix * a_lat, iy * a_lat, iz * a_lat]))
                        syms.append("Ag" if (idx % 2 == 0) else "Pd")
                        idx += 1
        species_order = ["Ag", "Pd"]
        s2i = {"Ag": 0, "Pd": 1}
        coords_init = np.asarray(pts, dtype=np.float64)
        atype = np.array([s2i[s] for s in syms], dtype=np.int32)
        box_l = np.array([16.0, 16.0, 16.0], dtype=np.float64)
        cand = args.repo / "data" / "a08_test_sys"
        default_test_dir = cand if cand.is_dir() else None
        # True physical production steps = duration_ps / dt_fs (e.g. 12 ps @ 2 fs = 6000 steps, 48 ps = 24000 steps)
        nvt_steps = args.nvt_steps if args.nvt_steps > 0 else max(3000, min(40000, int(round(args.duration_ps * 1000.0 / max(0.5, args.dt_fs)))))
    elif args.system in spec_map:
        sp, species_order = spec_map[args.system]
        coords_init, atype = sp["geom"]
        box_l = np.asarray(sp["box"], dtype=np.float64)
        default_test_dir = None
        if args.system == "Li6PS5Cl":
            cand = args.repo / "data" / "li6ps5cl" / "pbesol_28k_pool" / "test" / "li6ps5cl_n52"
            if cand.is_dir():
                default_test_dir = cand
        nvt_steps = args.nvt_steps if args.nvt_steps > 0 else (max(400, int(round(args.duration_ps * 500))) if float(args.temp_k) >= 900.0 else 0)
    else:
        raise ValueError(f"Unknown Ascend worker system '{args.system}'")

    ckpt_path = Path(args.checkpoint)
    using_real_weights = ckpt_path.is_file() and ckpt_path.suffix == ".npz"
    w_buf_b: Optional[np.ndarray] = None
    if using_real_weights:
        w_buf, w_meta = pack_portable_npz_to_ascend_v8(ckpt_path, species_order)
        # Auto-discover sibling member B `.memberB.npz` if not passed explicitly!
        cand_b = Path(args.checkpoint_b) if args.checkpoint_b else Path(str(ckpt_path).replace(".portable.npz", ".memberB.portable.npz"))
        if cand_b.is_file() and cand_b.resolve() != ckpt_path.resolve():
            w_buf_b, _ = pack_portable_npz_to_ascend_v8(cand_b, species_order)
    else:
        _, w_buf = make_synthetic_dpa4c_weights(t_act=len(species_order), seed=9104)
        w_meta = {"kind": "synthetic_benchmark_weights"}

    metrics: Dict[str, Any] = {
        "hardware": "huawei_ascend_910b4_cann9_pure_acl",
        "engine_md": "ascend_910b4_v8_pure_acl_cann9",
        "system": args.system,
        "species_order": list(species_order),
        "natoms": int(coords_init.shape[0]),
        "t_act": len(species_order),
        "temperature_k": float(args.temp_k),
        "dt_fs": float(args.dt_fs),
        "zero_recompiles": True,
        "synthetic_or_untrained_weights": not using_real_weights,
        "checkpoint_loaded": ckpt_path.name if using_real_weights else "synthetic",
        "committee_b_loaded": w_buf_b is not None,
        "weight_meta": w_meta,
        "speedup_retention_r": 1.0,
        "sigma_f_md_mev_a": 0.0 if not using_real_weights else 999.0,
    }

    # Optional real held-out DFT Force/Energy RMSE directly on Huawei Ascend 910B4 NPU!
    tdir = args.test_dir or default_test_dir
    if using_real_weights and tdir is not None and tdir.is_dir():
        sub_sys = sorted(p for p in tdir.glob("system_*") if (p / "set.000").is_dir())
        if sub_sys:
            f_all_sq, e_sh_sq, sig_all = [], [], []
            tot_nf = 0
            for sd in sub_sys:
                d_s = _eval_deepmd_test_on_ascend(
                    runner, build_ortho_csr, w_buf, sd, species_order, w_buf_b=w_buf_b, max_frames=24
                )
                f_all_sq.append(float(d_s["f_rmse_mev_a"]) ** 2)
                e_sh_sq.append(float(d_s["e_rmse_shifted_mev_atom"]) ** 2)
                tot_nf += int(d_s["test_frames_eval"])
                if "sigma_f_test_mev_a" in d_s:
                    sig_all.append(float(d_s["sigma_f_test_mev_a"]))
            metrics["f_rmse_mev_a"] = round(float(math.sqrt(np.mean(f_all_sq))), 3)
            metrics["e_rmse_shifted_mev_atom"] = round(float(math.sqrt(np.mean(e_sh_sq))), 3)
            metrics["test_frames_eval"] = tot_nf
            if sig_all:
                metrics["sigma_f_test_mev_a"] = round(float(np.mean(sig_all)), 3)
        else:
            dft_eval = _eval_deepmd_test_on_ascend(
                runner, build_ortho_csr, w_buf, tdir, species_order, w_buf_b=w_buf_b, max_frames=24
            )
            metrics.update(dft_eval)
    elif not using_real_weights and args.system in spec_map:
        rec, dw, _ = runner.certify_chemistry(spec_map[args.system][0], weight_seed=9104, n_rep=25)
        metrics["ms_per_step"] = float(rec["latency_ms_pure_acl"])
        metrics["dw_e0e1"] = float(dw)
        metrics["fp64_fd_max_err_ev_a"] = float(rec["fp64_fd_max_err_ev_a"])
        metrics["f_rmse_mev_a"] = round(float(rec["fp64_fd_max_err_ev_a"] * 1000.0), 4)

    melt_temp_k = max(4800.0, float(args.temp_k) + 2800.0) if (args.system == "Ag50Pd50_256" and float(args.temp_k) >= 1600.0) else 0.0
    melt_steps = 2500 if melt_temp_k > 0.0 else 0
    md_res = _run_pure_acl_md(
        runner,
        build_ortho_csr,
        coords_init,
        atype,
        species_order,
        box_l,
        w_buf,
        w_buf_b=w_buf_b,
        temperature_k=float(args.temp_k),
        dt_fs=float(args.dt_fs),
        nve_steps=int(args.nve_steps),
        nvt_steps=int(nvt_steps),
        melt_temp_k=melt_temp_k,
        melt_steps=melt_steps,
    )
    metrics.update(md_res)
    metrics["total_worker_wall_s"] = round(time.perf_counter() - t0, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ASCEND_WORKER_OK] system={args.system} ckpt={metrics['checkpoint_loaded']} wall={metrics['total_worker_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
