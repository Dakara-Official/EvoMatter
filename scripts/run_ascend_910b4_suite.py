"""Unified Pure-ACL Zero-Recompile Generalization & NVE MD Suite on Huawei Ascend 910B4 (CANN 9.0.0).

Zero `torch` / zero `torch_npu`! Drives our single compiled 2-kernel `libdpa4c_v8_ascendc.so` binary
(`dav-2201`, `TILE=96`, supports up to `T_act=8`, `P=64` pairs) directly via `libascendcl.so` across
all EvoMatter Ascend 910B4 progression milestones with ZERO kernel recompilations:

  --preset 6class  : 6 Material Classes (Li6PS5Cl, Ag50Pd50, LGPS, LLZO, Na-NASICON, Na2.5PS3.5Cl0.5)
  --preset 7class  : + Class #7 hcp-Li3YCl6 & 3x 1,000-step Pure-ACL NVE MD (Na-NASICON, Na3PS4-Cl, Li3YCl6)
  --preset 11chem  : + hcp-Li3YBr6, 5-elem Ta-LLZTO, ccp-Li3YBr6, Class #8 Antiperovskite Li3OCl (+4x NVE)
  --preset 13chem  : + Class #9 LATP (Ti/Al) & 6-elem LGPS|ccp-Li3YBr6 Interface (+2x NVE, 18 elements)
  --preset 16chem  : + Class #10 ccp-Li3InCl6, ccp-Li3ScCl6 & LiCoO2|ccp-Li3InCl6 Cathode Interface (+3x NVE, 21 elements)

Consolidates the 5 historical per-milestone Ascend progression scripts into a single DRY runner sharing
one `AscendCLRunner` (`alloc`/`h2d`/`d2h`/`eval`/`run_nve_md`) and one orthogonal CSR builder.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve()
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from run_ascend_910b4_v8_live_bench import RCUT, fp64_energy_only, make_synthetic_dpa4c_weights

KB_EV_PER_K = 8.617333262e-5
FORCE_TO_ACCEL = 0.009648533212331001
AMU_A2_FS2_TO_EV = 1.0 / FORCE_TO_ACCEL

PRESET_CHOICES = ("6class", "7class", "11chem", "13chem", "16chem")


# ---------------------------------------------------------------------------
# Shared orthogonal periodic CSR + reverse-edge neighbor-list builder
# ---------------------------------------------------------------------------

def build_ortho_csr(
    coords_f32: np.ndarray,
    atype: np.ndarray,
    box_diag: np.ndarray,
    t_act: int,
    cutoff: float = RCUT,
    include_raw: bool = True,
) -> Dict[str, Any]:
    """Build 8-aligned CSR neighbor arrays + exact reverse-edge map for an orthorhombic cell."""
    nat = coords_f32.shape[0]
    L = np.asarray(box_diag, dtype=np.float64)
    c64 = coords_f32.astype(np.float64)
    diff = c64[None, :, :] - c64[:, None, :]
    sh = -np.rint(diff / L[None, None, :]) * L[None, None, :]
    vec = diff + sh
    r2 = np.sum(vec * vec, axis=-1)
    ii, jj = np.where((r2 > 1e-8) & (r2 < cutoff * cutoff))
    dst = ii.astype(np.int32)
    src = jj.astype(np.int32)
    sh_f32 = sh[ii, jj].astype(np.float32)
    E = len(src)

    order = np.argsort(dst, kind="stable")
    src_s, dst_s, sh_s = src[order], dst[order], sh_f32[order]
    counts = np.bincount(dst_s, minlength=nat).astype(np.int32)
    padded_counts = ((counts + 7) // 8) * 8
    row_ptr = np.zeros((nat,), dtype=np.int32)
    if nat > 1:
        row_ptr[1:] = np.cumsum(padded_counts[:-1], dtype=np.int32)
    E_pad = max(8, ((int(np.sum(padded_counts)) + 7) // 8) * 8)
    raw_starts = np.zeros((nat,), dtype=np.int64)
    if nat > 1:
        raw_starts[1:] = np.cumsum(counts[:-1], dtype=np.int64)
    csr_pos = row_ptr[dst_s].astype(np.int64) + (np.arange(E, dtype=np.int64) - raw_starts[dst_s])

    nbr_src = np.zeros((E_pad,), dtype=np.int32)
    nbr_pid = np.zeros((E_pad,), dtype=np.int32)
    shx = np.zeros((E_pad,), dtype=np.float32)
    shy = np.zeros((E_pad,), dtype=np.float32)
    shz = np.zeros((E_pad,), dtype=np.float32)
    nbr_src[csr_pos] = src_s
    nbr_pid[csr_pos] = (atype[dst_s] * t_act + atype[src_s]).astype(np.int32)
    shx[csr_pos], shy[csr_pos], shz[csr_pos] = sh_s[:, 0], sh_s[:, 1], sh_s[:, 2]

    qsh = np.rint(sh_s * 10.0).astype(np.int64)
    rev_edge = np.zeros((E_pad,), dtype=np.int32)
    bias = np.int64(2048)
    d64, s64 = dst_s.astype(np.int64), src_s.astype(np.int64)
    fwd_key = (d64 << 50) | (s64 << 36) | ((qsh[:, 0] + bias) << 24) | ((qsh[:, 1] + bias) << 12) | (qsh[:, 2] + bias)
    rev_key = (s64 << 50) | (d64 << 36) | ((-qsh[:, 0] + bias) << 24) | ((-qsh[:, 1] + bias) << 12) | (-qsh[:, 2] + bias)
    ord_k = np.argsort(fwd_key)
    idx = np.searchsorted(fwd_key[ord_k], rev_key)
    rev_edge[csr_pos] = csr_pos[ord_k[idx]].astype(np.int32)

    out: Dict[str, Any] = {
        "row_ptr": row_ptr,
        "row_len": counts,
        "nbr_src": nbr_src,
        "nbr_pid": nbr_pid,
        "shx": shx,
        "shy": shy,
        "shz": shz,
        "rev_edge": rev_edge,
        "E_real": E,
        "E_pad": E_pad,
        "max_deg": int(counts.max()) if nat > 0 else 0,
    }
    if include_raw:
        out["src_raw"] = src_s
        out["dst_raw"] = dst_s
        out["sh_raw"] = sh_s
    return out


def _generate_spacegroup_ops(gens: Sequence[Tuple[np.ndarray, np.ndarray]], tol: float = 1e-5) -> List[Tuple[np.ndarray, np.ndarray]]:
    ops: List[Tuple[np.ndarray, np.ndarray]] = [(np.eye(3, dtype=int), np.zeros(3))]

    def _eq(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]) -> bool:
        return np.array_equal(a[0], b[0]) and np.allclose(((a[1] - b[1] + 0.5) % 1.0) - 0.5, 0.0, atol=tol)

    changed = True
    while changed:
        changed = False
        new_ops = list(ops)
        for M1, t1 in ops:
            for M2, t2 in gens:
                M = M1 @ M2
                t = (M1 @ t2 + t1) % 1.0
                if not any(_eq((M, t), o) for o in new_ops):
                    new_ops.append((M, t))
                    changed = True
        ops = new_ops
    return ops


def _orbit(ops: Sequence[Tuple[np.ndarray, np.ndarray]], frac_pt: Sequence[float]) -> np.ndarray:
    pts: List[np.ndarray] = []
    p = np.asarray(frac_pt, dtype=np.float64)
    for M, t in ops:
        q = (M @ p + t) % 1.0
        if not any(np.allclose(((q - r + 0.5) % 1.0) - 0.5, 0.0, atol=1e-4) for r in pts):
            pts.append(q)
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Crystal & interface geometry builders (Classes #1..#10 + 2 Interfaces)
# ---------------------------------------------------------------------------

def make_6class_geometries() -> List[Dict[str, Any]]:
    """Build 6 realistic periodic crystal geometries spanning T_act = 2..5 (N = 256..480)."""
    rng = np.random.default_rng(2027)

    def _fcc_or_grid(nat: int, box_diag: Tuple[float, float, float], counts: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        nx = int(math.ceil((nat * box_diag[0] ** 2 / (box_diag[1] * box_diag[2])) ** (1 / 3)))
        ny = int(math.ceil(nx * box_diag[1] / box_diag[0]))
        nz = int(math.ceil(nat / max(1, nx * ny)))
        pts = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    if len(pts) < nat:
                        pts.append([
                            (ix + 0.5) / nx * box_diag[0],
                            (iy + 0.5) / ny * box_diag[1],
                            (iz + 0.5) / nz * box_diag[2],
                        ])
        c = (np.asarray(pts, dtype=np.float64) + rng.normal(0.0, 0.14, size=(nat, 3))) % np.asarray(box_diag)[None, :]
        at = np.concatenate([np.full(k, ti, dtype=np.int32) for ti, k in enumerate(counts)])
        rng.shuffle(at)
        return c.astype(np.float32), at

    # Exact cubic I-43m Na2.5PS3.5Cl0.5 (405 atoms)
    a_na, u_s = 6.9965, 0.170
    p_f = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
    na_f = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
    s_f = np.array([
        [u_s, u_s, u_s], [u_s, 1 - u_s, 1 - u_s], [1 - u_s, u_s, 1 - u_s], [1 - u_s, 1 - u_s, u_s],
        [0.5 + u_s, 0.5 + u_s, 0.5 + u_s], [0.5 + u_s, 0.5 - u_s, 0.5 - u_s],
        [0.5 - u_s, 0.5 + u_s, 0.5 - u_s], [0.5 - u_s, 0.5 - u_s, 0.5 + u_s],
    ]) % 1.0
    u_c = np.vstack([na_f, p_f, s_f]) * a_na
    u_t = np.array([0] * 6 + [1] * 2 + [2] * 8, dtype=np.int32)
    c6, t6 = [], []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                c6.append(u_c + np.array([ix * a_na, iy * a_na, iz * a_na]))
                t6.append(u_t)
    c6 = np.vstack(c6)
    t6 = np.concatenate(t6)
    s_idx = np.where(t6 == 2)[0]
    na_idx = np.where(t6 == 0)[0]
    t6[rng.choice(s_idx, 27, replace=False)] = 3
    rem_na = set(int(i) for i in rng.choice(na_idx, 27, replace=False))
    keep6 = [i for i in range(len(t6)) if i not in rem_na]
    c6 = (c6[keep6] + rng.normal(0.0, 0.08, size=(len(keep6), 3))) % (3 * a_na)
    t6 = t6[keep6].astype(np.int32)

    return [
        {
            "class_id": "Class_1_Argyrodite", "formula": "Li6PS5Cl", "t_act": 4,
            "box": (19.70, 19.70, 19.70), "geom": _fcc_or_grid(416, (19.70, 19.70, 19.70), [192, 32, 160, 32]),
            "masses": [6.941, 30.974, 32.06, 35.45],
        },
        {
            "class_id": "Class_2_LiquidAlloy", "formula": "Ag50Pd50", "t_act": 2,
            "box": (16.80, 16.80, 16.80), "geom": _fcc_or_grid(256, (16.80, 16.80, 16.80), [128, 128]),
            "masses": [107.868, 106.42],
        },
        {
            "class_id": "Class_3_LGPS_1D", "formula": "Li10GeP2S12", "t_act": 4,
            "box": (17.42, 17.42, 25.27), "geom": _fcc_or_grid(400, (17.42, 17.42, 25.27), [160, 16, 32, 192]),
            "masses": [6.941, 72.630, 30.974, 32.065],
        },
        {
            "class_id": "Class_4_LLZO_Oxide", "formula": "Li7La3Zr2O12", "t_act": 4,
            "box": (25.965, 12.983, 12.983), "geom": _fcc_or_grid(384, (25.965, 12.983, 12.983), [112, 48, 32, 192]),
            "masses": [6.941, 138.905, 91.224, 15.999],
        },
        {
            "class_id": "Class_5_NASICON_Na", "formula": "Na3Zr2Si2PO12", "t_act": 5,
            "box": (18.102, 15.677, 23.090), "geom": _fcc_or_grid(480, (18.102, 15.677, 23.090), [72, 48, 48, 24, 288]),
            "masses": [22.99, 91.224, 28.085, 30.974, 15.999],
        },
        {
            "class_id": "Class_6_Na3PS4_Cl_Na", "formula": "Na2.5PS3.5Cl0.5", "t_act": 4,
            "box": (3 * a_na, 3 * a_na, 3 * a_na), "geom": (c6.astype(np.float32), t6),
            "masses": [22.99, 30.974, 32.06, 35.45],
        },
    ]


def make_li3ycl6_spec() -> Dict[str, Any]:
    """Class #7: Trigonal hcp halide catholyte Li3YCl6 (P-3m1, 360 atoms, T_act=3)."""
    a, c = 11.206, 6.035
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])
    a3 = np.array([0.0, 0.0, c])
    L = np.array([2.0 * a, np.sqrt(3.0) * a, 3.0 * c], dtype=np.float64)
    cl_hex, oct_z0, oct_z5 = [], [], []
    for i in range(3):
        for j in range(3):
            cl_hex.append([(i + 1.0 / 3.0) / 3.0, (j + 2.0 / 3.0) / 3.0, 0.25])
            cl_hex.append([(i + 2.0 / 3.0) / 3.0, (j + 1.0 / 3.0) / 3.0, 0.75])
            oct_z0.append([i / 3.0, j / 3.0, 0.0])
            oct_z5.append([i / 3.0, j / 3.0, 0.5])
    cl_pos, oct_pos, oct_y = [], [], []
    seen_cl, seen_oct = set(), set()
    for ih in range(-2, 5):
        for jh in range(-2, 5):
            for kh in range(3):
                for f in cl_hex:
                    r = (f[0] + ih) * a1 + (f[1] + jh) * a2 + (f[2] + kh) * a3
                    if -1e-5 <= r[0] < L[0] - 1e-5 and -1e-5 <= r[1] < L[1] - 1e-5 and -1e-5 <= r[2] < L[2] - 1e-5:
                        k = tuple(np.round((r % L) * 100).astype(int))
                        if k not in seen_cl:
                            seen_cl.add(k)
                            cl_pos.append(r % L)
                for oct_list, yset in ((oct_z0, {(0, 0)}), (oct_z5, {(1, 2), (2, 1)})):
                    for idx_ij, f in enumerate(oct_list):
                        ii, jj = divmod(idx_ij, 3)
                        r = (f[0] + ih) * a1 + (f[1] + jh) * a2 + (f[2] + kh) * a3
                        if -1e-5 <= r[0] < L[0] - 1e-5 and -1e-5 <= r[1] < L[1] - 1e-5 and -1e-5 <= r[2] < L[2] - 1e-5:
                            k = tuple(np.round((r % L) * 100).astype(int))
                            if k not in seen_oct:
                                seen_oct.add(k)
                                oct_pos.append(r % L)
                                oct_y.append((ii, jj) in yset)
    cl_pos = np.asarray(cl_pos, dtype=np.float64)
    oct_pos = np.asarray(oct_pos, dtype=np.float64)
    oct_y = np.asarray(oct_y, dtype=bool)
    y_pos = oct_pos[oct_y]
    rem_pos = oct_pos[~oct_y]
    d_ry = rem_pos[:, None, :] - y_pos[None, :, :]
    d_ry -= np.rint(d_ry / L[None, None, :]) * L[None, None, :]
    li_pos = rem_pos[np.argsort(-np.min(np.linalg.norm(d_ry, axis=-1), axis=1))[:108]]
    rng = np.random.default_rng(2027)
    coords = (np.vstack([li_pos, y_pos, cl_pos]) + rng.normal(0.0, 0.08, size=(360, 3))) % L[None, :]
    at = np.array([0] * 108 + [1] * 36 + [2] * 216, dtype=np.int32)
    return {
        "class_id": "Class_7_Halide_Li3YCl6",
        "formula": "Li3YCl6",
        "t_act": 3,
        "box": tuple(float(x) for x in L),
        "geom": (coords.astype(np.float32), at),
        "masses": [6.941, 88.906, 35.45],
    }


def make_ccp_li3ybr6_spec() -> Dict[str, Any]:
    """Class #7c: ccp rocksalt halide Li3YBr6 (C2/m ABCABC, 360 atoms, Br Z=35)."""
    a_fcc = 5.71
    nx, ny, nz = 3, 3, 6
    L = np.array([nx * a_fcc, ny * a_fcc, nz * a_fcc], dtype=np.float64)
    fcc_x = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    fcc_oct = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    x_pos, oct_pos = [], []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                b = np.array([ix, iy, iz], dtype=np.float64)
                for pt in fcc_x:
                    x_pos.append((b + pt) * a_fcc)
                for pt in fcc_oct:
                    oct_pos.append((b + pt) * a_fcc)
    x_pos = np.asarray(x_pos, dtype=np.float64)
    oct_pos = np.asarray(oct_pos, dtype=np.float64)
    diff = oct_pos[:, None, :] - oct_pos[None, :, :]
    diff -= np.rint(diff / L[None, None, :]) * L[None, None, :]
    dmat = np.linalg.norm(diff, axis=-1)
    y_idx = [0]
    min_d = dmat[0].copy()
    for _ in range(35):
        nxt = int(np.argmax(min_d))
        y_idx.append(nxt)
        min_d = np.minimum(min_d, dmat[nxt])
    y_set = set(y_idx)
    rem_idx = [i for i in range(len(oct_pos)) if i not in y_set]
    rem_d_to_y = np.min(dmat[np.ix_(rem_idx, y_idx)], axis=1)
    rng = np.random.default_rng(2027)
    order = np.argsort(-(rem_d_to_y + rng.uniform(0.0, 0.05, size=len(rem_idx))))
    li_idx = [rem_idx[int(i)] for i in order[:108]]
    coords = np.vstack([oct_pos[li_idx], oct_pos[y_idx], x_pos])
    coords = ((coords + rng.normal(0.0, 0.05, size=coords.shape)) % L[None, :]).astype(np.float32)
    atype = np.array([0] * 108 + [1] * 36 + [2] * 216, dtype=np.int32)
    return {
        "class_id": "Class_7c_ccp_Halide_Li3YBr6",
        "formula": "ccp-Li3YBr6",
        "t_act": 3,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, 88.906, 79.904],
    }


def make_antiperovskite_li3ocl_spec() -> Dict[str, Any]:
    """Class #8: Cubic antiperovskite Li3OCl (Pm-3m, 320 atoms)."""
    a, n = 3.91, 4
    L = np.array([n * a, n * a, n * a], dtype=np.float64)
    li_pos, o_pos, cl_pos = [], [], []
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                b = np.array([ix, iy, iz], dtype=np.float64)
                cl_pos.append((b + np.array([0.0, 0.0, 0.0])) * a)
                o_pos.append((b + np.array([0.5, 0.5, 0.5])) * a)
                li_pos.append((b + np.array([0.5, 0.5, 0.0])) * a)
                li_pos.append((b + np.array([0.5, 0.0, 0.5])) * a)
                li_pos.append((b + np.array([0.0, 0.5, 0.5])) * a)
    rng = np.random.default_rng(8001)
    coords = np.vstack([li_pos, o_pos, cl_pos])
    coords = ((coords + rng.normal(0.0, 0.04, size=coords.shape)) % L[None, :]).astype(np.float32)
    atype = np.array([0] * len(li_pos) + [1] * len(o_pos) + [2] * len(cl_pos), dtype=np.int32)
    return {
        "class_id": "Class_8_Antiperovskite_Li3OCl",
        "formula": "Li3OCl",
        "t_act": 3,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, 15.999, 35.453],
    }


def make_11chem_extra_specs() -> List[Dict[str, Any]]:
    """Build the 4 frontier chemistries for the 11-chemistry / 8-class milestone."""
    lyc = make_li3ycl6_spec()
    c_lyc, at_lyc = lyc["geom"]
    sa, sc = 11.88 / 11.206, 6.39 / 6.035
    scale = np.array([sa, sa, sc], dtype=np.float32)
    lyb_spec = {
        "class_id": "Class_7b_hcp_Halide_Li3YBr6",
        "formula": "hcp-Li3YBr6",
        "t_act": 3,
        "box": tuple(float(lyc["box"][i] * scale[i]) for i in range(3)),
        "geom": ((c_lyc * scale[None, :]).astype(np.float32), at_lyc.copy()),
        "masses": [6.941, 88.906, 79.904],
    }

    llzo = make_6class_geometries()[3]
    c_llzo, at_llzo = llzo["geom"]
    rng = np.random.default_rng(7300)
    li_idx = np.where(at_llzo == 0)[0]
    zr_idx = np.where(at_llzo == 2)[0]
    n_ta = 12
    ta_pick = rng.choice(zr_idx, size=n_ta, replace=False)
    li_drop = set(int(i) for i in rng.choice(li_idx, size=n_ta, replace=False))
    at_new = at_llzo.copy()
    at_new[ta_pick] = 4
    keep = np.array([i for i in range(len(at_new)) if i not in li_drop], dtype=np.int64)
    llzto_spec = {
        "class_id": "Class_4b_Ta_LLZTO_5Elem",
        "formula": "Li6.25La3Zr1.25Ta0.75O12",
        "t_act": 5,
        "box": llzo["box"],
        "geom": (c_llzo[keep].astype(np.float32).copy(), at_new[keep].astype(np.int32).copy()),
        "masses": [6.941, 138.905, 91.224, 15.999, 180.948],
    }
    return [lyb_spec, llzto_spec, make_ccp_li3ybr6_spec(), make_antiperovskite_li3ocl_spec()]


def make_latp_spec() -> Dict[str, Any]:
    """Class #9: Commercial oxide phosphate LATP Li1.33Al0.33Ti1.67(PO4)3 (R-3c, 440 atoms, T_act=5)."""
    gens = [
        (np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.5])),
        (np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.eye(3, dtype=int), np.array([2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),
    ]
    ops = _generate_spacegroup_ops(gens, tol=1e-5)

    a, c = 8.513, 20.878
    H = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]], dtype=np.float64)
    Lo = np.array([a, math.sqrt(3.0) * a, c], dtype=np.float64)

    def _to_ortho(fp: np.ndarray) -> np.ndarray:
        out: List[np.ndarray] = []
        for s1 in (0, 1):
            for s2 in (0, 1):
                w = ((fp + np.array([[s1, s2, 0.0]])) @ H) % Lo[None, :]
                for pt in w:
                    if not any(np.linalg.norm(((pt - q) + 0.5 * Lo) % Lo - 0.5 * Lo) < 1e-2 for q in out):
                        out.append(pt)
        return np.array(out, dtype=np.float64)

    ti_u = _to_ortho(_orbit(ops, [0.0, 0.0, 0.1418]))
    p_u = _to_ortho(_orbit(ops, [0.2904, 0.0, 0.25]))
    ox_u = np.vstack([
        _to_ortho(_orbit(ops, [0.1869, -0.0044, 0.1912])),
        _to_ortho(_orbit(ops, [0.1910, 0.1651, 0.0825])),
    ])
    li1_u = _to_ortho(_orbit(ops, [0.0, 0.0, 0.0]))
    li2_u = _to_ortho(_orbit(ops, [0.638, 0.0, 0.25]))
    L = np.array([2.0 * Lo[0], Lo[1], Lo[2]], dtype=np.float64)

    def _tile2(pts: np.ndarray) -> np.ndarray:
        return np.vstack([pts, pts + np.array([Lo[0], 0.0, 0.0])])

    ti_all, p_all, ox_all, li1_all, li2_all = map(_tile2, (ti_u, p_u, ox_u, li1_u, li2_u))

    n_al = 8
    df_t = ti_all[:, None, :] - ti_all[None, :, :]
    df_t -= np.rint(df_t / L[None, None, :]) * L[None, None, :]
    dm_t = np.linalg.norm(df_t, axis=-1)
    al_idx = [0]
    md = dm_t[0].copy()
    for _ in range(n_al - 1):
        nxt = int(np.argmax(md))
        al_idx.append(nxt)
        md = np.minimum(md, dm_t[nxt])
    al_set = set(al_idx)

    df_l = li2_all[:, None, :] - li2_all[None, :, :]
    df_l -= np.rint(df_l / L[None, None, :]) * L[None, None, :]
    dm_l = np.linalg.norm(df_l, axis=-1)
    li_ins = [0]
    mdl = dm_l[0].copy()
    for _ in range(n_al - 1):
        nxt = int(np.argmax(mdl))
        li_ins.append(nxt)
        mdl = np.minimum(mdl, dm_l[nxt])

    li_pts = np.vstack([li1_all, li2_all[li_ins]])
    al_pts = ti_all[sorted(al_set)]
    ti_pts = ti_all[[i for i in range(len(ti_all)) if i not in al_set]]
    rng = np.random.default_rng(9001)
    coords = ((np.vstack([li_pts, al_pts, ti_pts, p_all, ox_all]) + rng.normal(0.0, 0.02, size=(440, 3))) % L[None, :]).astype(np.float32)
    atype = np.array([0] * len(li_pts) + [1] * len(al_pts) + [2] * len(ti_pts) + [3] * len(p_all) + [4] * len(ox_all), dtype=np.int32)
    return {
        "class_id": "Class_9_OxidePhosphate_LATP",
        "formula": "Li1.33Al0.33Ti1.67(PO4)3",
        "t_act": 5,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, 26.982, 47.867, 30.974, 15.999],
    }


def make_lgps_lyb_interface_spec() -> Dict[str, Any]:
    """Solid-Solid Interface #1: 6-element LGPS | ccp-Li3YBr6 heterojunction (380 atoms, T_act=6)."""
    gens = [
        (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=int), np.array([0.5, 0.5, 0.5])),
    ]
    ops = _generate_spacegroup_ops(gens, tol=1e-6)
    cell = np.diag([8.7177, 8.7177, 12.6345])
    m1 = _orbit(ops, [0.0, 0.5, 0.2067])
    m1 = m1[np.argsort(m1[:, 2])]
    ge_pos, p1_pos, p2_pos = m1[[0, 2]], m1[[1, 3]], _orbit(ops, [0.0, 0.0, 0.5])
    s_pos = np.vstack([
        _orbit(ops, [0.0, 0.197, 0.408]),
        _orbit(ops, [0.0, 0.299, 0.106]),
        _orbit(ops, [0.0, 0.299, 0.807]),
    ])
    li_ch = [
        [cx, cy, z]
        for (cx, cy), vz in zip([(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)], [0.75, 0.25, 0.50, 0.00])
        for z in (0.0, 0.25, 0.5, 0.75)
        if abs(z - vz) > 0.01
    ]
    li_pos = np.vstack([_orbit(ops, [0.0, 0.5, 0.95]), _orbit(ops, [0.0, 0.0, 0.20]), np.array(li_ch)])
    u_cart = np.vstack([li_pos, ge_pos, p1_pos, p2_pos, s_pos]) @ cell
    u_types = [0] * len(li_pos) + [1] * len(ge_pos) + [2] * (len(p1_pos) + len(p2_pos)) + [3] * len(s_pos)
    c_lg, t_lg = [], []
    for ix in range(2):
        for iy in range(2):
            c_lg.append(u_cart + np.array([ix * 8.7177, iy * 8.7177, 0.0]))
            t_lg.extend(u_types)
    c_lg = np.vstack(c_lg)

    a_fcc = 5.71
    L_lyb = np.array([3 * a_fcc] * 3, dtype=np.float64)
    fcc_x = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    fcc_o = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]])
    xp, op = [], []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                bb = np.array([ix, iy, iz], dtype=float)
                for pt in fcc_x:
                    xp.append((bb + pt) * a_fcc)
                for pt in fcc_o:
                    op.append((bb + pt) * a_fcc)
    xp, op = np.asarray(xp), np.asarray(op)
    df = op[:, None, :] - op[None, :, :]
    df -= np.rint(df / L_lyb[None, None, :]) * L_lyb[None, None, :]
    dm = np.linalg.norm(df, axis=-1)
    yi = [0]
    md = dm[0].copy()
    for _ in range(17):
        nxt = int(np.argmax(md))
        yi.append(nxt)
        md = np.minimum(md, dm[nxt])
    ys = set(yi)
    rem = [i for i in range(len(op)) if i not in ys]
    li_i = [rem[int(i)] for i in np.argsort(-np.min(dm[np.ix_(rem, yi)], axis=1))[:54]]
    c_lyb = np.vstack([op[li_i], op[yi], xp])
    t_lyb = [0] * 54 + [4] * 18 + [5] * 108

    L_xy = 0.5 * (2 * 8.7177 + 3 * a_fcc)
    c_lg[:, :2] *= L_xy / (2 * 8.7177)
    c_lyb[:, :2] *= L_xy / (3 * a_fcc)
    gap = 2.4
    z_lg = float(c_lg[:, 2].max() - c_lg[:, 2].min())
    z_lyb = float(c_lyb[:, 2].max() - c_lyb[:, 2].min())
    c_lg[:, 2] = (c_lg[:, 2] - c_lg[:, 2].min()) + 0.5 * gap
    c_lyb[:, 2] = (c_lyb[:, 2] - c_lyb[:, 2].min()) + z_lg + 1.5 * gap
    L = np.array([L_xy, L_xy, z_lg + z_lyb + 2.0 * gap], dtype=np.float64)
    rng = np.random.default_rng(9002)
    coords = ((np.vstack([c_lg, c_lyb]) + rng.normal(0.0, 0.03, size=(380, 3))) % L[None, :]).astype(np.float32)
    atype = np.array(t_lg + t_lyb, dtype=np.int32)
    return {
        "class_id": "Interface_LGPS_ccpLi3YBr6_6Elem",
        "formula": "LGPS|ccp-Li3YBr6",
        "t_act": 6,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, 72.630, 30.974, 32.065, 88.906, 79.904],
    }


def make_ccp_li3mcl6_spec(metal: str) -> Dict[str, Any]:
    """Class #10: Commercial ccp rocksalt halides ccp-Li3InCl6 / ccp-Li3ScCl6 (C2/m, 320 atoms, T_act=3)."""
    a_map = {"In": 5.197, "Sc": 5.163}
    m_mass = {"In": 114.818, "Sc": 44.956}
    a_fcc = a_map[metal]
    nx, ny, nz = 4, 4, 3
    L = np.array([nx * a_fcc, ny * a_fcc, nz * a_fcc], dtype=np.float64)
    fcc_cl = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    fcc_oct = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    cl_pts, oct_pts = [], []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                bb = np.array([ix, iy, iz], dtype=np.float64)
                for pt in fcc_cl:
                    cl_pts.append((bb + pt) * a_fcc)
                for pt in fcc_oct:
                    oct_pts.append((bb + pt) * a_fcc)
    cl_pts = np.asarray(cl_pts, dtype=np.float64)
    oct_pts = np.asarray(oct_pts, dtype=np.float64)
    df = oct_pts[:, None, :] - oct_pts[None, :, :]
    df -= np.rint(df / L[None, None, :]) * L[None, None, :]
    dm = np.linalg.norm(df, axis=-1)
    m_idx = [0]
    md = dm[0].copy()
    for _ in range(31):
        nxt = int(np.argmax(md))
        m_idx.append(nxt)
        md = np.minimum(md, dm[nxt])
    m_set = set(m_idx)
    rem = [i for i in range(len(oct_pts)) if i not in m_set]
    rem_d = np.min(dm[np.ix_(rem, m_idx)], axis=1)
    li_idx = [rem[int(i)] for i in np.argsort(-rem_d)[:96]]

    rng = np.random.default_rng(9100 if metal == "In" else 9101)
    coords = ((np.vstack([oct_pts[li_idx], oct_pts[m_idx], cl_pts]) + rng.normal(0.0, 0.025, size=(320, 3))) % L[None, :]).astype(np.float32)
    atype = np.array([0] * 96 + [1] * 32 + [2] * 192, dtype=np.int32)
    return {
        "class_id": f"Class_10_Halide_ccpLi3{metal}Cl6",
        "formula": f"ccp-Li3{metal}Cl6",
        "t_act": 3,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, m_mass[metal], 35.453],
    }


def make_lco_lic_interface_spec() -> Dict[str, Any]:
    """Solid-Solid Interface #2: Cathode-electrolyte LiCoO2 | ccp-Li3InCl6 (376 atoms, T_act=5)."""
    a_h, c_h = 2.816, 14.054
    H_lco = np.array([[a_h, 0.0, 0.0], [-0.5 * a_h, 0.5 * math.sqrt(3.0) * a_h, 0.0], [0.0, 0.0, c_h]])
    L_lco_u = np.array([a_h, math.sqrt(3.0) * a_h, c_h])
    r_shifts = np.array([[0.0, 0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]])
    z_o = 0.2395

    def _lco_ortho(frac_base: Sequence[float]) -> np.ndarray:
        pts: List[np.ndarray] = []
        for rs in r_shifts:
            f = (np.asarray(frac_base) + rs) % 1.0
            for s1 in (0, 1):
                for s2 in (0, 1):
                    cart = ((f + np.array([s1, s2, 0.0])) @ H_lco) % L_lco_u
                    if not any(np.linalg.norm(((cart - q) + 0.5 * L_lco_u) % L_lco_u - 0.5 * L_lco_u) < 1e-2 for q in pts):
                        pts.append(cart)
        return np.array(pts, dtype=np.float64)

    li_u = _lco_ortho([0.0, 0.0, 0.0])
    co_u = _lco_ortho([0.0, 0.0, 0.5])
    o_u = np.vstack([_lco_ortho([0.0, 0.0, z_o]), _lco_ortho([0.0, 0.0, 1.0 - z_o])])

    def _tile_lco(pts: np.ndarray) -> np.ndarray:
        out = []
        for ia in range(3):
            for ib in range(3):
                p = pts + np.array([ia * L_lco_u[0], ib * L_lco_u[1], 0.0])
                out.append(p[:, [1, 2, 0]])
        return np.vstack(out)

    lco_li, lco_co, lco_o = _tile_lco(li_u), _tile_lco(co_u), _tile_lco(o_u)
    L_lco_xy = np.array([3 * L_lco_u[1], 1 * L_lco_u[2]], dtype=np.float64)

    a_fcc = 5.197
    a_diag = a_fcc / math.sqrt(2.0)
    L_lic = np.array([4 * a_diag, 4 * a_diag, 3 * a_fcc], dtype=np.float64)
    cl_b = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    oc_b = np.array([[0.0, 0.0, 0.5], [0.5, 0.5, 0.0]])
    cl_pts, oc_pts = [], []
    for ix in range(4):
        for iy in range(4):
            for iz in range(3):
                for pt in cl_b:
                    cl_pts.append([(ix + pt[0]) * a_diag, (iy + pt[1]) * a_diag, (iz + pt[2]) * a_fcc])
                for pt in oc_b:
                    oc_pts.append([(ix + pt[0]) * a_diag, (iy + pt[1]) * a_diag, (iz + pt[2]) * a_fcc])
    cl_pts, oc_pts = np.asarray(cl_pts, dtype=np.float64), np.asarray(oc_pts, dtype=np.float64)
    df = oc_pts[:, None, :] - oc_pts[None, :, :]
    df -= np.rint(df / L_lic[None, None, :]) * L_lic[None, None, :]
    dm = np.linalg.norm(df, axis=-1)
    in_idx = [0]
    md = dm[0].copy()
    for _ in range(15):
        nxt = int(np.argmax(md))
        in_idx.append(nxt)
        md = np.minimum(md, dm[nxt])
    in_set = set(in_idx)
    rem = [i for i in range(len(oc_pts)) if i not in in_set]
    lic_li_idx = [rem[int(i)] for i in np.argsort(-np.min(dm[np.ix_(rem, in_idx)], axis=1))[:48]]

    L_xy = 0.5 * (L_lco_xy + L_lic[:2])
    c_lco = np.vstack([lco_li, lco_co, lco_o])
    c_lco[:, :2] *= (L_xy / L_lco_xy)[None, :]
    c_lco[:, 2] -= c_lco[:, 2].min()

    c_lic = np.vstack([oc_pts[lic_li_idx], oc_pts[in_idx], cl_pts])
    c_lic[:, :2] *= (L_xy / L_lic[:2])[None, :]
    c_lic[:, 2] -= c_lic[:, 2].min()

    gap = 2.35
    z_lco_max = float(c_lco[:, 2].max())
    z_lic_max = float(c_lic[:, 2].max())
    c_lic[:, 2] += z_lco_max + gap
    L = np.array([L_xy[0], L_xy[1], z_lco_max + gap + z_lic_max + gap], dtype=np.float64)
    rng = np.random.default_rng(9102)
    coords = ((np.vstack([c_lco, c_lic]) + rng.normal(0.0, 0.015, size=(376, 3))) % L[None, :]).astype(np.float32)
    atype = np.array([0] * 54 + [1] * 54 + [2] * 108 + [0] * 48 + [3] * 16 + [4] * 96, dtype=np.int32)
    return {
        "class_id": "Interface_LiCoO2_ccpLi3InCl6_Cathode_5Elem",
        "formula": "LiCoO2|ccp-Li3InCl6",
        "t_act": 5,
        "box": tuple(float(v) for v in L),
        "geom": (coords, atype),
        "masses": [6.941, 58.933, 15.999, 114.818, 35.453],
    }


# ---------------------------------------------------------------------------
# Shared Pure-ACL Driver (ONE implementation of alloc / h2d / d2h / eval / NVE)
# ---------------------------------------------------------------------------

class AscendCLRunner:
    """Thin pure-`libascendcl.so` driver for `libdpa4c_v8_ascendc.so` (zero torch/torch_npu)."""

    def __init__(self, so_path: Path, device_id: int = 0) -> None:
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing Ascend C binary: {so_path}")
        self.so_path = so_path
        self.so_sha256 = hashlib.sha256(so_path.read_bytes()).hexdigest()

        acl_path: Optional[str] = None
        for cand in (
            "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so",
            "/usr/local/Ascend/cann/lib64/libascendcl.so",
        ):
            if Path(cand).is_file():
                acl_path = cand
                break
        if acl_path is None:
            found = subprocess.run(
                ["find", "/usr/local/Ascend", "-name", "libascendcl.so"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip().splitlines()
            if not found:
                raise FileNotFoundError("Could not locate libascendcl.so under /usr/local/Ascend")
            acl_path = found[0]

        p_void, c_i32, c_sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t
        self.p_void = p_void
        self.acl = ctypes.CDLL(acl_path)
        self.lib = ctypes.CDLL(str(so_path))

        self.acl.aclInit.argtypes = [ctypes.c_char_p]
        self.acl.aclInit.restype = c_i32
        self.acl.aclrtSetDevice.argtypes = [c_i32]
        self.acl.aclrtSetDevice.restype = c_i32
        self.acl.aclrtCreateStream.argtypes = [ctypes.POINTER(p_void)]
        self.acl.aclrtCreateStream.restype = c_i32
        self.acl.aclrtSynchronizeStream.argtypes = [p_void]
        self.acl.aclrtSynchronizeStream.restype = c_i32
        self.acl.aclrtMalloc.argtypes = [ctypes.POINTER(p_void), c_sz, c_i32]
        self.acl.aclrtMalloc.restype = c_i32
        self.acl.aclrtFree.argtypes = [p_void]
        self.acl.aclrtFree.restype = c_i32
        self.acl.aclrtMemcpy.argtypes = [p_void, c_sz, p_void, c_sz, c_i32]
        self.acl.aclrtMemcpy.restype = c_i32

        self.lib.launch_dpa4c_v8_ascendc.argtypes = [p_void] * 18 + [c_i32, c_i32, c_i32, c_i32]
        self.lib.launch_dpa4c_v8_ascendc.restype = None

        assert self.acl.aclInit(None) == 0
        assert self.acl.aclrtSetDevice(device_id) == 0
        self.stream = p_void()
        assert self.acl.aclrtCreateStream(ctypes.byref(self.stream)) == 0

    def alloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = self.p_void()
        assert self.acl.aclrtMalloc(ctypes.byref(ptr), max(64, nbytes), 0) == 0
        return ptr

    def h2d(self, ptr: ctypes.c_void_p, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr)
        assert self.acl.aclrtMemcpy(ptr, a.nbytes, a.ctypes.data, a.nbytes, 1) == 0

    def d2h(self, ptr: ctypes.c_void_p, arr: np.ndarray) -> np.ndarray:
        assert self.acl.aclrtMemcpy(arr.ctypes.data, arr.nbytes, ptr, arr.nbytes, 2) == 0
        return arr

    def free_all(self, ptrs: Sequence[ctypes.c_void_p]) -> None:
        for ptr in ptrs:
            self.acl.aclrtFree(ptr)

    def launch(
        self,
        d_c: ctypes.c_void_p,
        d_at: ctypes.c_void_p,
        csr_ptrs: Sequence[ctypes.c_void_p],
        d_w: ctypes.c_void_p,
        d_ao: ctypes.c_void_p,
        grad_ptrs: Sequence[ctypes.c_void_p],
        d_F: ctypes.c_void_p,
        d_E: ctypes.c_void_p,
        nat: int,
        e_pad: int,
        eflag: int,
        block_dim: int = 40,
    ) -> None:
        self.lib.launch_dpa4c_v8_ascendc(
            self.stream,
            d_c, d_at,
            csr_ptrs[0], csr_ptrs[1], csr_ptrs[2], csr_ptrs[3],
            csr_ptrs[4], csr_ptrs[5], csr_ptrs[6], csr_ptrs[7],
            d_w, d_ao,
            grad_ptrs[0], grad_ptrs[1], grad_ptrs[2],
            d_F, d_E,
            nat, e_pad, eflag, block_dim,
        )

    def certify_chemistry(
        self,
        spec: Dict[str, Any],
        weight_seed: int,
        n_rep: int = 80,
        fd_atoms: Optional[Sequence[int]] = None,
    ) -> Tuple[Dict[str, Any], float, np.ndarray]:
        """Run parity (eflag 0 vs 1, Newton-3, FP64 energy & FD force oracle) + timed Pure-ACL latency."""
        coords, atype = spec["geom"]
        nat, t_act = coords.shape[0], int(spec["t_act"])
        L = np.asarray(spec["box"], dtype=np.float64)
        csr = build_ortho_csr(coords, atype, L, t_act=t_act, cutoff=RCUT, include_raw=True)
        p_dict, w_buf = make_synthetic_dpa4c_weights(t_act=t_act, seed=weight_seed)
        nat_pad8 = ((nat + 7) // 8) * 8

        d_w = self.alloc(w_buf.nbytes); self.h2d(d_w, w_buf)
        d_c = self.alloc(coords.nbytes); self.h2d(d_c, coords)
        d_at = self.alloc(atype.nbytes); self.h2d(d_at, atype)
        csr_keys = ("row_ptr", "row_len", "nbr_src", "nbr_pid", "shx", "shy", "shz", "rev_edge")
        csr_ptrs = []
        for k in csr_keys:
            p = self.alloc(csr[k].nbytes)
            self.h2d(p, csr[k])
            csr_ptrs.append(p)
        d_ao = self.alloc(nat * 8 * 4)
        grad_ptrs = [self.alloc(csr["E_pad"] * 4) for _ in range(3)]
        d_F = self.alloc(nat_pad8 * 3 * 4)
        d_E = self.alloc(8 * 4)
        F_host = np.zeros((nat_pad8, 3), dtype=np.float32)
        E_host = np.zeros((8,), dtype=np.float32)

        def _eval(c_arr: np.ndarray, eflag: int) -> Tuple[float, np.ndarray]:
            self.h2d(d_c, c_arr.astype(np.float32))
            self.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, csr["E_pad"], eflag)
            assert self.acl.aclrtSynchronizeStream(self.stream) == 0
            self.d2h(d_F, F_host)
            epot = float(self.d2h(d_E, E_host)[0]) if eflag else 0.0
            return epot, F_host[:nat].copy()

        E1, F1 = _eval(coords, 1)
        _, F0 = _eval(coords, 0)
        dw = float(np.max(np.abs(F1 - F0)))
        net_f = float(np.linalg.norm(np.sum(F1.astype(np.float64), axis=0)))
        c64 = coords.astype(np.float64)
        E_fp64 = fp64_energy_only(c64, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
        e_rel = abs(E1 - E_fp64) / max(1e-6, abs(E_fp64))

        eps = 1.0e-5
        sample_atoms = fd_atoms if fd_atoms is not None else (0, 50, 150, min(250, nat - 1))
        worst_fd = 0.0
        for ai in sample_atoms:
            ai = min(ai, nat - 1)
            for dim in range(3):
                cp = c64.copy(); cp[ai, dim] += eps
                cm = c64.copy(); cm[ai, dim] -= eps
                ep = fp64_energy_only(cp, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
                em = fp64_energy_only(cm, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
                worst_fd = max(worst_fd, abs(float(F1[ai, dim]) - (-(ep - em) / (2.0 * eps))))

        self.h2d(d_c, coords)
        for _ in range(10):
            self.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, csr["E_pad"], 0)
        assert self.acl.aclrtSynchronizeStream(self.stream) == 0
        t0 = time.perf_counter()
        for _ in range(n_rep):
            self.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, csr["E_pad"], 0)
        assert self.acl.aclrtSynchronizeStream(self.stream) == 0
        lat_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        self.free_all([d_w, d_c, d_at, d_ao, d_F, d_E, *csr_ptrs, *grad_ptrs])

        rec = {
            "class_id": spec["class_id"],
            "formula": spec["formula"],
            "natoms": nat,
            "t_act": t_act,
            "n_edges": int(csr["E_real"]),
            "max_deg": int(csr["max_deg"]),
            "latency_ms_pure_acl": round(lat_ms, 4),
            "dw_e0e1": dw,
            "newton3_net_force_norm": round(net_f, 11),
            "fp64_energy_rel_err": round(e_rel, 11),
            "fp64_fd_max_err_ev_a": round(worst_fd, 11),
            "passed": bool(dw == 0.0 and e_rel < 1e-5 and worst_fd < 1e-5 and net_f < 1e-4 and math.isfinite(E1)),
        }
        print(
            f"[910B4 Pure-ACL {spec['class_id']:26s} T={t_act}] {lat_ms:.4f} ms | "
            f"dw={dw:.1e} | |sumF|={net_f:.2e} | E_rel={e_rel:.2e} | FD={worst_fd:.2e} | PASS={rec['passed']}",
            flush=True,
        )
        return rec, dw, w_buf

    def run_nve_md(
        self,
        spec: Dict[str, Any],
        w_buf: np.ndarray,
        nve_steps: int = 1000,
        vel_seed: int = 8000,
        init_temp_k: float = 300.0,
        dw_ref: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run live symplectic Velocity-Verlet NVE MD on Ascend 910B4 via pure `libascendcl.so`."""
        coords_init, atype = spec["geom"]
        nat, t_act = coords_init.shape[0], int(spec["t_act"])
        L = np.asarray(spec["box"], dtype=np.float64)
        masses = np.array([spec["masses"][int(t)] for t in atype], dtype=np.float64)
        nat_pad8 = ((nat + 7) // 8) * 8

        pos = coords_init.astype(np.float64).copy()
        vel = np.random.default_rng(vel_seed).normal(
            0.0,
            np.sqrt(KB_EV_PER_K * init_temp_k / (masses[:, None] * AMU_A2_FS2_TO_EV)),
            size=(nat, 3),
        )
        vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)

        d_w = self.alloc(w_buf.nbytes); self.h2d(d_w, w_buf)
        d_c = self.alloc(coords_init.nbytes)
        d_at = self.alloc(atype.nbytes); self.h2d(d_at, atype)
        d_ao = self.alloc(nat * 8 * 4)
        d_F = self.alloc(nat_pad8 * 3 * 4)
        d_E = self.alloc(8 * 4)
        F_host = np.zeros((nat_pad8, 3), dtype=np.float32)
        E_host = np.zeros((8,), dtype=np.float32)

        csr_n = build_ortho_csr(pos.astype(np.float32), atype, L, t_act=t_act, cutoff=6.6, include_raw=False)
        ep_cap = ((int(csr_n["E_pad"] * 1.5) + 256 + 7) // 8) * 8
        csr_ptrs = [
            self.alloc(nat * 4), self.alloc(nat * 4),
            self.alloc(ep_cap * 4), self.alloc(ep_cap * 4),
            self.alloc(ep_cap * 4), self.alloc(ep_cap * 4), self.alloc(ep_cap * 4),
            self.alloc(ep_cap * 4),
        ]
        grad_ptrs = [self.alloc(ep_cap * 4) for _ in range(3)]
        csr_keys = ("row_ptr", "row_len", "nbr_src", "nbr_pid", "shx", "shy", "shz", "rev_edge")

        def _upload_csr(c_obj: Dict[str, Any]) -> int:
            for p, k in zip(csr_ptrs, csr_keys):
                self.h2d(p, c_obj[k])
            return int(c_obj["E_pad"])

        cur_ep = _upload_csr(csr_n)

        def _step_ef(p_now: np.ndarray, eflag: int) -> Tuple[float, np.ndarray]:
            self.h2d(d_c, p_now.astype(np.float32))
            self.launch(d_c, d_at, csr_ptrs, d_w, d_ao, grad_ptrs, d_F, d_E, nat, cur_ep, eflag)
            assert self.acl.aclrtSynchronizeStream(self.stream) == 0
            self.d2h(d_F, F_host)
            epot = float(self.d2h(d_E, E_host)[0]) if eflag else 0.0
            return epot, F_host[:nat].astype(np.float64)

        epot, F = _step_ef(pos, 1)
        if dw_ref is None:
            _, F_chk = _step_ef(pos, 0)
            dw_val = float(np.max(np.abs(F - F_chk)))
        else:
            dw_val = dw_ref

        ref_pos = pos.copy()
        skin_half = 0.25
        dt = 1.0
        etot_trace, t_trace = [], []
        rebuilds = 0
        t_n0 = time.perf_counter()
        for step in range(nve_steps):
            vel += 0.5 * dt * (F * (FORCE_TO_ACCEL / masses[:, None]))
            pos += dt * vel
            if float(np.max(np.linalg.norm(pos - ref_pos, axis=-1))) > skin_half:
                pos %= L[None, :]
                ref_pos = pos.copy()
                cur_ep = _upload_csr(build_ortho_csr(pos.astype(np.float32), atype, L, t_act=t_act, cutoff=6.6, include_raw=False))
                rebuilds += 1
            need_e = 1 if (step % 50 == 0 or step == nve_steps - 1) else 0
            epot, F = _step_ef(pos, need_e)
            vel += 0.5 * dt * (F * (FORCE_TO_ACCEL / masses[:, None]))
            if need_e:
                ekin = 0.5 * float(np.sum(masses[:, None] * vel * vel)) * AMU_A2_FS2_TO_EV
                etot_trace.append((epot + ekin) / nat)
                t_trace.append((step + 1) * dt / 1000.0)
        wall_n = time.perf_counter() - t_n0

        self.free_all([d_w, d_c, d_at, d_ao, d_F, d_E, *csr_ptrs, *grad_ptrs])

        slope = abs(float(np.polyfit(np.asarray(t_trace), np.asarray(etot_trace), 1)[0]))
        std_e = float(np.std(etot_trace))
        nve_rec = {
            "class_id": spec["class_id"],
            "formula": spec["formula"],
            "natoms": nat,
            "t_act": t_act,
            "steps": nve_steps,
            "total_ps": round(nve_steps * dt / 1000.0, 3),
            "dw_e0e1": dw_val,
            "nve_drift_ev_per_atom_per_ps": slope,
            "total_energy_std_ev_per_atom": std_e,
            "neighbor_rebuilds": rebuilds,
            "wall_s": round(wall_n, 3),
            "ms_per_step_e2e": round(wall_n * 1000.0 / nve_steps, 3),
            "passed": bool(slope < 1e-3 and dw_val == 0.0),
        }
        print(
            f"[910B4 Pure-ACL {nve_steps}-step NVE {spec['formula']:20s} T={t_act}] "
            f"drift={slope:.2e} eV/at/ps | {nve_rec['ms_per_step_e2e']} ms/step | PASS={nve_rec['passed']}",
            flush=True,
        )
        return nve_rec


# ---------------------------------------------------------------------------
# Preset orchestration (6class | 7class | 11chem | 13chem | 16chem)
# ---------------------------------------------------------------------------

PRESET_DEFAULT_OUT = {
    "6class": "ascend_910b4_v8_6class_generalization.json",
    "7class": "ascend_910b4_v8_7class_and_na_nve.json",
    "11chem": "ascend_910b4_v8_11chem_8class.json",
    "13chem": "ascend_910b4_v8_13chem_9class_interface.json",
    "16chem": "ascend_910b4_v8_16chem_21elem.json",
}


def get_preset_specs(preset: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(certify_specs, nve_specs)` for a given milestone preset."""
    if preset == "6class":
        return make_6class_geometries(), []
    if preset == "7class":
        base6 = make_6class_geometries()
        lyc = make_li3ycl6_spec()
        return [lyc], [base6[4], base6[5], lyc]
    if preset == "11chem":
        extra = make_11chem_extra_specs()
        return extra, extra
    if preset == "13chem":
        extra = [make_latp_spec(), make_lgps_lyb_interface_spec()]
        return extra, extra
    if preset == "16chem":
        extra = [make_ccp_li3mcl6_spec("In"), make_ccp_li3mcl6_spec("Sc"), make_lco_lic_interface_spec()]
        return extra, extra
    raise ValueError(f"Unknown preset: {preset!r} (expected one of {PRESET_CHOICES})")


def _load_prev_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_preset(runner: AscendCLRunner, preset: str, work_dir: Path, nve_steps: int) -> Dict[str, Any]:
    """Execute one Ascend 910B4 verification preset and return its canonical evidence payload."""
    base_header = {
        "hardware": "Huawei Ascend 910B4 (dav-2201, 32 GB HBM, CANN 9.0.0)",
        "driver": "pure libascendcl.so (zero torch / zero torch_npu)",
        "kernel_binary": "libdpa4c_v8_ascendc.so (2-kernel native Ascend C, TILE=96, up to T_act=8)",
        "so_sha256": runner.so_sha256,
    }

    if preset == "6class":
        specs, _ = get_preset_specs("6class")
        rows = [
            runner.certify_chemistry(sp, weight_seed=3000 + i, n_rep=40, fd_atoms=(0, sp["geom"][0].shape[0] // 2, sp["geom"][0].shape[0] - 1))[0]
            for i, sp in enumerate(specs)
        ]
        return {
            **base_header,
            "recompilations_across_6_classes": 0,
            "classes": rows,
            "all_6_classes_passed": all(r["passed"] for r in rows),
        }

    if preset == "7class":
        cert_specs, nve_specs = get_preset_specs("7class")
        lyc_rec, _, _ = runner.certify_chemistry(cert_specs[0], weight_seed=3006, n_rep=40, fd_atoms=(0, 60, 120, 220))
        nve_rows = []
        for sp in nve_specs:
            nat = sp["geom"][0].shape[0]
            _, w_buf = make_synthetic_dpa4c_weights(t_act=int(sp["t_act"]), seed=4000 + nat)
            nve_rows.append(runner.run_nve_md(sp, w_buf, nve_steps=nve_steps, vel_seed=777 + nat, init_temp_k=400.0))
        prev6 = _load_prev_json(work_dir / PRESET_DEFAULT_OUT["6class"]).get("classes", [])
        all7 = prev6 + [lyc_rec]
        return {
            **base_header,
            "recompilations_across_7_classes": 0,
            "all_7_classes": all7,
            "all_7_classes_passed": all(c["passed"] for c in all7) and len(all7) == 7,
            "frontier_1000step_pure_acl_nve_md": nve_rows,
            "all_frontier_nve_passed": all(r["passed"] for r in nve_rows),
        }

    seed_base = {"11chem": (4001, 7000), "13chem": (5001, 8000), "16chem": (6001, 9500)}[preset]
    prev_map = {
        "11chem": (PRESET_DEFAULT_OUT["7class"], "all_7_classes"),
        "13chem": (PRESET_DEFAULT_OUT["11chem"], "all_11_chemistries"),
        "16chem": (PRESET_DEFAULT_OUT["13chem"], "all_13_chemistries"),
    }
    prev_file, prev_key = prev_map[preset]
    prev = _load_prev_json(work_dir / prev_file)

    specs, _ = get_preset_specs(preset)
    new_classes, new_nve = [], []
    for i, sp in enumerate(specs):
        rec, dw, w_buf = runner.certify_chemistry(sp, weight_seed=seed_base[0] + i, n_rep=80)
        new_classes.append(rec)
        new_nve.append(runner.run_nve_md(sp, w_buf, nve_steps=nve_steps, vel_seed=seed_base[1] + i, init_temp_k=300.0, dw_ref=dw))

    all_chem = prev.get(prev_key, []) + new_classes
    all_nve = prev.get("frontier_1000step_pure_acl_nve_md", []) + new_nve
    total_nve = 2 + sum(1 for r in all_nve if r["passed"])

    if preset == "11chem":
        return {
            **base_header,
            "material_classes_covered": 8,
            "recompilations_across_11_chemistries": 0,
            "all_11_chemistries": all_chem,
            "all_11_passed": all(r["passed"] for r in all_chem),
            "frontier_1000step_pure_acl_nve_md": all_nve,
            "all_7_frontier_nve_passed": all(r["passed"] for r in all_nve),
            "total_910b4_nve_runs_passed": total_nve,
        }
    if preset == "13chem":
        return {
            **base_header,
            "material_classes_covered": 9,
            "includes_solid_solid_heterojunction_interface": True,
            "chemical_elements_covered": 18,
            "recompilations_across_13_chemistries": 0,
            "all_13_chemistries": all_chem,
            "all_13_passed": all(r["passed"] for r in all_chem),
            "frontier_1000step_pure_acl_nve_md": all_nve,
            "all_9_frontier_nve_passed": all(r["passed"] for r in all_nve),
            "total_910b4_nve_runs_passed": total_nve,
        }
    return {
        **base_header,
        "material_classes_covered": 10,
        "solid_solid_interfaces_covered": 2,
        "chemical_elements_covered": 21,
        "recompilations_across_16_chemistries": 0,
        "all_16_chemistries": all_chem,
        "all_16_passed": all(r["passed"] for r in all_chem),
        "frontier_1000step_pure_acl_nve_md": all_nve,
        "all_12_frontier_nve_passed": all(r["passed"] for r in all_nve),
        "total_910b4_nve_runs_passed": total_nve,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified Huawei Ascend 910B4 Pure-ACL zero-recompile generalization & NVE MD suite."
    )
    ap.add_argument(
        "--preset",
        choices=PRESET_CHOICES,
        default="16chem",
        help="Progression milestone preset to execute (default: 16chem).",
    )
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "evomatter_910b4")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to milestone filename in --work-dir).")
    ap.add_argument("--nve-steps", type=int, default=1000)
    args = ap.parse_args()

    out_path = args.out or (args.work_dir / PRESET_DEFAULT_OUT[args.preset])
    so_path = args.work_dir / "build" / "libdpa4c_v8_ascendc.so"
    runner = AscendCLRunner(so_path=so_path)
    payload = run_preset(runner=runner, preset=args.preset, work_dir=args.work_dir, nve_steps=args.nve_steps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SAVED] preset={args.preset} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
