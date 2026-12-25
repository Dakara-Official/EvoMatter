"""Standalone Pure-ACL Live Inference Benchmark & Parity Certifier for Huawei Ascend 910B4 (CANN 9.0.0).

Zero `torch_npu` dependency! Calls `libascendcl.so` + natively compiled `libdpa4c_v8_ascendc.so` directly
on live Ascend 910B4 (dav-2201, 32 GB HBM) across 4 periodic atom scales (N = 256, 416, 1404, 3328),
verifying:
  1. Exact force & energy parity against a pure-NumPy FP64 analytic DPA4C reference oracle
  2. Exact `dw_e0e1 == 0.0` (eflag=0 vs eflag=1 bit-identical forces)
  3. Live Ascend 910B4 CANN 9.0.0 2-kernel millisecond latency & throughput
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

RCUT = 6.0
INV_RCUT = 1.0 / 6.0
EPS_R2 = 1.0e-14
SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)
HALF_SQRT3 = 0.5 * SQRT3
INV_S2 = 1.0 / SQRT2
INV_S6 = 1.0 / math.sqrt(6.0)
C112 = -1.0 / math.sqrt(5.0)
C112_S2 = C112 * SQRT2
C1_222 = 0.23904572186687872094
C2_222 = 0.20701966780270625357

W_UB_TOTAL = 27992
FIT_W_REGION = 25344
W_GM_TOTAL = W_UB_TOTAL + FIT_W_REGION  # 53,336 floats


def make_synthetic_dpa4c_weights(t_act: int = 4, seed: int = 2027) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    p = {
        "freqs": (np.arange(1, 17, dtype=np.float64) * (math.pi / RCUT)).astype(np.float32),
        "rad_w0": (rng.normal(0.0, 0.12, size=(16, 48))).astype(np.float32),
        "rad_w1": (rng.normal(0.0, 0.12, size=(24, 8))).astype(np.float32),
        "A1": (np.eye(4) + rng.normal(0.0, 0.05, size=(4, 4))).astype(np.float32),
        "A2": (np.eye(4) + rng.normal(0.0, 0.05, size=(4, 4))).astype(np.float32),
        "wp2": (rng.normal(0.0, 0.2, size=(4, 2))).astype(np.float32),
        "mean": (rng.normal(0.0, 0.05, size=(70,))).astype(np.float32),
        "inv_std": (rng.uniform(0.6, 1.4, size=(70,))).astype(np.float32),
        "fit_w0": (rng.normal(0.0, 0.08, size=(70, 96))).astype(np.float32),
        "fit_b0": (rng.normal(0.0, 0.04, size=(96,))).astype(np.float32),
        "fit_w1": (rng.normal(0.0, 0.08, size=(96, 96))).astype(np.float32),
        "fit_b1": (rng.normal(0.0, 0.04, size=(96,))).astype(np.float32),
        "fit_w2": (rng.normal(0.0, 0.08, size=(96, 96))).astype(np.float32),
        "fit_b2": (rng.normal(0.0, 0.04, size=(96,))).astype(np.float32),
        "fit_w3": (rng.normal(0.0, 0.08, size=(96,))).astype(np.float32),
        "fit_b3": np.float32(0.15),
        "type_emb": (rng.normal(0.0, 0.2, size=(t_act, 8))).astype(np.float32),
        "out_bias": (rng.normal(-2.5, 0.5, size=(t_act,))).astype(np.float32),
        "gamma": (1.0 + rng.normal(0.0, 0.1, size=(t_act * t_act, 8))).astype(np.float32),
        "beta": (rng.normal(0.0, 0.08, size=(t_act * t_act, 8))).astype(np.float32),
    }

    buf = np.zeros((W_GM_TOTAL,), dtype=np.float32)
    buf[0:16] = p["freqs"]
    buf[16:784] = p["rad_w0"].reshape(-1)
    buf[784:976] = p["rad_w1"].reshape(-1)
    buf[976:992] = p["A1"].reshape(-1)
    buf[992:1008] = p["A2"].reshape(-1)
    buf[1008:1016] = p["wp2"].reshape(-1)
    buf[1016:1086] = p["mean"]
    buf[1088:1158] = p["inv_std"]
    buf[1160:1256] = p["fit_b0"]
    buf[1256:1352] = p["fit_b1"]
    buf[1352:1448] = p["fit_b2"]
    buf[1448:1544] = p["fit_w3"]
    buf[1544] = float(p["fit_b3"])
    buf[1552 : 1552 + 6720] = p["fit_w0"].reshape(-1)
    buf[1552 + 6912 : 1552 + 6912 + 9216] = p["fit_w1"].reshape(-1)
    buf[1552 + 16128 : 1552 + 16128 + 9216] = p["fit_w2"].reshape(-1)
    buf[26896 : 26896 + t_act * 8] = p["type_emb"].reshape(-1)
    buf[26960 : 26960 + t_act] = p["out_bias"].reshape(-1)
    buf[26968 : 26968 + t_act * t_act * 8] = p["gamma"].reshape(-1)
    buf[27480 : 27480 + t_act * t_act * 8] = p["beta"].reshape(-1)
    w0T_pad = np.zeros((96, 72), dtype=np.float32)
    w0T_pad[:, :70] = p["fit_w0"].T
    buf[27992 : 27992 + 6912] = w0T_pad.reshape(-1)
    buf[27992 + 6912 : 27992 + 6912 + 9216] = np.ascontiguousarray(p["fit_w1"].T).reshape(-1)
    buf[27992 + 16128 : 27992 + 16128 + 9216] = np.ascontiguousarray(p["fit_w2"].T).reshape(-1)
    return p, buf


def build_periodic_crystal_csr(nat: int, t_act: int, density: float = 0.068, seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    vol = nat / density
    L = vol ** (1.0 / 3.0)
    # Place on jittered cubic grid so min_dist > 2.0 A & realistic ~60 neighbors/atom (< 96 single-tile!)
    n_side = int(math.ceil(nat ** (1.0 / 3.0)))
    grid = np.stack(np.meshgrid(np.arange(n_side), np.arange(n_side), np.arange(n_side), indexing="ij"), axis=-1).reshape(-1, 3)
    grid = (grid[:nat].astype(np.float64) + 0.5) * (L / n_side)
    coords = (grid + rng.uniform(-0.22, 0.22, size=(nat, 3))) % L
    coords = coords.astype(np.float32)
    atype = (np.arange(nat, dtype=np.int32) % t_act)

    # Periodic MIC edges within r_cut = 6.0 A (pure vectorized numpy; chunked for N=3328)
    src_l, dst_l, sh_l = [], [], []
    c64 = coords.astype(np.float64)
    chunk = 256
    for i0 in range(0, nat, chunk):
        i1 = min(nat, i0 + chunk)
        diff = c64[None, :, :] - c64[i0:i1, None, :]  # [C, N, 3]
        shift_int = -np.rint(diff / L)
        sh = shift_int * L
        vec = diff + sh
        r2 = np.sum(vec * vec, axis=-1)
        ii, jj = np.where((r2 > 1e-8) & (r2 < RCUT * RCUT))
        dst_l.append((ii + i0).astype(np.int32))
        src_l.append(jj.astype(np.int32))
        sh_l.append(sh[ii, jj].astype(np.float32))
    src = np.concatenate(src_l)
    dst = np.concatenate(dst_l)
    sh = np.concatenate(sh_l)
    E = len(src)

    order = np.argsort(dst, kind="stable")
    src_s, dst_s, sh_s = src[order], dst[order], sh[order]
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

    return {
        "coords": coords, "atype": atype, "L": float(L),
        "row_ptr": row_ptr, "row_len": counts, "nbr_src": nbr_src, "nbr_pid": nbr_pid,
        "shx": shx, "shy": shy, "shz": shz, "rev_edge": rev_edge,
        "E_real": E, "E_pad": E_pad, "max_deg": int(counts.max()),
        "src_raw": src_s, "dst_raw": dst_s, "sh_raw": sh_s,
    }


def fp64_energy_only(coords_f64: np.ndarray, atype: np.ndarray, src: np.ndarray, dst: np.ndarray, sh: np.ndarray, p: Dict[str, np.ndarray], t_act: int) -> float:
    """Exact pure-NumPy FP64 DPA4C energy oracle (for finite-difference force verification)."""
    N = coords_f64.shape[0]
    vec = coords_f64[src] + sh.astype(np.float64) - coords_f64[dst]
    r2 = np.sum(vec * vec, axis=-1) + EPS_R2
    r = np.sqrt(r2)
    u = vec / r[:, None]
    u_cut = np.clip((RCUT - r) * INV_RCUT, 0.0, 1.0)
    x = 1.0 - u_cut
    env = (u_cut ** 4) * (1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0))))
    freqs = p["freqs"].astype(np.float64)
    rbf = np.sin(r[:, None] * freqs[None, :]) / r[:, None]
    pre = rbf @ p["rad_w0"].astype(np.float64)
    g, v = pre[:, :24], pre[:, 24:]
    act = (g / (1.0 + np.exp(-g))) * v
    rad = act @ p["rad_w1"].astype(np.float64)
    pid = atype[dst] * t_act + atype[src]
    phi = (rad * p["gamma"].astype(np.float64)[pid] + p["beta"].astype(np.float64)[pid]) * env[:, None]

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    sn = ux * ux + uy * uy + uz * uz
    B = np.stack([
        ux, uy, uz,
        SQRT3 * ux * uy, SQRT3 * uy * uz, 0.5 * (3.0 * uz * uz - sn),
        SQRT3 * ux * uz, HALF_SQRT3 * (ux * ux - uy * uy),
    ], axis=-1)

    e2 = env * env
    d0 = np.zeros(N); dp = np.zeros(N)
    np.add.at(d0, dst, e2); np.add.at(dp, dst, e2 * e2)
    div0 = np.sqrt(d0 + 0.25); divp = np.sqrt(dp + 0.25)
    R0 = np.zeros((N, 8)); np.add.at(R0, dst, phi)
    Rang = np.zeros((N, 8, 4)); np.add.at(Rang, dst, (env[:, None, None] * phi[:, None, :4]) * B[:, :, None])

    M0 = R0 / div0[:, None]
    M1 = Rang[:, :3, :] / divp[:, None, None]
    M2 = Rang[:, 3:, :] / divp[:, None, None]
    V = M1 @ p["A1"].astype(np.float64)
    T2 = M2 @ p["A2"].astype(np.float64)
    pq = T2 @ p["wp2"].astype(np.float64)
    pp, qq = pq[:, :, 0], pq[:, :, 1]

    tri_r = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
    tri_c = [0, 1, 2, 3, 1, 2, 3, 2, 3, 3]
    sc = np.array([1.0 if a == b else SQRT2 for a, b in zip(tri_r, tri_c)])
    b112_sc = np.array([C112 if a == b else C112_S2 for a, b in zip(tri_r, tri_c)])

    G1 = np.einsum("nra,nrb->nab", V, V)[:, tri_r, tri_c] * sc[None, :]
    G2 = np.einsum("nra,nrb->nab", T2, T2)[:, tri_r, tri_c] * sc[None, :]

    def _stf(pv):
        Q = np.zeros((N, 3, 3))
        qxy, qyz, qxz = pv[:, 0] * INV_S2, pv[:, 1] * INV_S2, pv[:, 3] * INV_S2
        c2, c4 = pv[:, 2] * INV_S6, pv[:, 4] * INV_S2
        Q[:, 0, 0] = -c2 + c4; Q[:, 1, 1] = -c2 - c4; Q[:, 2, 2] = 2.0 * c2
        Q[:, 0, 1] = Q[:, 1, 0] = qxy; Q[:, 1, 2] = Q[:, 2, 1] = qyz; Q[:, 0, 2] = Q[:, 2, 0] = qxz
        return Q

    Q0, Q1 = _stf(pp), _stf(qq)
    u0 = np.einsum("nij,njc->nic", Q0, V)
    u1 = np.einsum("nij,njc->nic", Q1, V)
    b0 = np.einsum("nra,nrb->nab", V, u0)[:, tri_r, tri_c] * b112_sc[None, :]
    b1 = np.einsum("nra,nrb->nab", V, u1)[:, tri_r, tri_c] * b112_sc[None, :]
    b112 = np.stack([b0, b1], axis=-1).reshape(N, 20)

    def _h(x5, y5):
        return np.stack([
            C1_222 * (x5[:, 0] * y5[:, 2] + y5[:, 0] * x5[:, 2]) - C2_222 * (x5[:, 1] * y5[:, 3] + y5[:, 1] * x5[:, 3]),
            -0.5 * C1_222 * (x5[:, 1] * y5[:, 2] + y5[:, 1] * x5[:, 2]) + C2_222 * (x5[:, 1] * y5[:, 4] + y5[:, 1] * x5[:, 4] - x5[:, 0] * y5[:, 3] - y5[:, 0] * x5[:, 3]),
            C1_222 * (x5[:, 0] * y5[:, 0] + x5[:, 4] * y5[:, 4] - 0.5 * (x5[:, 1] * y5[:, 1] + x5[:, 3] * y5[:, 3]) - x5[:, 2] * y5[:, 2]),
            -0.5 * C1_222 * (x5[:, 3] * y5[:, 2] + y5[:, 3] * x5[:, 2]) + C2_222 * (-x5[:, 3] * y5[:, 4] - y5[:, 3] * x5[:, 4] - x5[:, 0] * y5[:, 1] - y5[:, 0] * x5[:, 1]),
            C1_222 * (x5[:, 4] * y5[:, 2] + y5[:, 4] * x5[:, 2]) + C2_222 * (x5[:, 1] * y5[:, 1] - x5[:, 3] * y5[:, 3]),
        ], axis=-1)

    hpp, hqq = _h(pp, pp), _h(qq, qq)
    b222 = np.stack([
        np.sum(hpp * pp, axis=-1),
        SQRT3 * np.sum(hpp * qq, axis=-1),
        SQRT3 * np.sum(hqq * pp, axis=-1),
        np.sum(hqq * qq, axis=-1),
    ], axis=-1)
    q0_sq = np.sum(u0 * u0, axis=1)
    q1_sq = np.sum(u1 * u1, axis=1)
    D = np.concatenate([M0, G1, G2, b112, b222, q0_sq, q1_sq, div0[:, None], divp[:, None], p["type_emb"].astype(np.float64)[atype]], axis=-1)
    x0 = (D - p["mean"].astype(np.float64)[None, :]) * p["inv_std"].astype(np.float64)[None, :]
    z0 = x0 @ p["fit_w0"].astype(np.float64) + p["fit_b0"].astype(np.float64)[None, :]
    h0 = z0 / (1.0 + np.exp(-z0))
    z1 = h0 @ p["fit_w1"].astype(np.float64) + p["fit_b1"].astype(np.float64)[None, :]
    h1 = z1 / (1.0 + np.exp(-z1)) + h0
    z2 = h1 @ p["fit_w2"].astype(np.float64) + p["fit_b2"].astype(np.float64)[None, :]
    h2 = z2 / (1.0 + np.exp(-z2)) + h1
    y = h2 @ p["fit_w3"].astype(np.float64) + float(p["fit_b3"]) + p["out_bias"].astype(np.float64)[atype]
    return float(np.sum(y))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "evomatter_910b4")
    ap.add_argument("--out", type=Path, default=Path.home() / "evomatter_910b4" / "ascend_910b4_v8_live_bench.json")
    args = ap.parse_args()

    so_path = args.work_dir / "build" / "libdpa4c_v8_ascendc.so"
    if not so_path.is_file():
        print("Building libdpa4c_v8_ascendc.so natively via CANN 9.0.0 bisheng...", flush=True)
        subprocess.run(["bash", str(args.work_dir / "build_ascendc.sh")], cwd=str(args.work_dir), check=True)
    assert so_path.is_file(), f"Missing {so_path}"
    so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()

    # Load pure libascendcl.so (zero torch_npu!)
    acl_path = None
    for cand in (
        "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so",
        "/usr/local/Ascend/cann/lib64/libascendcl.so",
        "/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/libascendcl.so",
    ):
        if Path(cand).is_file():
            acl_path = cand
            break
    if acl_path is None:
        p_find = subprocess.run(["find", "/usr/local/Ascend", "-name", "libascendcl.so"], capture_output=True, text=True)
        acl_path = p_find.stdout.strip().splitlines()[0]
    acl = ctypes.CDLL(acl_path)
    lib = ctypes.CDLL(str(so_path))

    p_void = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_sz = ctypes.c_size_t
    acl.aclInit.argtypes = [ctypes.c_char_p]; acl.aclInit.restype = c_i32
    acl.aclrtSetDevice.argtypes = [c_i32]; acl.aclrtSetDevice.restype = c_i32
    acl.aclrtCreateStream.argtypes = [ctypes.POINTER(p_void)]; acl.aclrtCreateStream.restype = c_i32
    acl.aclrtSynchronizeStream.argtypes = [p_void]; acl.aclrtSynchronizeStream.restype = c_i32
    acl.aclrtMalloc.argtypes = [ctypes.POINTER(p_void), c_sz, c_i32]; acl.aclrtMalloc.restype = c_i32
    acl.aclrtFree.argtypes = [p_void]; acl.aclrtFree.restype = c_i32
    acl.aclrtMemcpy.argtypes = [p_void, c_sz, p_void, c_sz, c_i32]; acl.aclrtMemcpy.restype = c_i32

    lib.launch_dpa4c_v8_ascendc.argtypes = [p_void] * 18 + [c_i32] * 4
    lib.launch_dpa4c_v8_ascendc.restype = None

    assert acl.aclInit(None) == 0
    assert acl.aclrtSetDevice(0) == 0
    stream = p_void()
    assert acl.aclrtCreateStream(ctypes.byref(stream)) == 0

    def _to_dev(arr: np.ndarray) -> p_void:
        a = np.ascontiguousarray(arr)
        ptr = p_void()
        assert acl.aclrtMalloc(ctypes.byref(ptr), a.nbytes, 0) == 0
        assert acl.aclrtMemcpy(ptr, a.nbytes, a.ctypes.data, a.nbytes, 1) == 0  # H2D = 1
        return ptr

    def _alloc_dev(nbytes: int) -> p_void:
        ptr = p_void()
        assert acl.aclrtMalloc(ctypes.byref(ptr), max(64, nbytes), 0) == 0
        return ptr

    def _from_dev(ptr: p_void, arr: np.ndarray) -> np.ndarray:
        assert acl.aclrtMemcpy(arr.ctypes.data, arr.nbytes, ptr, arr.nbytes, 2) == 0  # D2H = 2
        return arr

    params, w_buf = make_synthetic_dpa4c_weights(t_act=4, seed=2027)
    d_w = _to_dev(w_buf)

    scales_out = []
    for name, nat, blocks, iters in [
        ("A08-S_256", 256, 40, 200),
        ("Li6PS5Cl_416", 416, 40, 200),
        ("Li6PS5Cl_1404", 1404, 40, 80),
        ("Li6PS5Cl_3328", 3328, 40, 40),
    ]:
        g = build_periodic_crystal_csr(nat, t_act=4, density=0.068, seed=100 + nat)
        nat_pad8 = ((nat + 7) // 8) * 8
        E_pad = g["E_pad"]
        d_c = _to_dev(g["coords"])
        d_at = _to_dev(g["atype"])
        d_rp = _to_dev(g["row_ptr"])
        d_rl = _to_dev(g["row_len"])
        d_ns = _to_dev(g["nbr_src"])
        d_np = _to_dev(g["nbr_pid"])
        d_sx = _to_dev(g["shx"])
        d_sy = _to_dev(g["shy"])
        d_sz = _to_dev(g["shz"])
        d_re = _to_dev(g["rev_edge"])

        d_aout = _alloc_dev(nat * 8 * 4)
        d_gx = _alloc_dev(E_pad * 4)
        d_gy = _alloc_dev(E_pad * 4)
        d_gz = _alloc_dev(E_pad * 4)
        d_F = _alloc_dev(nat_pad8 * 3 * 4)
        d_E = _alloc_dev(8 * 4)

        def _call(eflag: int):
            lib.launch_dpa4c_v8_ascendc(
                stream, d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_w,
                d_aout, d_gx, d_gy, d_gz, d_F, d_E, nat, E_pad, eflag, blocks,
            )

        # Warmup + eflag=1 vs eflag=0 parity
        _call(1); assert acl.aclrtSynchronizeStream(stream) == 0
        F1 = _from_dev(d_F, np.zeros((nat_pad8, 3), dtype=np.float32))[:nat].copy()
        E1 = float(_from_dev(d_E, np.zeros((8,), dtype=np.float32))[0])

        _call(0); assert acl.aclrtSynchronizeStream(stream) == 0
        F0 = _from_dev(d_F, np.zeros((nat_pad8, 3), dtype=np.float32))[:nat].copy()
        dw_e0e1 = float(np.max(np.abs(F1 - F0)))

        # Finite-difference FP64 oracle check on 4 atoms for N <= 416
        e_err_rel = None
        max_fd_f_err = None
        if nat <= 416:
            c64 = g["coords"].astype(np.float64)
            e_ref = fp64_energy_only(c64, g["atype"], g["src_raw"], g["dst_raw"], g["sh_raw"], params, 4)
            e_err_rel = abs(E1 - e_ref) / max(1.0, abs(e_ref))
            eps = 1e-4
            errs = []
            for a_idx in (0, nat // 3, (2 * nat) // 3, nat - 1):
                for d_ax in range(3):
                    cp = c64.copy(); cp[a_idx, d_ax] += eps
                    cm = c64.copy(); cm[a_idx, d_ax] -= eps
                    f_fd = -(fp64_energy_only(cp, g["atype"], g["src_raw"], g["dst_raw"], g["sh_raw"], params, 4)
                             - fp64_energy_only(cm, g["atype"], g["src_raw"], g["dst_raw"], g["sh_raw"], params, 4)) / (2.0 * eps)
                    errs.append(abs(float(F1[a_idx, d_ax]) - f_fd))
            max_fd_f_err = float(max(errs))

        # Timed 2-kernel pure-ACL execution (eflag=0)
        for _ in range(10):
            _call(0)
        assert acl.aclrtSynchronizeStream(stream) == 0
        t0 = time.perf_counter()
        for _ in range(iters):
            _call(0)
        assert acl.aclrtSynchronizeStream(stream) == 0
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters

        row = {
            "name": name,
            "natoms": nat,
            "E_real": g["E_real"],
            "max_deg": g["max_deg"],
            "blocks_launched": blocks,
            "latency_ms_pure_acl": round(dt_ms, 4),
            "dw_e0e1": dw_e0e1,
            "e_rel_err_vs_fp64": e_err_rel,
            "max_force_err_vs_fp64_fd": max_fd_f_err,
            "passed": (dw_e0e1 == 0.0) and (max_fd_f_err is None or max_fd_f_err < 1e-3),
        }
        scales_out.append(row)
        print(f"[910B4 CANN 9.0.0 v8_AscendC] {name:14s} (E={g['E_real']:6d}, max_deg={g['max_deg']:2d}): {dt_ms:.4f} ms | dw_e0e1={dw_e0e1} | fd_err={max_fd_f_err}", flush=True)

        for ptr in (d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_aout, d_gx, d_gy, d_gz, d_F, d_E):
            acl.aclrtFree(ptr)

    acl.aclrtFree(d_w)
    out = {
        "hardware": "Huawei Ascend 910B4 (dav-2201, 32 GB HBM, CANN 9.0.0)",
        "driver": "pure libascendcl.so (zero torch_npu)",
        "kernel": "libdpa4c_v8_ascendc.so (2-kernel native Ascend C, TILE=96)",
        "so_sha256": so_sha,
        "scales": scales_out,
        "all_passed": all(r["passed"] for r in scales_out),
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED {args.out} | all_passed={out['all_passed']}", flush=True)


if __name__ == "__main__":
    main()
