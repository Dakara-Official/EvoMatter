"""Live Pure-ACL 7-Material-Class Zero-Recompile Generalization + Beyond-Lithium Sodium-Ion & Halide
1,000-Step Velocity-Verlet NVE MD on Huawei Ascend 910B4 (CANN 9.0.0, ZERO torch / ZERO torch_npu!).

Drives our single compiled 2-kernel `libdpa4c_v8_ascendc.so` binary (`dav-2201`, `TILE=96`, supports
up to `T_act=8`, `P=64` pairs) directly via `libascendcl.so` across ALL 7 EvoMatter Material Classes
(adding Class #7 Trigonal Halide Catholyte `Li3YCl6`, 360 atoms, T_act=3) AND executes live
1,000-step (1.0 ps, dt=1.0 fs) symplectic Velocity-Verlet NVE MD directly on domestic Huawei Ascend
910B4 for THREE frontier beyond-argyrodite chemistries:
  1. Beyond-Lithium 5-Element Sodium-Ion `NASICON Na3Zr2Si2PO12` (480 atoms, T_act=5!)
  2. Cubic Sulfide Sodium-Ion `Na2.5PS3.5Cl0.5` (405 atoms, I-43m, T_act=4)
  3. Trigonal Halide Catholyte `Li3YCl6` (360 atoms, P-3m1, T_act=3)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from run_ascend_910b4_v8_live_bench import fp64_energy_only, make_synthetic_dpa4c_weights
from run_ascend_910b4_v8_6class_generalization import _build_ortho_csr, _make_crystal_geometries

KB_EV_PER_K = 8.617333262e-5
FORCE_TO_ACCEL = 0.009648533212331001
AMU_A2_FS2_TO_EV = 1.0 / FORCE_TO_ACCEL


def _make_li3ycl6_spec() -> Dict:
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
                            seen_cl.add(k); cl_pos.append(r % L)
                for oct_list, yset in ((oct_z0, {(0, 0)}), (oct_z5, {(1, 2), (2, 1)})):
                    for idx_ij, f in enumerate(oct_list):
                        ii, jj = divmod(idx_ij, 3)
                        r = (f[0] + ih) * a1 + (f[1] + jh) * a2 + (f[2] + kh) * a3
                        if -1e-5 <= r[0] < L[0] - 1e-5 and -1e-5 <= r[1] < L[1] - 1e-5 and -1e-5 <= r[2] < L[2] - 1e-5:
                            k = tuple(np.round((r % L) * 100).astype(int))
                            if k not in seen_oct:
                                seen_oct.add(k); oct_pos.append(r % L); oct_y.append((ii, jj) in yset)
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
    }


def _masses_for(class_id: str, at: np.ndarray) -> np.ndarray:
    if class_id == "Class_5_NASICON_Na":
        mp = [22.99, 91.224, 28.085, 30.974, 15.999]
    elif class_id == "Class_6_Na3PS4_Cl_Na":
        mp = [22.99, 30.974, 32.06, 35.45]
    elif class_id == "Class_7_Halide_Li3YCl6":
        mp = [6.941, 88.906, 35.45]
    else:
        mp = [28.0] * 8
    return np.array([mp[int(t)] for t in at], dtype=np.float64)


def _build_ortho_csr_skin(coords_f32: np.ndarray, atype: np.ndarray, L: np.ndarray, t_act: int, r_skin: float = 6.6) -> Dict[str, np.ndarray]:
    nat = coords_f32.shape[0]
    c64 = coords_f32.astype(np.float64)
    diff = c64[None, :, :] - c64[:, None, :]
    sh = -np.rint(diff / L[None, None, :]) * L[None, None, :]
    vec = diff + sh
    r2 = np.sum(vec * vec, axis=-1)
    ii, jj = np.where((r2 > 1e-8) & (r2 < r_skin * r_skin))
    dst, src, sh_f32 = ii.astype(np.int32), jj.astype(np.int32), sh[ii, jj].astype(np.float32)
    E = len(src)
    order = np.argsort(dst, kind="stable")
    src_s, dst_s, sh_s = src[order], dst[order], sh_f32[order]
    counts = np.bincount(dst_s, minlength=nat).astype(np.int32)
    p_counts = ((counts + 7) // 8) * 8
    row_ptr = np.zeros((nat,), dtype=np.int32)
    if nat > 1:
        row_ptr[1:] = np.cumsum(p_counts[:-1], dtype=np.int32)
    E_pad = max(8, ((int(np.sum(p_counts)) + 7) // 8) * 8)
    r_st = np.zeros((nat,), dtype=np.int64)
    if nat > 1:
        r_st[1:] = np.cumsum(counts[:-1], dtype=np.int64)
    pos = row_ptr[dst_s].astype(np.int64) + (np.arange(E, dtype=np.int64) - r_st[dst_s])
    nbr_src = np.zeros((E_pad,), dtype=np.int32)
    nbr_pid = np.zeros((E_pad,), dtype=np.int32)
    shx, shy, shz = np.zeros((E_pad,), dtype=np.float32), np.zeros((E_pad,), dtype=np.float32), np.zeros((E_pad,), dtype=np.float32)
    nbr_src[pos] = src_s
    nbr_pid[pos] = (atype[dst_s] * t_act + atype[src_s]).astype(np.int32)
    shx[pos], shy[pos], shz[pos] = sh_s[:, 0], sh_s[:, 1], sh_s[:, 2]
    qsh = np.rint(sh_s * 10.0).astype(np.int64)
    rev_edge = np.zeros((E_pad,), dtype=np.int32)
    bias = np.int64(2048)
    d64, s64 = dst_s.astype(np.int64), src_s.astype(np.int64)
    fk = (d64 << 50) | (s64 << 36) | ((qsh[:, 0] + bias) << 24) | ((qsh[:, 1] + bias) << 12) | (qsh[:, 2] + bias)
    rk = (s64 << 50) | (d64 << 36) | ((-qsh[:, 0] + bias) << 24) | ((-qsh[:, 1] + bias) << 12) | (-qsh[:, 2] + bias)
    ok = np.argsort(fk)
    rev_edge[pos] = pos[ok[np.searchsorted(fk[ok], rk)]].astype(np.int32)
    return {
        "row_ptr": row_ptr, "row_len": counts, "nbr_src": nbr_src, "nbr_pid": nbr_pid,
        "shx": shx, "shy": shy, "shz": shz, "rev_edge": rev_edge,
        "E_real": E, "E_pad": E_pad, "max_deg": int(counts.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "evomatter_910b4")
    ap.add_argument("--out", type=Path, default=Path.home() / "evomatter_910b4" / "ascend_910b4_v8_7class_and_na_nve.json")
    ap.add_argument("--nve-steps", type=int, default=1000)
    args = ap.parse_args()

    so_path = args.work_dir / "build" / "libdpa4c_v8_ascendc.so"
    so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    acl_path = None
    for cand in (
        "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so",
        "/usr/local/Ascend/cann/lib64/libascendcl.so",
    ):
        if Path(cand).is_file():
            acl_path = cand; break
    if acl_path is None:
        p_find = subprocess.run(["find", "/usr/local/Ascend", "-name", "libascendcl.so"], capture_output=True, text=True)
        acl_path = p_find.stdout.strip().splitlines()[0]

    acl = ctypes.CDLL(acl_path)
    lib = ctypes.CDLL(str(so_path))
    p_void, c_i32, c_sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t
    acl.aclInit.argtypes = [ctypes.c_char_p]; acl.aclInit.restype = c_i32
    acl.aclrtSetDevice.argtypes = [c_i32]; acl.aclrtSetDevice.restype = c_i32
    acl.aclrtCreateStream.argtypes = [ctypes.POINTER(p_void)]; acl.aclrtCreateStream.restype = c_i32
    acl.aclrtSynchronizeStream.argtypes = [p_void]; acl.aclrtSynchronizeStream.restype = c_i32
    acl.aclrtMalloc.argtypes = [ctypes.POINTER(p_void), c_sz, c_i32]; acl.aclrtMalloc.restype = c_i32
    acl.aclrtFree.argtypes = [p_void]; acl.aclrtFree.restype = c_i32
    acl.aclrtMemcpy.argtypes = [p_void, c_sz, p_void, c_sz, c_i32]; acl.aclrtMemcpy.restype = c_i32

    lib.launch_dpa4c_v8_ascendc.argtypes = [p_void] * 18 + [c_i32, c_i32, c_i32, c_i32]
    lib.launch_dpa4c_v8_ascendc.restype = None

    assert acl.aclInit(None) == 0
    assert acl.aclrtSetDevice(0) == 0
    stream = p_void()
    assert acl.aclrtCreateStream(ctypes.byref(stream)) == 0

    def _alloc(nbytes: int) -> p_void:
        ptr = p_void()
        assert acl.aclrtMalloc(ctypes.byref(ptr), max(32, nbytes), 0) == 0
        return ptr

    def _h2d(ptr: p_void, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr)
        assert acl.aclrtMemcpy(ptr, a.nbytes, a.ctypes.data, a.nbytes, 1) == 0

    def _d2h(ptr: p_void, arr: np.ndarray) -> np.ndarray:
        assert acl.aclrtMemcpy(arr.ctypes.data, arr.nbytes, ptr, arr.nbytes, 2) == 0
        return arr

    all_specs = _make_crystal_geometries() + [_make_li3ycl6_spec()]

    # 1. Certify Class #7 Halide Catholyte Li3YCl6 (360 atoms, T_act=3) on the EXACT same .so!
    lyc = all_specs[6]
    coords, atype = lyc["geom"]
    nat, t_act = coords.shape[0], lyc["t_act"]
    csr = _build_ortho_csr(coords, atype, np.asarray(lyc["box"]), t_act=t_act)
    p_dict, w_buf = make_synthetic_dpa4c_weights(t_act=t_act, seed=3006)
    nat_pad8 = ((nat + 7) // 8) * 8

    d_w = _alloc(w_buf.nbytes); _h2d(d_w, w_buf)
    d_c = _alloc(coords.nbytes); _h2d(d_c, coords)
    d_at = _alloc(atype.nbytes); _h2d(d_at, atype)
    d_rp = _alloc(csr["row_ptr"].nbytes); _h2d(d_rp, csr["row_ptr"])
    d_rl = _alloc(csr["row_len"].nbytes); _h2d(d_rl, csr["row_len"])
    d_ns = _alloc(csr["nbr_src"].nbytes); _h2d(d_ns, csr["nbr_src"])
    d_np = _alloc(csr["nbr_pid"].nbytes); _h2d(d_np, csr["nbr_pid"])
    d_sx = _alloc(csr["shx"].nbytes); _h2d(d_sx, csr["shx"])
    d_sy = _alloc(csr["shy"].nbytes); _h2d(d_sy, csr["shy"])
    d_sz = _alloc(csr["shz"].nbytes); _h2d(d_sz, csr["shz"])
    d_re = _alloc(csr["rev_edge"].nbytes); _h2d(d_re, csr["rev_edge"])
    d_ao = _alloc(nat * 8 * 4)
    d_gx, d_gy, d_gz = _alloc(csr["E_pad"] * 4), _alloc(csr["E_pad"] * 4), _alloc(csr["E_pad"] * 4)
    d_F = _alloc(nat_pad8 * 3 * 4)
    d_E = _alloc(8 * 4)
    F_host = np.zeros((nat_pad8, 3), dtype=np.float32)
    E_host = np.zeros((8,), dtype=np.float32)

    def _eval_lyc(c_arr: np.ndarray, eflag: int) -> Tuple[float, np.ndarray]:
        _h2d(d_c, c_arr.astype(np.float32))
        lib.launch_dpa4c_v8_ascendc(
            stream, d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_w,
            d_ao, d_gx, d_gy, d_gz, d_F, d_E, nat, csr["E_pad"], eflag, 40,
        )
        assert acl.aclrtSynchronizeStream(stream) == 0
        _d2h(d_F, F_host)
        epot = float(_d2h(d_E, E_host)[0]) if eflag else 0.0
        return epot, F_host[:nat].copy()

    E1, F1 = _eval_lyc(coords, 1)
    _, F0 = _eval_lyc(coords, 0)
    dw = float(np.max(np.abs(F1 - F0)))
    net_f = float(np.linalg.norm(np.sum(F1.astype(np.float64), axis=0)))
    c64 = coords.astype(np.float64)
    E_fp64 = fp64_energy_only(c64, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
    e_rel = abs(E1 - E_fp64) / max(1e-6, abs(E_fp64))
    eps = 1e-5
    worst_fd = 0.0
    for ai in (0, 60, 120, 220):
        for dim in range(3):
            cp = c64.copy(); cp[ai, dim] += eps
            cm = c64.copy(); cm[ai, dim] -= eps
            ep = fp64_energy_only(cp, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
            em = fp64_energy_only(cm, atype, csr["src_raw"], csr["dst_raw"], csr["sh_raw"], p_dict, t_act)
            worst_fd = max(worst_fd, abs(float(F1[ai, dim]) - (-(ep - em) / (2.0 * eps))))

    for _ in range(10):
        lib.launch_dpa4c_v8_ascendc(stream, d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_w, d_ao, d_gx, d_gy, d_gz, d_F, d_E, nat, csr["E_pad"], 0, 40)
    assert acl.aclrtSynchronizeStream(stream) == 0
    t0 = time.perf_counter()
    for _ in range(40):
        lib.launch_dpa4c_v8_ascendc(stream, d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_w, d_ao, d_gx, d_gy, d_gz, d_F, d_E, nat, csr["E_pad"], 0, 40)
    assert acl.aclrtSynchronizeStream(stream) == 0
    lyc_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    lyc_row = {
        "class_id": lyc["class_id"], "formula": lyc["formula"], "natoms": nat, "t_act": t_act,
        "n_edges": csr["E_real"], "max_deg": csr["max_deg"], "latency_ms_pure_acl": round(lyc_ms, 4),
        "dw_e0e1": dw, "newton3_net_force_norm": round(net_f, 11),
        "fp64_energy_rel_err": round(e_rel, 11), "fp64_fd_max_err_ev_a": round(worst_fd, 11),
        "passed": bool(dw == 0.0 and worst_fd < 1e-6 and e_rel < 1e-5),
    }
    print(f"[Ascend 910B4 Class #7 Li3YCl6] {lyc_ms:.4f} ms | dw={dw} | E_rel={e_rel:.2e} | FD={worst_fd:.2e} | PASS={lyc_row['passed']}", flush=True)
    for ptr in (d_w, d_c, d_at, d_rp, d_rl, d_ns, d_np, d_sx, d_sy, d_sz, d_re, d_ao, d_gx, d_gy, d_gz, d_F, d_E):
        acl.aclrtFree(ptr)

    # 2. Live 1,000-Step Pure-ACL Velocity-Verlet NVE MD on Beyond-Lithium NASICON (T=5), Na2.5PS3.5Cl0.5 (T=4), Halide Li3YCl6 (T=3)!
    nve_results = []
    for sp in (all_specs[4], all_specs[5], all_specs[6]):
        c_init, at = sp["geom"]
        nat, t_act = c_init.shape[0], sp["t_act"]
        L = np.asarray(sp["box"], dtype=np.float64)
        masses = _masses_for(sp["class_id"], at)
        _, w_buf = make_synthetic_dpa4c_weights(t_act=t_act, seed=4000 + nat)
        nat_pad8 = ((nat + 7) // 8) * 8

        coords = c_init.astype(np.float64).copy()
        rng = np.random.default_rng(777 + nat)
        vel = rng.normal(0.0, 1.0, size=(nat, 3)) * np.sqrt(KB_EV_PER_K * 400.0 * FORCE_TO_ACCEL / masses[:, None])
        vel -= np.sum(vel * masses[:, None], axis=0, keepdims=True) / np.sum(masses)

        d_w = _alloc(w_buf.nbytes); _h2d(d_w, w_buf)
        d_c = _alloc(c_init.nbytes)
        d_at = _alloc(at.nbytes); _h2d(d_at, at)
        d_ao = _alloc(nat * 8 * 4)
        d_F = _alloc(nat_pad8 * 3 * 4)
        d_E = _alloc(8 * 4)
        F_h = np.zeros((nat_pad8, 3), dtype=np.float32)
        E_h = np.zeros((8,), dtype=np.float32)

        csr_ptrs = []
        csr_cur = None
        ref_c = coords.copy()
        rebuilds = 0

        def upload_csr():
            nonlocal csr_cur, csr_ptrs, ref_c, rebuilds
            for ptr in csr_ptrs:
                acl.aclrtFree(ptr)
            csr_cur = _build_ortho_csr_skin(coords.astype(np.float32), at, L, t_act)
            ep = csr_cur["E_pad"]
            ptrs = []
            for key in ("row_ptr", "row_len", "nbr_src", "nbr_pid", "shx", "shy", "shz", "rev_edge"):
                p = _alloc(csr_cur[key].nbytes); _h2d(p, csr_cur[key]); ptrs.append(p)
            ptrs.extend([_alloc(ep * 4), _alloc(ep * 4), _alloc(ep * 4)])
            csr_ptrs = ptrs
            ref_c = coords.copy()
            rebuilds += 1

        def eval_fe(eflag: int) -> Tuple[np.ndarray, float]:
            _h2d(d_c, coords.astype(np.float32))
            lib.launch_dpa4c_v8_ascendc(
                stream, d_c, d_at,
                csr_ptrs[0], csr_ptrs[1], csr_ptrs[2], csr_ptrs[3],
                csr_ptrs[4], csr_ptrs[5], csr_ptrs[6], csr_ptrs[7],
                d_w, d_ao, csr_ptrs[8], csr_ptrs[9], csr_ptrs[10],
                d_F, d_E, nat, csr_cur["E_pad"], eflag, 40,
            )
            assert acl.aclrtSynchronizeStream(stream) == 0
            _d2h(d_F, F_h)
            epot = float(_d2h(d_E, E_h)[0]) if eflag else 0.0
            return F_h[:nat].astype(np.float64), epot

        upload_csr()
        F_cur, _ = eval_fe(1)
        F_chk, _ = eval_fe(0)
        dw_nve = float(np.max(np.abs(F_cur - F_chk)))
        energies = []
        t_n0 = time.perf_counter()
        dt = 1.0
        for st in range(1, args.nve_steps + 1):
            vel += 0.5 * dt * (F_cur / masses[:, None]) * FORCE_TO_ACCEL
            coords = (coords + dt * vel) % L[None, :]
            dd = coords - ref_c
            dd -= np.rint(dd / L[None, :]) * L[None, :]
            if float(np.max(np.linalg.norm(dd, axis=-1))) > 0.28:
                upload_csr()
            need_e = (st % 50 == 0)
            F_cur, Ep = eval_fe(1 if need_e else 0)
            vel += 0.5 * dt * (F_cur / masses[:, None]) * FORCE_TO_ACCEL
            if need_e:
                Ek = 0.5 * float(np.sum(masses[:, None] * vel * vel)) * AMU_A2_FS2_TO_EV
                energies.append((st * 0.001, (Ep + Ek) / nat))
        wall_s = time.perf_counter() - t_n0
        ts_e = np.array([x[0] for x in energies])
        et_e = np.array([x[1] for x in energies])
        drift = abs(float(np.polyfit(ts_e, et_e, 1)[0]))
        std_e = float(np.std(et_e))
        passed = bool(dw_nve == 0.0 and drift < 1e-3)
        print(
            f"[Ascend 910B4 1000-step Pure-ACL NVE {sp['formula']:14s} (T={t_act})] "
            f"drift={drift:.3e} eV/at/ps (std={std_e:.2e}), dw={dw_nve}, {wall_s:.2f}s ({wall_s*1000/args.nve_steps:.2f} ms/step), PASS={passed}",
            flush=True,
        )
        nve_results.append({
            "class_id": sp["class_id"], "formula": sp["formula"], "natoms": nat, "t_act": t_act,
            "steps": args.nve_steps, "total_ps": args.nve_steps * 0.001,
            "dw_e0e1": dw_nve, "nve_drift_ev_per_atom_per_ps": drift,
            "total_energy_std_ev_per_atom": std_e, "neighbor_rebuilds": rebuilds,
            "wall_s": round(wall_s, 3), "ms_per_step_e2e": round(wall_s * 1000.0 / args.nve_steps, 3),
            "passed": passed,
        })
        for ptr in csr_ptrs + [d_w, d_c, d_at, d_ao, d_F, d_E]:
            acl.aclrtFree(ptr)

    prev6_p = args.work_dir / "ascend_910b4_v8_6class_generalization.json"
    prev6 = json.loads(prev6_p.read_text(encoding="utf-8"))["classes"] if prev6_p.is_file() else []
    all7 = prev6 + [lyc_row]
    out = {
        "hardware": "Huawei Ascend 910B4 (dav-2201, 32 GB HBM, CANN 9.0.0)",
        "driver": "pure libascendcl.so (zero torch / zero torch_npu)",
        "kernel_binary": "libdpa4c_v8_ascendc.so (2-kernel native Ascend C, TILE=96)",
        "so_sha256": so_sha,
        "recompilations_across_7_classes": 0,
        "all_7_classes": all7,
        "all_7_classes_passed": all(c["passed"] for c in all7) and len(all7) == 7,
        "frontier_1000step_pure_acl_nve_md": nve_results,
        "all_frontier_nve_passed": all(r["passed"] for r in nve_results),
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out} | 7/7 Classes={out['all_7_classes_passed']} | 3/3 Frontier NVE={out['all_frontier_nve_passed']}", flush=True)


if __name__ == "__main__":
    main()
