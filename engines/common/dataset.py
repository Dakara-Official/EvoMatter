"""GPU-resident static dataset and exact 6A multi-image periodic neighbor graph builder.

Because training geometries are completely static across all steps, we load every
train/validation frame ONCE at startup, compute its exact multi-image triclinic
6.0 A neighbor graph, precompute all parameter-independent edge/node geometry
(r, inv_r, u, env, denv_dr, div0, divp), and keep the entire dataset permanently
resident in S5000 HBM (< 400 MB out of 80 GiB).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except ImportError:  # Allow lightweight CPU/CI imports without PyTorch installed
    torch = None  # type: ignore[assignment]

RCUT = 6.0
EPS_R = 1.0e-7
EPS_R2 = EPS_R * EPS_R
V5_COMPACT_MAX_VRAM_BYTES = 24 * 1024 * 1024 * 1024  # 24 GiB dynamic safety cap (auto-fallback above)


def _load_deepmd_system_raw(
    sys_dir: Path,
    model_type_map: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Load one DeepMD system directory (type.raw, optional type_map.raw, set.*/{coord,box,energy,force}.npy).

    If `type_map.raw` is present and `model_type_map` is provided, remaps local system type
    indices to global model type_map indices (matching DeepMD `DeepmdData.map_type`).
    """
    type_raw = np.loadtxt(sys_dir / "type.raw", dtype=np.int64, ndmin=1).reshape(-1)
    type_map_file = sys_dir / "type_map.raw"
    if type_map_file.is_file() and model_type_map is not None:
        sys_tmap = [tok.strip() for tok in type_map_file.read_text(encoding="utf-8").split() if tok.strip()]
        if sys_tmap:
            model_idx = {sym: idx for idx, sym in enumerate(model_type_map)}
            remap = np.empty((len(sys_tmap),), dtype=np.int64)
            for local_i, sym in enumerate(sys_tmap):
                if sym not in model_idx:
                    raise ValueError(
                        f"System {sys_dir} element {sym!r} in type_map.raw not found in model type_map"
                    )
                remap[local_i] = model_idx[sym]
            if int(np.min(type_raw)) < 0 or int(np.max(type_raw)) >= len(sys_tmap):
                raise ValueError(
                    f"System {sys_dir} type.raw index out of range for type_map.raw (len={len(sys_tmap)})"
                )
            type_raw = remap[type_raw]
    elif model_type_map is not None:
        if int(np.min(type_raw)) < 0 or int(np.max(type_raw)) >= len(model_type_map):
            raise ValueError(
                f"System {sys_dir} type.raw index out of range for model type_map (len={len(model_type_map)})"
            )
    nat = int(type_raw.shape[0])
    nopbc = (sys_dir / "nopbc").is_file()

    set_dirs = sorted(p for p in sys_dir.iterdir() if p.is_dir() and p.name.startswith("set."))
    if not set_dirs:
        raise RuntimeError(f"No set.* directories found in {sys_dir}")

    coords_list, boxes_list, energies_list, forces_list, set_sizes = [], [], [], [], []
    for sd in set_dirs:
        c = np.load(sd / "coord.npy").astype(np.float64)
        nf = int(c.shape[0])
        set_sizes.append(nf)
        coords_list.append(c.reshape(nf, nat, 3))
        if not nopbc and (sd / "box.npy").is_file():
            b = np.load(sd / "box.npy").astype(np.float64).reshape(nf, 3, 3)
            boxes_list.append(b)
        else:
            boxes_list.append(None)
        e = np.load(sd / "energy.npy").astype(np.float64).reshape(nf)
        f = np.load(sd / "force.npy").astype(np.float64).reshape(nf, nat, 3)
        energies_list.append(e)
        forces_list.append(f)

    coords = np.concatenate(coords_list, axis=0)
    energies = np.concatenate(energies_list, axis=0)
    forces = np.concatenate(forces_list, axis=0)
    if nopbc or boxes_list[0] is None:
        boxes = None
    else:
        boxes = np.concatenate(boxes_list, axis=0)

    return {
        "sys_dir": str(sys_dir),
        "atype_global": type_raw,
        "coords": coords,       # [nf, nat, 3] f64
        "boxes": boxes,         # [nf, 3, 3] f64 or None
        "energies": energies,   # [nf] f64
        "forces": forces,       # [nf, nat, 3] f64
        "nopbc": nopbc,
        "set_sizes": set_sizes,
    }


def _build_frame_edges_with_shifts_np(
    coord: np.ndarray,
    box: Optional[np.ndarray],
    rcut: float = RCUT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact multi-image triclinic neighbor edges + integer shift vectors in FP64.

    Returns
    -------
    src : [E] int32 (neighbor atom index j)
    dst : [E] int32 (center atom index i)
    vec : [E, 3] float64  ((x_j + shift) - x_i)
    sh_int : [E, 3] int32 periodic image shifts (sx, sy, sz); zeros for nopbc
    """
    nat = int(coord.shape[0])
    rc2 = rcut * rcut

    if box is None:
        diff = coord[None, :, :] - coord[:, None, :]  # [i, j, 3] = x_j - x_i
        r2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(r2, rc2 + 1.0)
        ii, jj = np.nonzero((r2 > 0.0) & (r2 < rc2))
        e_cnt = int(ii.shape[0])
        return (
            jj.astype(np.int32),
            ii.astype(np.int32),
            diff[ii, jj].astype(np.float64),
            np.zeros((e_cnt, 3), dtype=np.int32),
        )

    cell = box.reshape(3, 3)
    inv_cell = np.linalg.inv(cell)
    # Wrap coordinates into [0, 1)^3 fractional box so nrep = ceil((rcut+eps) / h) is mathematically exact
    frac = coord @ inv_cell
    frac = frac - np.floor(frac)
    frac = np.where(frac >= 1.0, 0.0, frac)
    xw = frac @ cell  # [nat, 3]

    vol = abs(float(np.linalg.det(cell)))
    if vol <= 1e-12:
        raise ValueError(f"Degenerate periodic cell volume: {vol}")
    heights = []
    for d in range(3):
        area = float(np.linalg.norm(np.cross(cell[(d + 1) % 3], cell[(d + 2) % 3])))
        heights.append(vol / max(area, 1e-12))
    nrep = [int(math.floor((rcut + 1e-6) / max(h, 1e-6))) + 1 for h in heights]

    # Build all periodic shift vectors
    sx = np.arange(-nrep[0], nrep[0] + 1, dtype=np.int32)
    sy = np.arange(-nrep[1], nrep[1] + 1, dtype=np.int32)
    sz = np.arange(-nrep[2], nrep[2] + 1, dtype=np.int32)
    gx, gy, gz = np.meshgrid(sx, sy, sz, indexing="ij")
    sh_int_all = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1).astype(np.int32)  # [NS, 3]
    shifts = (
        sh_int_all[:, 0:1].astype(np.float64) * cell[0:1, :]
        + sh_int_all[:, 1:2].astype(np.float64) * cell[1:2, :]
        + sh_int_all[:, 2:3].astype(np.float64) * cell[2:3, :]
    )  # [NS, 3]
    is_zero_shift = (sh_int_all[:, 0] == 0) & (sh_int_all[:, 1] == 0) & (sh_int_all[:, 2] == 0)

    # Vectorized over pairs: [nat, nat, 3] base diff = xw[j] - xw[i]
    base_diff = xw[None, :, :] - xw[:, None, :]  # [i, j, 3]
    eye_mask = np.eye(nat, dtype=bool)

    src_parts, dst_parts, vec_parts, sh_parts = [], [], [], []
    # Process shifts in chunks to bound peak RAM even for 144 atoms x 27 shifts or 12 atoms x 441 shifts
    chunk = 64
    ns = int(shifts.shape[0])
    for s0 in range(0, ns, chunk):
        s1 = min(s0 + chunk, ns)
        sh = shifts[s0:s1]  # [C, 3]
        sh_i = sh_int_all[s0:s1]  # [C, 3]
        # d[c, i, j, 3] = base_diff[i, j, 3] + sh[c, 3]
        d = base_diff[None, :, :, :] + sh[:, None, None, :]
        r2 = np.sum(d * d, axis=-1)  # [C, i, j]
        valid = (r2 > 0.0) & (r2 < rc2)
        z_local = is_zero_shift[s0:s1]
        if np.any(z_local):
            valid[z_local] &= ~eye_mask[None, :, :]
        cc, ii, jj = np.nonzero(valid)
        if cc.size > 0:
            dst_parts.append(ii.astype(np.int32))
            src_parts.append(jj.astype(np.int32))
            vec_parts.append(d[cc, ii, jj].astype(np.float64))
            sh_parts.append(sh_i[cc])

    if not dst_parts:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
        )
    return (
        np.concatenate(src_parts, axis=0),
        np.concatenate(dst_parts, axis=0),
        np.concatenate(vec_parts, axis=0),
        np.concatenate(sh_parts, axis=0),
    )


def _build_frame_edges_np(
    coord: np.ndarray,
    box: Optional[np.ndarray],
    rcut: float = RCUT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact multi-image triclinic neighbor edges for one frame in FP64."""
    src, dst, vec64, _ = _build_frame_edges_with_shifts_np(coord, box, rcut)
    return src, dst, vec64


def _build_v5_compact_frame(
    src: np.ndarray,
    dst: np.ndarray,
    sh_int: np.ndarray,
    r: np.ndarray,
    inv_r: np.ndarray,
    u: np.ndarray,
    env: np.ndarray,
    denv_dr: np.ndarray,
    atype_act: np.ndarray,
    t_act: int,
    nat: int,
) -> Optional[Dict[str, np.ndarray]]:
    """Build exact FP32 radius-grouped compact 32B half-edge + 4B signed incidence CSR for one frame.

    Returns None if any packing invariant is violated (triggering clean fallback to legacy layout).
    """
    if nat > 65535 or t_act <= 0 or t_act > 16:
        return None
    e_cnt = int(src.shape[0])
    if e_cnt == 0:
        return {
            "he_geom": np.empty((0, 8), dtype=np.int32),
            "inc_csr": np.empty((0,), dtype=np.int32),
            "grp_r": np.empty((0,), dtype=np.float32),
            "grp_he_ptr": np.zeros((1,), dtype=np.int32),
            "grp_cnt": 0,
            "he_cnt": 0,
            "e_cnt": 0,
        }
    if (e_cnt & 1) != 0:
        return None
    if int(np.max(np.abs(sh_int))) >= 512:
        return None

    sx = sh_int[:, 0]
    sy = sh_int[:, 1]
    sz = sh_int[:, 2]
    lex_pos = (sx > 0) | ((sx == 0) & ((sy > 0) | ((sy == 0) & (sz > 0))))
    is_canon = (dst < src) | ((dst == src) & lex_pos)
    u_cnt = int(np.count_nonzero(is_canon))
    if u_cnt * 2 != e_cnt:
        return None

    # Exact canonical integer pairing key for (i, j, +S) <-> (j, i, -S)
    i_c = np.where(is_canon, dst, src).astype(np.uint64)
    j_c = np.where(is_canon, src, dst).astype(np.uint64)
    sx_c = np.where(is_canon, sx, -sx).astype(np.int64) + 512
    sy_c = np.where(is_canon, sy, -sy).astype(np.int64) + 512
    sz_c = np.where(is_canon, sz, -sz).astype(np.int64) + 512
    key = (
        (i_c << np.uint64(48))
        | (j_c << np.uint64(32))
        | (sx_c.astype(np.uint64) << np.uint64(20))
        | (sy_c.astype(np.uint64) << np.uint64(10))
        | sz_c.astype(np.uint64)
    )

    canon_idx = np.flatnonzero(is_canon)
    r_canon = r[canon_idx]
    uniq_bits, grp_of_canon = np.unique(r_canon.view(np.uint32), return_inverse=True)
    g_cnt = int(uniq_bits.shape[0])
    if g_cnt >= (1 << 24):
        return None
    grp_r = uniq_bits.view(np.float32).copy()

    # Sort canonical half-edges stably by exact FP32 radius group g -> contiguous [grp_he_ptr[g], grp_he_ptr[g+1])
    he_order = np.argsort(grp_of_canon, kind="stable")
    sorted_canon_idx = canon_idx[he_order]
    sorted_grp = grp_of_canon[he_order].astype(np.uint32)
    grp_counts = np.bincount(sorted_grp, minlength=g_cnt).astype(np.int32)
    grp_he_ptr = np.zeros((g_cnt + 1,), dtype=np.int32)
    np.cumsum(grp_counts, out=grp_he_ptr[1:])

    # Map every directed edge e -> (h_local << 1) | sgn_bit via exact binary search on sorted canonical keys
    k_canon = key[sorted_canon_idx]
    k_order = np.argsort(k_canon)
    k_sorted = k_canon[k_order]
    pos = np.searchsorted(k_sorted, key)
    if np.any(pos >= u_cnt) or np.any(k_sorted[pos] != key):
        return None
    h_of_edge = k_order[pos].astype(np.uint32)

    # Bit-exact symmetry self-check: twin radius == canon radius and twin u == -canon u
    ref_e = sorted_canon_idx[h_of_edge]
    if np.any(r.view(np.uint32) != r[ref_e].view(np.uint32)):
        return None
    sgn_f = np.where(is_canon, np.float32(1.0), np.float32(-1.0))[:, None]
    if np.any(np.abs(u - u[ref_e] * sgn_f) > np.float32(1.0e-6)):
        return None

    sgn_bit = (~is_canon).astype(np.uint32)
    inc_u32 = (h_of_edge << np.uint32(1)) | sgn_bit
    inc_csr = inc_u32.view(np.int32).copy()

    # Raw 32-byte int32 bit-exact records (avoids FP32 sNaN quieting for any T<=16 / nat<=65535):
    #   words 0..3: f32 bits {ux, uy, uz, inv_r}
    #   words 4..5: f32 bits {env, denv_dr}
    #   word  6   : u32 (dst_c | (src_c << 16))
    #   word  7   : u32 ((grp_id & 0xFFFFFF) | (ti << 24) | (tj << 28))
    he_geom_u32 = np.empty((u_cnt, 8), dtype=np.uint32)
    he_geom_u32[:, 0:3] = np.ascontiguousarray(u[sorted_canon_idx], dtype=np.float32).view(np.uint32)
    he_geom_u32[:, 3] = np.ascontiguousarray(inv_r[sorted_canon_idx], dtype=np.float32).view(np.uint32)
    he_geom_u32[:, 4] = np.ascontiguousarray(env[sorted_canon_idx], dtype=np.float32).view(np.uint32)
    he_geom_u32[:, 5] = np.ascontiguousarray(denv_dr[sorted_canon_idx], dtype=np.float32).view(np.uint32)
    dst_c = dst[sorted_canon_idx].astype(np.uint32)
    src_c = src[sorted_canon_idx].astype(np.uint32)
    he_geom_u32[:, 6] = (dst_c & np.uint32(0xFFFF)) | (src_c << np.uint32(16))
    ti_u32 = atype_act[dst_c].astype(np.uint32)
    tj_u32 = atype_act[src_c].astype(np.uint32)
    he_geom_u32[:, 7] = (sorted_grp & np.uint32(0x00FFFFFF)) | (ti_u32 << np.uint32(24)) | (tj_u32 << np.uint32(28))

    return {
        "he_geom": he_geom_u32.view(np.int32).copy(),
        "inc_csr": inc_csr,
        "grp_r": grp_r,
        "grp_he_ptr": grp_he_ptr,
        "grp_cnt": g_cnt,
        "he_cnt": u_cnt,
        "e_cnt": e_cnt,
    }



def _compute_static_edge_geom_fp32(
    src: np.ndarray,
    dst: np.ndarray,
    vec64: np.ndarray,
    atype_act: np.ndarray,
    t_act: int,
    nat: int,
    sh_int: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact FP32 CSR-sorted edge & node geometry matching DescrptDPA4C.build_edge_features."""
    if dst.size > 0:
        order = np.argsort(dst, kind="stable")
        src = src[order]
        dst = dst[order]
        vec64 = vec64[order]
        if sh_int is not None:
            sh_int = sh_int[order]
        counts = np.bincount(dst, minlength=nat).astype(np.int32)
    else:
        counts = np.zeros((nat,), dtype=np.int32)
    row_ptr = np.zeros((nat + 1,), dtype=np.int32)
    np.cumsum(counts, out=row_ptr[1:])

    vec32 = vec64.astype(np.float32)
    r2 = np.sum(vec32 * vec32, axis=-1)
    r = np.sqrt(r2 + np.float32(EPS_R2)).astype(np.float32)
    inv_r = (np.float32(1.0) / r).astype(np.float32)
    u = (vec32 * inv_r[:, None]).astype(np.float32)

    u_cut = np.clip((np.float32(RCUT) - r) / np.float32(RCUT), np.float32(0.0), np.float32(1.0))
    x = np.float32(1.0) - u_cut
    u2 = u_cut * u_cut
    u3 = u2 * u_cut
    u4 = u2 * u2
    x2 = x * x
    x4 = x2 * x2
    env = (u4 * (np.float32(1.0) + x * (np.float32(4.0) + x * (np.float32(10.0) + x * (np.float32(20.0) + x * np.float32(35.0)))))).astype(np.float32)
    denv_dr = np.where(
        r < np.float32(RCUT),
        np.float32(-280.0 / RCUT) * u3 * x4,
        np.float32(0.0),
    ).astype(np.float32)

    pid = (atype_act[dst] * t_act + atype_act[src]).astype(np.int32)

    # Node divisors div0, divp (exact FP32 accumulation)
    d0 = np.zeros((nat,), dtype=np.float32)
    dp = np.zeros((nat,), dtype=np.float32)
    if dst.size > 0:
        e2 = env * env
        np.add.at(d0, dst, e2)
        np.add.at(dp, dst, e2 * e2)
    div0 = np.sqrt(d0 + np.float32(0.25)).astype(np.float32)
    divp = np.sqrt(dp + np.float32(0.25)).astype(np.float32)

    out: Dict[str, Any] = {
        "src": src,
        "dst": dst,
        "row_ptr": row_ptr,
        "pid": pid,
        "vec": vec32,
        "r": r,
        "inv_r": inv_r,
        "u": u,
        "env": env,
        "denv_dr": denv_dr,
        "div0": div0,
        "divp": divp,
    }
    if sh_int is not None:
        out["v5"] = _build_v5_compact_frame(
            src, dst, sh_int, r, inv_r, u, env, denv_dr, atype_act, t_act, nat
        )
    return out


@dataclass
class V5CompactPool:
    """Flat, zero-padding exact-FP32 radius-grouped compact 32B half-edge + 4B signed-incidence CSR pool (ABI 2611)."""
    n_frames: int
    total_edges: int
    total_half_edges: int
    total_groups: int
    max_grp_cnt: int
    nbytes: int
    he_geom: torch.Tensor        # [max(1, U_tot), 8] int32 (raw 2 x 16B records, 16B aligned)
    inc_csr: torch.Tensor        # [max(1, E_tot)] int32 (uint32 (h_loc << 1) | sgn_bit)
    grp_r: torch.Tensor          # [max(1, G_tot)] fp32 (exact unique FP32 radii)
    grp_he_ptr: torch.Tensor     # [G_tot + F] int32 (per-frame CSR over half-edges grouped by r)
    frame_meta: torch.Tensor     # [F, 4] int32 ({inc_off, he_off, grp_off, grp_cnt}, 16B aligned)


def _assemble_v5_compact_pool(
    v5_frames: Sequence[Optional[Dict[str, Any]]],
    device: torch.device,
    max_vram_bytes: int,
) -> Optional[V5CompactPool]:
    """Pack per-frame compact dicts into flat GPU tensors if all frames succeeded and fit under VRAM cap."""
    nf = len(v5_frames)
    if nf == 0 or any(vf is None for vf in v5_frames):
        return None
    tot_e = sum(int(vf["e_cnt"]) for vf in v5_frames)  # type: ignore[index]
    tot_u = sum(int(vf["he_cnt"]) for vf in v5_frames)  # type: ignore[index]
    tot_g = sum(int(vf["grp_cnt"]) for vf in v5_frames)  # type: ignore[index]
    max_g = max((int(vf["grp_cnt"]) for vf in v5_frames), default=0)  # type: ignore[index]
    # Guard int32 offsets in TD_V5_FRAME_META (inc_off, he_off, grp_off + nf)
    if tot_e > 2_000_000_000 or tot_u > 1_000_000_000 or (tot_g + nf) > 2_000_000_000:
        return None
    est_bytes = max(1, tot_u) * 32 + max(1, tot_e) * 4 + max(1, tot_g) * 4 + (tot_g + nf) * 4 + nf * 16
    if est_bytes > max_vram_bytes:
        return None

    he_geom_np = np.zeros((max(1, tot_u), 8), dtype=np.int32)
    inc_csr_np = np.zeros((max(1, tot_e),), dtype=np.int32)
    grp_r_np = np.ones((max(1, tot_g),), dtype=np.float32)
    grp_he_ptr_np = np.zeros((tot_g + nf,), dtype=np.int32)
    frame_meta_np = np.zeros((nf, 4), dtype=np.int32)

    inc_cur = 0
    he_cur = 0
    grp_cur = 0
    for f, vf in enumerate(v5_frames):
        assert vf is not None
        ec = int(vf["e_cnt"])
        uc = int(vf["he_cnt"])
        gc = int(vf["grp_cnt"])
        frame_meta_np[f, 0] = inc_cur
        frame_meta_np[f, 1] = he_cur
        frame_meta_np[f, 2] = grp_cur
        frame_meta_np[f, 3] = gc
        if uc > 0:
            he_geom_np[he_cur : he_cur + uc] = vf["he_geom"]
        if ec > 0:
            inc_csr_np[inc_cur : inc_cur + ec] = vf["inc_csr"]
        if gc > 0:
            grp_r_np[grp_cur : grp_cur + gc] = vf["grp_r"]
        grp_he_ptr_np[grp_cur + f : grp_cur + f + gc + 1] = vf["grp_he_ptr"]
        inc_cur += ec
        he_cur += uc
        grp_cur += gc

    return V5CompactPool(
        n_frames=nf,
        total_edges=tot_e,
        total_half_edges=tot_u,
        total_groups=tot_g,
        max_grp_cnt=max_g,
        nbytes=est_bytes,
        he_geom=torch.from_numpy(he_geom_np).to(device=device, dtype=torch.int32).contiguous(),
        inc_csr=torch.from_numpy(inc_csr_np).to(device=device, dtype=torch.int32).contiguous(),
        grp_r=torch.from_numpy(grp_r_np).to(device=device, dtype=torch.float32).contiguous(),
        grp_he_ptr=torch.from_numpy(grp_he_ptr_np).to(device=device, dtype=torch.int32).contiguous(),
        frame_meta=torch.from_numpy(frame_meta_np).to(device=device, dtype=torch.int32).contiguous(),
    )


def _merge_v5_compact_pools(
    pools: Sequence[Optional[V5CompactPool]],
    device: torch.device,
    max_vram_bytes: int,
) -> Optional[V5CompactPool]:
    """Concatenate per-system V5CompactPools into one merged flat GPU pool (zero padding waste)."""
    if not pools or any(p is None for p in pools):
        return None
    valid_pools: List[V5CompactPool] = [p for p in pools if p is not None]
    tot_f = sum(p.n_frames for p in valid_pools)
    tot_e = sum(p.total_edges for p in valid_pools)
    tot_u = sum(p.total_half_edges for p in valid_pools)
    tot_g = sum(p.total_groups for p in valid_pools)
    max_g = max((p.max_grp_cnt for p in valid_pools), default=0)
    if tot_e > 2_000_000_000 or tot_u > 1_000_000_000 or (tot_g + tot_f) > 2_000_000_000:
        return None
    est_bytes = max(1, tot_u) * 32 + max(1, tot_e) * 4 + max(1, tot_g) * 4 + (tot_g + tot_f) * 4 + tot_f * 16
    if est_bytes > max_vram_bytes:
        return None

    he_geom = torch.zeros((max(1, tot_u), 8), dtype=torch.int32, device=device)
    inc_csr = torch.zeros((max(1, tot_e),), dtype=torch.int32, device=device)
    grp_r = torch.ones((max(1, tot_g),), dtype=torch.float32, device=device)
    grp_he_ptr = torch.zeros((tot_g + tot_f,), dtype=torch.int32, device=device)
    frame_meta = torch.zeros((tot_f, 4), dtype=torch.int32, device=device)

    f_cur = 0
    inc_cur = 0
    he_cur = 0
    grp_cur = 0
    for p in valid_pools:
        nf = p.n_frames
        ec = p.total_edges
        uc = p.total_half_edges
        gc = p.total_groups
        if uc > 0:
            he_geom[he_cur : he_cur + uc] = p.he_geom[:uc]
        if ec > 0:
            inc_csr[inc_cur : inc_cur + ec] = p.inc_csr[:ec]
        if gc > 0:
            grp_r[grp_cur : grp_cur + gc] = p.grp_r[:gc]
        grp_he_ptr[grp_cur + f_cur : grp_cur + f_cur + gc + nf] = p.grp_he_ptr[: gc + nf]
        fm = p.frame_meta.clone()
        fm[:, 0] += inc_cur
        fm[:, 1] += he_cur
        fm[:, 2] += grp_cur
        frame_meta[f_cur : f_cur + nf] = fm
        f_cur += nf
        inc_cur += ec
        he_cur += uc
        grp_cur += gc

    return V5CompactPool(
        n_frames=tot_f,
        total_edges=tot_e,
        total_half_edges=tot_u,
        total_groups=tot_g,
        max_grp_cnt=max_g,
        nbytes=est_bytes,
        he_geom=he_geom.contiguous(),
        inc_csr=inc_csr.contiguous(),
        grp_r=grp_r.contiguous(),
        grp_he_ptr=grp_he_ptr.contiguous(),
        frame_meta=frame_meta.contiguous(),
    )


@dataclass
class GPUStaticSystem:
    """One DeepMD system stored permanently in GPU HBM with padded per-frame edge stride E_max."""
    sys_id: int
    sys_dir: str
    nf: int
    nat: int
    e_max: int
    batch_size: int
    set_sizes: Tuple[int, ...]
    atype_global: np.ndarray     # [nat] int64
    atype_act: torch.Tensor      # [nat] int32 (0..T_act-1)
    # Padded static edge pools: [nf, E_max] (CSR sorted by dst)
    src: torch.Tensor            # [nf, E_max] int32
    dst: torch.Tensor            # [nf, E_max] int32
    row_ptr: torch.Tensor        # [nf, nat + 1] int32
    pid: torch.Tensor            # [nf, E_max] int32
    vec: torch.Tensor            # [nf, E_max, 3] fp32
    r: torch.Tensor              # [nf, E_max] fp32
    inv_r: torch.Tensor          # [nf, E_max] fp32
    u: torch.Tensor              # [nf, E_max, 3] fp32
    env: torch.Tensor            # [nf, E_max] fp32 (0.0 for padding edges)
    denv_dr: torch.Tensor        # [nf, E_max] fp32 (0.0 for padding edges)
    e_cnt: torch.Tensor          # [nf] int32 (actual edge count per frame)
    # Node static buffers: [nf, nat]
    div0: torch.Tensor           # [nf, nat] fp32
    divp: torch.Tensor           # [nf, nat] fp32
    # Labels:
    energy: torch.Tensor         # [nf] fp64
    force: torch.Tensor          # [nf, nat, 3] fp32
    force64: torch.Tensor        # [nf, nat, 3] fp64
    # Raw numpy for startup out_bias statistics
    raw_coords: np.ndarray       # [nf, nat, 3] f64
    raw_boxes: Optional[np.ndarray]
    raw_energies: np.ndarray     # [nf] f64
    raw_forces: np.ndarray       # [nf, nat, 3] f64
    # Packed aligned float4{ux, uy, uz, inv_r} for single LSU_LD_B128 geometry loads (ABI 2609)
    u_invr: Optional[torch.Tensor] = None  # [nf, E_max, 4] fp32
    # Compact exact-FP32 radius-grouped half-edge + signed incidence CSR pool (ABI 2611)
    v5_pool: Optional[V5CompactPool] = None

    def __post_init__(self) -> None:
        if self.u_invr is None:
            self.u_invr = torch.cat((self.u, self.inv_r.unsqueeze(-1)), dim=-1).contiguous()


@dataclass
class GPUMergedPaddedPool:
    """Merged GPU pool combining multiple systems (A08 small systems, or A01/G06 for multi-step
    MUSAGraph) into ONE uniform padded layout (N_pad, E_max) with FP64 energy & force labels!"""
    total_frames: int
    n_pad: int
    e_max: int
    batch_size: int
    # Frame-level mapping from (sys_id, local_frame_id) -> global_frame_id
    sys_frame_offsets: List[int]
    # Per-frame tensors:
    atype_act: torch.Tensor      # [F, N_pad] int32
    atom_mask: torch.Tensor      # [F, N_pad] fp32 (1.0 real, 0.0 phantom)
    nat_true: torch.Tensor       # [F] fp32 (true atom count for exact EnergyLoss scaling!)
    src: torch.Tensor            # [F, E_max] int32
    dst: torch.Tensor            # [F, E_max] int32
    row_ptr: torch.Tensor        # [F, N_pad + 1] int32
    pid: torch.Tensor            # [F, E_max] int32
    r: torch.Tensor              # [F, E_max] fp32
    inv_r: torch.Tensor          # [F, E_max] fp32
    u: torch.Tensor              # [F, E_max, 3] fp32
    env: torch.Tensor            # [F, E_max] fp32
    denv_dr: torch.Tensor        # [F, E_max] fp32
    div0: torch.Tensor           # [F, N_pad] fp32
    divp: torch.Tensor           # [F, N_pad] fp32
    energy: torch.Tensor         # [F] fp64
    force: torch.Tensor          # [F, N_pad, 3] fp64
    # Packed aligned float4{ux, uy, uz, inv_r} for single LSU_LD_B128 geometry loads (ABI 2609)
    u_invr: Optional[torch.Tensor] = None  # [F, E_max, 4] fp32
    # Compact exact-FP32 radius-grouped half-edge + signed incidence CSR pool (ABI 2611)
    v5_pool: Optional[V5CompactPool] = None

    def __post_init__(self) -> None:
        if self.u_invr is None:
            self.u_invr = torch.cat((self.u, self.inv_r.unsqueeze(-1)), dim=-1).contiguous()


def resolve_batch_size(batch_spec: Union[int, str, None], nat: int) -> int:
    """Resolve DeepMD batch_size specification (1..8, 'auto', or None -> 'auto')."""
    if batch_spec is None or batch_spec == "auto":
        return max(1, int(math.ceil(32.0 / max(nat, 1))))
    if isinstance(batch_spec, int) and not isinstance(batch_spec, bool) and batch_spec >= 1:
        return int(batch_spec)
    raise ValueError(f"Unsupported batch_size specification: {batch_spec!r}")


def _system_nbatches_deepmd(sys_obj: GPUStaticSystem) -> int:
    """Exact DeepMD `DeepmdData.get_nsamples()` batch count: sum(max(1, n_set // bs))."""
    bs = max(1, int(sys_obj.batch_size))
    return sum(max(1, int(n_set) // bs) for n_set in sys_obj.set_sizes)


def resolve_system_probs(
    systems: Sequence[GPUStaticSystem],
    auto_prob: Optional[str] = "prob_sys_size",
    sys_probs: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Exact DeepMD system sampling probabilities (`sys_probs`, `prob_uniform`, `prob_sys_size[;...]`)."""
    n_sys = len(systems)
    if n_sys == 0:
        raise ValueError("Cannot resolve system probabilities for empty system list")

    nb = np.array([_system_nbatches_deepmd(s) for s in systems], dtype=np.float64)

    if sys_probs is not None:
        arr = np.asarray(sys_probs, dtype=np.float64).reshape(-1)
        if arr.size != n_sys:
            raise ValueError(f"sys_probs length ({arr.size}) != number of systems ({n_sys})")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite sys_probs: {sys_probs!r}")
        neg_mask = arr < 0.0
        if np.any(neg_mask):
            pos_sum = float(np.sum(arr[~neg_mask]))
            rem = 1.0 - pos_sum
            if rem <= 0.0:
                raise ValueError(f"sys_probs with negative sentinels has non-positive remainder: {sys_probs!r}")
            w_neg = nb[neg_mask]
            w_sum = float(np.sum(w_neg))
            if w_sum <= 0.0:
                raise ValueError(f"sys_probs negative sentinel weights sum to zero: {sys_probs!r}")
            out = arr.copy()
            out[neg_mask] = rem * (w_neg / w_sum)
            return out / float(np.sum(out))
        arr_sum = float(np.sum(arr))
        if arr_sum <= 0.0:
            raise ValueError(f"Invalid sys_probs (non-positive sum): {sys_probs!r}")
        return arr / arr_sum

    spec = "prob_sys_size" if not auto_prob else str(auto_prob).strip()
    if spec == "prob_uniform":
        return np.full((n_sys,), 1.0 / float(n_sys), dtype=np.float64)

    if spec == "prob_sys_size":
        return nb / float(np.sum(nb))

    # Piecewise DeepMD v3.2.0 format: "prob_sys_size;s0:e0:p0;s1:e1:p1;..." or "prob_uniform;..."
    if ";" in spec:
        parts = [p.strip() for p in spec.split(";") if p.strip()]
        if len(parts) < 2:
            raise ValueError(f"Invalid piecewise auto_prob specification: {spec!r}")
        mode = parts[0]
        if mode not in ("prob_sys_size", "prob_uniform"):
            raise ValueError(f"Unsupported auto_prob mode: {spec!r}")
        probs = np.zeros((n_sys,), dtype=np.float64)
        for seg in parts[1:]:
            toks = seg.split(":")
            if len(toks) != 3:
                raise ValueError(f"Invalid auto_prob segment {seg!r} in {spec!r}")
            s_lo, s_hi, p_val = int(toks[0]), int(toks[1]), float(toks[2])
            if not math.isfinite(p_val) or p_val < 0.0:
                raise ValueError(f"Invalid probability {p_val!r} in auto_prob segment {seg!r}")
            if s_lo < 0 or s_hi > n_sys or s_lo >= s_hi:
                raise ValueError(f"Out-of-range auto_prob segment {seg!r} for n_sys={n_sys}")
            if mode == "prob_uniform":
                w = np.ones((s_hi - s_lo,), dtype=np.float64)
            else:
                w = nb[s_lo:s_hi]
            w_sum = float(np.sum(w))
            if w_sum > 0.0:
                probs[s_lo:s_hi] = p_val * (w / w_sum)
        p_sum = float(np.sum(probs))
        if not math.isfinite(p_sum) or p_sum <= 0.0:
            raise ValueError(f"auto_prob produced non-positive total probability: {spec!r}")
        return probs / p_sum

    raise ValueError(f"Unsupported auto_prob specification: {spec!r}")


class GPUStaticDataset:
    """Full train + validation dataset permanently resident in GPU HBM."""

    def __init__(
        self,
        train_sys_dirs: Sequence[str],
        val_sys_dirs: Sequence[str],
        batch_size_trn: Union[int, str, None],
        batch_size_val: Union[int, str, None],
        device: torch.device,
        rcut: float = RCUT,
        model_type_map: Optional[Sequence[str]] = None,
        auto_prob_trn: Optional[str] = "prob_sys_size",
        sys_probs_trn: Optional[Sequence[float]] = None,
        auto_prob_val: Optional[str] = "prob_sys_size",
        sys_probs_val: Optional[Sequence[float]] = None,
        force_merged_pool: bool = False,
    ) -> None:
        self.device = device
        self.rcut = float(rcut)
        v5_cap_env = (os.environ.get("DPA_TRAIN_V5_MAX_VRAM_BYTES") or "").strip()
        self._v5_max_vram_bytes = int(v5_cap_env) if v5_cap_env.isdigit() else V5_COMPACT_MAX_VRAM_BYTES
        self._v5_vram_used = 0
        self._build_v5_compact = (os.environ.get("DPA_TRAIN_V5_COMPACT") or "1").strip().lower() not in (
            "0", "false", "no", "off"
        )

        raw_trn = [_load_deepmd_system_raw(Path(d), model_type_map=model_type_map) for d in train_sys_dirs]
        raw_val = [_load_deepmd_system_raw(Path(d), model_type_map=model_type_map) for d in val_sys_dirs]

        # Collect sorted unique global atom types across all train & val systems
        unique_set = set()
        for r in raw_trn + raw_val:
            for t in np.unique(r["atype_global"]):
                unique_set.add(int(t))
        self.unique_type_ids: Tuple[int, ...] = tuple(sorted(unique_set))
        self.t_act = len(self.unique_type_ids)
        self.global_to_act: Dict[int, int] = {gid: i for i, gid in enumerate(self.unique_type_ids)}

        self.train_systems: List[GPUStaticSystem] = [
            self._build_gpu_system(idx, r, batch_size_trn) for idx, r in enumerate(raw_trn)
        ]
        self.val_systems: List[GPUStaticSystem] = [
            self._build_gpu_system(idx, r, batch_size_val) for idx, r in enumerate(raw_val)
        ]

        # Exact DeepMD auto_prob / sys_probs resolution
        self.trn_sys_probs = resolve_system_probs(
            self.train_systems, auto_prob=auto_prob_trn, sys_probs=sys_probs_trn
        )
        self.val_sys_probs = resolve_system_probs(
            self.val_systems, auto_prob=auto_prob_val, sys_probs=sys_probs_val
        )

        # Optional merged padded pool:
        #  - Always built for many tiny systems (A08: >4 systems, all nat<=16, bs==1),
        #  - Also built when `force_merged_pool=True` (e.g. Phase C multi-step MUSAGraph on A01/G06)
        #    provided len(train_systems) > 1 and all training systems share the same batch_size!
        self.merged_trn_pool: Optional[GPUMergedPaddedPool] = None
        all_same_bs = (
            len(self.train_systems) > 1
            and all(s.batch_size == self.train_systems[0].batch_size for s in self.train_systems)
        )
        is_tiny_multi = (
            len(self.train_systems) > 1
            and all_same_bs
            and all(s.nat <= 32 for s in self.train_systems)
        )
        if is_tiny_multi or (force_merged_pool and all_same_bs):
            self.merged_trn_pool = self._build_merged_pool(self.train_systems)

    def _build_gpu_system(
        self,
        sys_id: int,
        raw: Dict[str, np.ndarray],
        batch_spec: Union[int, str, None],
    ) -> GPUStaticSystem:
        coords = raw["coords"]
        boxes = raw["boxes"]
        energies = raw["energies"]
        forces = raw["forces"]
        atype_global = raw["atype_global"]
        nf = int(coords.shape[0])
        nat = int(atype_global.shape[0])
        atype_act_np = np.array([self.global_to_act[int(t)] for t in atype_global], dtype=np.int32)
        bs = resolve_batch_size(batch_spec, nat)

        per_frame = []
        v5_frames: List[Optional[Dict[str, Any]]] = []
        e_counts = np.zeros((nf,), dtype=np.int32)
        want_v5 = self._build_v5_compact and (self._v5_vram_used < self._v5_max_vram_bytes)
        for f in range(nf):
            box_f = None if boxes is None else boxes[f]
            src, dst, vec64, sh_int = _build_frame_edges_with_shifts_np(coords[f], box_f, self.rcut)
            geom = _compute_static_edge_geom_fp32(
                src, dst, vec64, atype_act_np, self.t_act, nat, sh_int=(sh_int if want_v5 else None)
            )
            per_frame.append(geom)
            if want_v5:
                v5_frames.append(geom.get("v5"))
            e_counts[f] = int(src.shape[0])

        # Pad E_max to multiple of 64 (at least 64) for clean coalesced Triton tiles
        raw_e_max = int(np.max(e_counts)) if nf > 0 else 0
        e_max = max(64, ((raw_e_max + 63) // 64) * 64)

        src_arr = np.zeros((nf, e_max), dtype=np.int32)
        dst_arr = np.zeros((nf, e_max), dtype=np.int32)
        row_ptr_arr = np.zeros((nf, nat + 1), dtype=np.int32)
        pid_arr = np.zeros((nf, e_max), dtype=np.int32)
        vec_arr = np.zeros((nf, e_max, 3), dtype=np.float32)
        r_arr = np.ones((nf, e_max), dtype=np.float32)
        inv_r_arr = np.ones((nf, e_max), dtype=np.float32)
        u_arr = np.zeros((nf, e_max, 3), dtype=np.float32)
        u_invr_arr = np.zeros((nf, e_max, 4), dtype=np.float32)
        u_invr_arr[..., 3] = 1.0
        env_arr = np.zeros((nf, e_max), dtype=np.float32)
        denv_arr = np.zeros((nf, e_max), dtype=np.float32)
        div0_arr = np.empty((nf, nat), dtype=np.float32)
        divp_arr = np.empty((nf, nat), dtype=np.float32)

        for f, g in enumerate(per_frame):
            ec = int(e_counts[f])
            row_ptr_arr[f] = g["row_ptr"]
            if ec > 0:
                src_arr[f, :ec] = g["src"]
                dst_arr[f, :ec] = g["dst"]
                pid_arr[f, :ec] = g["pid"]
                vec_arr[f, :ec] = g["vec"]
                r_arr[f, :ec] = g["r"]
                inv_r_arr[f, :ec] = g["inv_r"]
                u_arr[f, :ec] = g["u"]
                u_invr_arr[f, :ec, :3] = g["u"]
                u_invr_arr[f, :ec, 3] = g["inv_r"]
                env_arr[f, :ec] = g["env"]
                denv_arr[f, :ec] = g["denv_dr"]
            div0_arr[f] = g["div0"]
            divp_arr[f] = g["divp"]

        dev = self.device
        v5_pool: Optional[V5CompactPool] = None
        if want_v5:
            rem_bytes = max(0, self._v5_max_vram_bytes - self._v5_vram_used)
            v5_pool = _assemble_v5_compact_pool(v5_frames, dev, rem_bytes)
            if v5_pool is not None:
                self._v5_vram_used += v5_pool.nbytes
        return GPUStaticSystem(
            sys_id=sys_id,
            sys_dir=raw["sys_dir"],
            nf=nf,
            nat=nat,
            e_max=e_max,
            batch_size=bs,
            set_sizes=tuple(int(x) for x in raw["set_sizes"]),
            atype_global=atype_global,
            atype_act=torch.from_numpy(atype_act_np).to(dev).contiguous(),
            src=torch.from_numpy(src_arr).to(dev).contiguous(),
            dst=torch.from_numpy(dst_arr).to(dev).contiguous(),
            row_ptr=torch.from_numpy(row_ptr_arr).to(dev).contiguous(),
            pid=torch.from_numpy(pid_arr).to(dev).contiguous(),
            vec=torch.from_numpy(vec_arr).to(dev).contiguous(),
            r=torch.from_numpy(r_arr).to(dev).contiguous(),
            inv_r=torch.from_numpy(inv_r_arr).to(dev).contiguous(),
            u=torch.from_numpy(u_arr).to(dev).contiguous(),
            env=torch.from_numpy(env_arr).to(dev).contiguous(),
            denv_dr=torch.from_numpy(denv_arr).to(dev).contiguous(),
            e_cnt=torch.from_numpy(e_counts).to(dev).contiguous(),
            div0=torch.from_numpy(div0_arr).to(dev).contiguous(),
            divp=torch.from_numpy(divp_arr).to(dev).contiguous(),
            energy=torch.from_numpy(energies).to(dev, dtype=torch.float64).contiguous(),
            force=torch.from_numpy(forces.astype(np.float32)).to(dev).contiguous(),
            force64=torch.from_numpy(forces).to(dev, dtype=torch.float64).contiguous(),
            raw_coords=coords,
            raw_boxes=boxes,
            raw_energies=energies,
            raw_forces=forces,
            u_invr=torch.from_numpy(u_invr_arr).to(dev).contiguous(),
            v5_pool=v5_pool,
        )

    def _build_merged_pool(self, systems: Sequence[GPUStaticSystem]) -> GPUMergedPaddedPool:
        if not systems:
            raise ValueError("_build_merged_pool requires at least one training system")
        bs0 = int(systems[0].batch_size)
        if not all(int(s.batch_size) == bs0 for s in systems):
            raise ValueError(
                f"_build_merged_pool requires homogeneous batch_size across systems, got {[s.batch_size for s in systems]}"
            )
        dev = self.device
        total_f = sum(s.nf for s in systems)
        n_pad = max(s.nat for s in systems)
        e_max = max(s.e_max for s in systems)

        atype_act = torch.zeros((total_f, n_pad), dtype=torch.int32, device=dev)
        atom_mask = torch.zeros((total_f, n_pad), dtype=torch.float32, device=dev)
        nat_true = torch.zeros((total_f,), dtype=torch.float32, device=dev)
        src = torch.zeros((total_f, e_max), dtype=torch.int32, device=dev)
        dst = torch.zeros((total_f, e_max), dtype=torch.int32, device=dev)
        row_ptr = torch.zeros((total_f, n_pad + 1), dtype=torch.int32, device=dev)
        pid = torch.zeros((total_f, e_max), dtype=torch.int32, device=dev)
        r = torch.ones((total_f, e_max), dtype=torch.float32, device=dev)
        inv_r = torch.ones((total_f, e_max), dtype=torch.float32, device=dev)
        u = torch.zeros((total_f, e_max, 3), dtype=torch.float32, device=dev)
        u_invr = torch.zeros((total_f, e_max, 4), dtype=torch.float32, device=dev)
        u_invr[..., 3] = 1.0
        env = torch.zeros((total_f, e_max), dtype=torch.float32, device=dev)
        denv_dr = torch.zeros((total_f, e_max), dtype=torch.float32, device=dev)
        div0 = torch.full((total_f, n_pad), 0.5, dtype=torch.float32, device=dev)
        divp = torch.full((total_f, n_pad), 0.5, dtype=torch.float32, device=dev)
        energy = torch.zeros((total_f,), dtype=torch.float64, device=dev)
        force = torch.zeros((total_f, n_pad, 3), dtype=torch.float64, device=dev)

        offsets: List[int] = []
        cur = 0
        for s in systems:
            offsets.append(cur)
            nxt = cur + s.nf
            na = s.nat
            em = s.e_max
            atype_act[cur:nxt, :na] = s.atype_act.unsqueeze(0).expand(s.nf, na).contiguous()
            atom_mask[cur:nxt, :na] = 1.0
            nat_true[cur:nxt] = float(na)
            src[cur:nxt, :em] = s.src
            dst[cur:nxt, :em] = s.dst
            row_ptr[cur:nxt, : na + 1] = s.row_ptr
            if na < n_pad:
                row_ptr[cur:nxt, na + 1 :] = s.row_ptr[:, na : na + 1].expand(s.nf, n_pad - na).contiguous()
            pid[cur:nxt, :em] = s.pid
            r[cur:nxt, :em] = s.r
            inv_r[cur:nxt, :em] = s.inv_r
            u[cur:nxt, :em] = s.u
            assert s.u_invr is not None
            u_invr[cur:nxt, :em] = s.u_invr
            env[cur:nxt, :em] = s.env
            denv_dr[cur:nxt, :em] = s.denv_dr
            div0[cur:nxt, :na] = s.div0
            divp[cur:nxt, :na] = s.divp
            energy[cur:nxt] = s.energy
            force[cur:nxt, :na] = s.force64
            cur = nxt

        merged_v5: Optional[V5CompactPool] = None
        if self._build_v5_compact:
            rem_bytes = max(0, self._v5_max_vram_bytes - self._v5_vram_used)
            merged_v5 = _merge_v5_compact_pools([s.v5_pool for s in systems], dev, rem_bytes)
            if merged_v5 is not None:
                self._v5_vram_used += merged_v5.nbytes

        return GPUMergedPaddedPool(
            total_frames=total_f,
            n_pad=n_pad,
            e_max=e_max,
            batch_size=int(systems[0].batch_size),
            sys_frame_offsets=offsets,
            atype_act=atype_act,
            atom_mask=atom_mask,
            nat_true=nat_true,
            src=src,
            dst=dst,
            row_ptr=row_ptr,
            pid=pid,
            r=r,
            inv_r=inv_r,
            u=u,
            env=env,
            denv_dr=denv_dr,
            div0=div0,
            divp=divp,
            energy=energy,
            force=force,
            u_invr=u_invr,
            v5_pool=merged_v5,
        )

    def build_step_schedule(
        self,
        numb_steps: int,
        seed: int,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Pre-generate exact DeepMD-style seeded (sys_id, frame_ids) for all numb_steps.

        Returns
        -------
        sys_ids : [numb_steps] int32
        frame_ids_per_step : list of length numb_steps, each int32 array of shape [bs_s]
        """
        rng = np.random.RandomState(seed & 0xFFFFFFFF)
        n_sys = len(self.train_systems)
        # Per-system epoch permutation cursors (mirrors DeepmdData.get_batch)
        perms = [rng.permutation(s.nf).astype(np.int32) for s in self.train_systems]
        cursors = [0] * n_sys

        sys_ids = rng.choice(n_sys, size=numb_steps, p=self.trn_sys_probs).astype(np.int32)
        frame_ids_list: List[np.ndarray] = []
        for step_i in range(numb_steps):
            sid = int(sys_ids[step_i])
            s = self.train_systems[sid]
            bs = s.batch_size
            nf = s.nf
            if bs >= nf:
                # System smaller than batch_size: draw deterministically with wrap-around
                idx = np.empty((bs,), dtype=np.int32)
                for k in range(bs):
                    if cursors[sid] >= nf:
                        perms[sid] = rng.permutation(nf).astype(np.int32)
                        cursors[sid] = 0
                    idx[k] = perms[sid][cursors[sid]]
                    cursors[sid] += 1
                frame_ids_list.append(idx)
            else:
                if cursors[sid] + bs > nf:
                    perms[sid] = rng.permutation(nf).astype(np.int32)
                    cursors[sid] = 0
                idx = perms[sid][cursors[sid] : cursors[sid] + bs].copy()
                cursors[sid] += bs
                frame_ids_list.append(idx)
        return sys_ids, frame_ids_list
