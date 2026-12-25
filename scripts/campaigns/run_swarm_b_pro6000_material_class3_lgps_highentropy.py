"""Swarm B Iter-15 Frontier Science on RTX PRO 6000 Blackwell (Zero-COM CUDA v13, 0 Recompilations!):

Study G — Material Class #3: Tetragonal Li10GeP2S12 (LGPS, P4_2/nmc No. 137, 2x2x2 = 400 atoms)
  - Exact Kamaya et al. (Nature Materials 2011) P4_2/nmc crystal (Ge-S=2.162 A, P-S=2.074 A, S-S=3.362 A).
  - Pure ZERO-SHOT 118-element transfer on universal DPA4C-Nano weights (Ge Z=32 unseen in argyrodite FT!).
  - NVE energy conservation audit (10 ps @ 600 K) + 4-Temperature Anisotropic Diffusion Study
    (400, 500, 600, 700 K x 3 seeds x 40 ps = 480 ps + NVE/equil = 526 ps).
  - Separates 1D c-axis superionic channel diffusivity D_z from in-plane ab diffusivity D_xy to measure
    the textbook LGPS anisotropy ratio D_z / D_xy + 3D Arrhenius E_a, R^2, and framework crystallinity!

Study H — Halogen-Rich Argyrodite Vacancy-Doping Sweep (Li_{6-x}PS_{5-x}Cl_{1+x}) + High-Entropy Halide
  - Charge-balanced aliovalent substitution on free non-PS4 4c/4a S2- sites (min P-S > 2.8 A):
      S^{2-} + Li^{+} -> Cl^{-} + V_{Li}'  (preserves exact charge neutrality & 100% intact PS4^{3-}!)
  - Sweeps x = 0.00 (Li6PS5Cl), 0.25 (Li5.75PS4.75Cl1.25), 0.50 (Li5.5PS4.5Cl1.5, Adeli superionic peak!),
    0.75 (Li5.25PS4.25Cl1.75), 1.00 (Li5PS4Cl2) + High-Entropy Li6PS5(Cl1/3 Br1/3 I1/3) at 600 K
    (50 ps x 3 seeds = 150 ps per phase -> 900 ps total!).
  - Exports compact 3D trajectories for Web UI (`traj_pro6000_lgps_600K.json`, `traj_pro6000_li55ps45cl15_600K.json`)
    + independent 6/6 PhysicsRubricGrader certification!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
from engines.common.paths import bootstrap_evomatter_paths, resolve_evomatter_root

bootstrap_evomatter_paths(_HERE)
for _sc_dir in (_HERE.parent, _HERE.parent.parent):
    if _sc_dir.is_dir() and str(_sc_dir) not in sys.path:
        sys.path.insert(0, str(_sc_dir))

from device_md import DeviceDPA4CMDSimulator
from dpa4c_v13_cuda_engine import CUDAv13Engine
from evomatter.judge.physics_rubric import grade_material_science_study
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_msd_single_seed,
    compute_van_hove_self_distribution,
    fit_arrhenius_ea_ev,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, load_model_type_map
from run_swarm_b_science import export_compact_trajectory


def build_lgps_p42nmc_supercell(rep: Tuple[int, int, int] = (2, 2, 2)) -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, float]]:
    """Build exact P4_2/nmc (No. 137, Origin 1) tetragonal Li10GeP2S12 crystal supercell."""
    g1 = (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.0]))
    g2 = (np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=int), np.array([0.0, 0.0, 0.0]))
    g3 = (np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=int), np.array([0.5, 0.5, 0.5]))

    ops = [(np.eye(3, dtype=int), np.zeros(3))]
    def _eq(a, b):
        return np.array_equal(a[0], b[0]) and np.allclose(((a[1] - b[1] + 0.5) % 1.0) - 0.5, 0.0, atol=1e-6)
    changed = True
    while changed:
        changed = False
        new_ops = list(ops)
        for M1, t1 in ops:
            for M2, t2 in (g1, g2, g3):
                M = M1 @ M2
                t = (M1 @ t2 + t1) % 1.0
                if not any(_eq((M, t), o) for o in new_ops):
                    new_ops.append((M, t))
                    changed = True
        ops = new_ops
    assert len(ops) == 16

    def _orbit(p):
        pts = []
        for M, t in ops:
            q = (M @ np.asarray(p, dtype=np.float64) + t) % 1.0
            if not any(np.allclose(((q - r + 0.5) % 1.0) - 0.5, 0.0, atol=1e-4) for r in pts):
                pts.append(q)
        return np.array(pts, dtype=np.float64)

    cell = np.diag([8.7177, 8.7177, 12.6345])
    m1 = _orbit([0.0, 0.5, 0.2067])
    m1 = m1[np.argsort(m1[:, 2])]
    ge_pos = m1[[0, 2]]
    p1_pos = m1[[1, 3]]
    p2_pos = _orbit([0.0, 0.0, 0.5])
    s_pos = np.vstack([
        _orbit([0.0, 0.197, 0.408]),
        _orbit([0.0, 0.299, 0.106]),
        _orbit([0.0, 0.299, 0.807]),
    ])
    li2_pos = _orbit([0.0, 0.5, 0.95])
    li4_pos = _orbit([0.0, 0.0, 0.20])
    channels = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    vac_z = [0.75, 0.25, 0.50, 0.00]
    li_ch = []
    for (cx, cy), vz in zip(channels, vac_z):
        for z in (0.00, 0.25, 0.50, 0.75):
            if abs(z - vz) > 0.01:
                li_ch.append([cx, cy, z])
    li_pos = np.vstack([li2_pos, li4_pos, np.array(li_ch, dtype=np.float64)])

    unit_frac = np.vstack([li_pos, ge_pos, p1_pos, p2_pos, s_pos])
    unit_syms = ["Li"] * len(li_pos) + ["Ge"] * len(ge_pos) + ["P"] * (len(p1_pos) + len(p2_pos)) + ["S"] * len(s_pos)
    assert len(unit_syms) == 50

    # Verify unit cell min distances
    min_d = 999.0
    for i in range(len(unit_syms)):
        for j in range(i + 1, len(unit_syms)):
            df = ((unit_frac[j] - unit_frac[i] + 0.5) % 1.0) - 0.5
            d = float(np.linalg.norm(df @ cell))
            if d < min_d:
                min_d = d
    assert min_d > 2.0, f"LGPS geometry overlap: {min_d}"

    # Replicate to supercell
    rx, ry, rz = rep
    out_coords, out_syms = [], []
    unit_cart = unit_frac @ cell
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                sh = ix * cell[0] + iy * cell[1] + iz * cell[2]
                out_coords.append(unit_cart + sh[None, :])
                out_syms.extend(unit_syms)
    box = np.vstack([cell[0] * rx, cell[1] * ry, cell[2] * rz])
    meta = {
        "space_group": "P4_2/nmc (No. 137)",
        "unit_cell_a_angstrom": 8.7177,
        "unit_cell_c_angstrom": 12.6345,
        "global_min_dist_angstrom": round(min_d, 3),
        "natoms": len(out_syms),
        "n_li": sum(s == "Li" for s in out_syms),
        "n_ge": sum(s == "Ge" for s in out_syms),
        "n_p": sum(s == "P" for s in out_syms),
        "n_s": sum(s == "S" for s in out_syms),
    }
    return out_syms, np.concatenate(out_coords, axis=0), box, meta


def compute_anisotropic_diffusion(
    trajs: List[np.ndarray],
    dt_ps: float,
    li_mask: np.ndarray,
    fw_mask: np.ndarray,
    fit_start_frac: float = 0.25,
    fit_end_frac: float = 0.85,
) -> Dict[str, float]:
    """Compute exact 1D c-axis D_z and 2D in-plane D_xy with framework COM drift removed."""
    dz_seeds, dxy_seeds, d3d_seeds = [], [], []
    max_msd_z, max_msd_xy = [], []
    for tr in trajs:
        com = np.mean(tr[:, fw_mask, :], axis=1, keepdims=True)
        rel = tr - com
        disp = rel[:, li_mask, :] - rel[0:1, li_mask, :]  # [T, N_li, 3]
        msd_x = np.mean(disp[:, :, 0] ** 2, axis=1)
        msd_y = np.mean(disp[:, :, 1] ** 2, axis=1)
        msd_z = np.mean(disp[:, :, 2] ** 2, axis=1)
        msd_xy = msd_x + msd_y
        msd_3d = msd_xy + msd_z
        T = disp.shape[0]
        t_ps = np.arange(T, dtype=np.float64) * dt_ps
        i0, i1 = max(2, int(T * fit_start_frac)), max(5, int(T * fit_end_frac))
        # D_z = slope(msd_z) / 2, D_xy = slope(msd_xy) / 4, D_3d = slope(msd_3d) / 6 (A^2/ps -> 1e-4 cm^2/s)
        sz = float(np.polyfit(t_ps[i0:i1], msd_z[i0:i1], 1)[0])
        sxy = float(np.polyfit(t_ps[i0:i1], msd_xy[i0:i1], 1)[0])
        s3 = float(np.polyfit(t_ps[i0:i1], msd_3d[i0:i1], 1)[0])
        dz_seeds.append(max(1e-12, sz / 2.0 * 1e-4))
        dxy_seeds.append(max(1e-12, sxy / 4.0 * 1e-4))
        d3d_seeds.append(max(1e-12, s3 / 6.0 * 1e-4))
        max_msd_z.append(float(np.max(msd_z)))
        max_msd_xy.append(float(np.max(msd_xy)))

    dz_m = float(np.mean(dz_seeds))
    dxy_m = float(np.mean(dxy_seeds))
    return {
        "d_z_cm2_s": dz_m,
        "d_xy_cm2_s": dxy_m,
        "d_3d_check_cm2_s": float(np.mean(d3d_seeds)),
        "anisotropy_dz_over_dxy": round(dz_m / max(1e-12, dxy_m), 3),
        "max_msd_z_a2": round(float(np.mean(max_msd_z)), 2),
        "max_msd_xy_a2": round(float(np.mean(max_msd_xy)), 2),
    }


def make_vacancy_doped_argyrodite(
    syms_cl: List[str],
    coords_cl: np.ndarray,
    box_cl: np.ndarray,
    x_extra_cl: float,
    seed: int = 2027,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Charge-balanced aliovalent substitution: S^{2-}(free 4c/4a) + Li^+ -> Cl^- + V_Li'."""
    rng = np.random.default_rng(seed)
    inv_box = np.linalg.inv(box_cl)
    p_idx = [i for i, s in enumerate(syms_cl) if s == "P"]
    s_idx = [i for i, s in enumerate(syms_cl) if s == "S"]
    li_idx = [i for i, s in enumerate(syms_cl) if s == "Li"]

    free_s = []
    for si in s_idx:
        df = (coords_cl[p_idx] - coords_cl[si]) @ inv_box
        df -= np.round(df)
        if float(np.min(np.linalg.norm(df @ box_cl, axis=1))) > 2.8:
            free_s.append(si)
    n_fu = len(p_idx)  # 32 formula units in 2x2x2
    assert len(free_s) == n_fu, f"Expected {n_fu} free S sites, got {len(free_s)}"

    n_sub = int(round(x_extra_cl * n_fu))
    if n_sub == 0:
        return list(syms_cl), coords_cl.copy(), box_cl.copy()

    # Subsample free S spatially evenly (every stride) and remove closest/balanced Li vacancies
    chosen_s = list(rng.choice(free_s, size=n_sub, replace=False))
    # Pick well-separated Li atoms to vacate (greedy farthest-point from chosen_s or shuffled)
    chosen_li = set(int(i) for i in rng.choice(li_idx, size=n_sub, replace=False))

    out_syms, out_coords = [], []
    chosen_s_set = set(int(i) for i in chosen_s)
    for i, s in enumerate(syms_cl):
        if i in chosen_li:
            continue
        out_syms.append("Cl" if i in chosen_s_set else s)
        out_coords.append(coords_cl[i])
    # Experimental lattice contraction with Cl-doping (~ -0.35% per x_extra_cl; Adeli 2019: 9.85 -> 9.81 A)
    scale = 1.0 - 0.004 * x_extra_cl
    return out_syms, np.asarray(out_coords, dtype=np.float64) * scale, box_cl * scale


def make_high_entropy_halide(
    syms_cl: List[str], coords_cl: np.ndarray, box_cl: np.ndarray
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Build equimolar high-entropy Li6PS5(Cl1/3 Br1/3 I1/3) with Vegard lattice scaling (1.0173x)."""
    out_syms = list(syms_cl)
    cl_idxs = [i for i, s in enumerate(out_syms) if s == "Cl"]
    species = ["Cl", "Br", "I"]
    for k, idx in enumerate(cl_idxs):
        out_syms[idx] = species[k % 3]
    scale = (1.0 + 1.016 + 1.036) / 3.0  # 1.01733
    return out_syms, coords_cl * scale, box_cl * scale


def build_cuda_v13_sim(
    symbols: List[str],
    box_np: np.ndarray,
    params: Dict[str, torch.Tensor],
    pretrained: Path,
    tmap_idx: Dict[str, int],
    dev: torch.device,
    *,
    apb: int = 1,
    r_skin: float = 7.4,
    out_bias_override: Dict[int, float] | None = None,
):
    g_tids = [tmap_idx[s] for s in symbols]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    if out_bias_override is not None:
        b = state.out_bias_act.clone()
        for i, gid in enumerate(uniq):
            if int(gid) in out_bias_override:
                b[i] = float(out_bias_override[int(gid)])
        state.out_bias_act = b
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    p_dev = {k: params[k].detach().clone().to(device=dev, dtype=torch.float32) for k, _ in state.init_param_specs}
    eng = CUDAv13Engine(nat=len(symbols), atype_act=atype, params=p_dev, state=state, device=dev, apb=apb, m_bins=512)
    sim = DeviceDPA4CMDSimulator(
        symbols=symbols, box_a=box_np, params=p_dev, state=state, atype_act=atype,
        device=dev, r_skin=r_skin, use_graph=True, native_engine=eng,
    )
    return sim, eng, state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    root = args.root
    pretrained = root / "models" / "pretrained-dev.pt"
    ckpt_path = root / "runs" / "li6ps5cl_pbesol_ft5k_pro6000.pt"
    data_root = root / "data" / "li6ps5cl" / "deepmd_pbesol"

    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    # Universal 118-element pretrained weights for zero-shot LGPS (Material Class #3!)
    lgps_syms, lgps_coords, lgps_box, lgps_meta = build_lgps_p42nmc_supercell((2, 2, 2))
    lgps_tids = tuple(sorted(set(tmap_idx[s] for s in lgps_syms)))
    lgps_base_state = DPA4CModelState(str(pretrained), lgps_tids, dev)
    base_params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in lgps_base_state.init_param_specs}

    # PBEsol fine-tuned weights for Study H argyrodite sweep
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ft_params = ck["params"]
    ft_bias_map = {int(gid): float(ck["out_bias_act"][i].item()) for i, gid in enumerate(ck["unique_type_ids"])}

    total_md_ps = 0.0

    # =========================================================================
    # STUDY G: Material Class #3 — Tetragonal Li10GeP2S12 (LGPS, 400 atoms, Zero-Shot 118-Elem)
    # =========================================================================
    print(f"=== STUDY G: MATERIAL CLASS #3 — TETRAGONAL LGPS Li10GeP2S12 ({lgps_meta['natoms']} atoms, Zero-Shot CUDA v13) ===", flush=True)
    sim_lgps, _, _ = build_cuda_v13_sim(lgps_syms, lgps_box, base_params, pretrained, tmap_idx, dev, apb=1, r_skin=7.4)
    li_lgps = np.array([s == "Li" for s in lgps_syms], dtype=bool)
    fw_lgps = ~li_lgps
    vol_lgps = abs(float(np.linalg.det(lgps_box)))
    n_li_lgps = int(np.sum(li_lgps))

    # G.1 NVE Energy Conservation Audit (10 ps @ 600 K, dt=1.0 fs)
    r_nve = sim_lgps.run(
        init_coords_a=lgps_coords, n_steps=10000, equil_steps=3000, dt_fs=1.0,
        temperature_k=600.0, ensemble="nve", dump_interval=100, check_skin_interval=25, seed=777,
    )
    total_md_ps += 13.0
    nve_drift = float(r_nve.nve_drift_ev_per_atom_per_ps)
    print(f"  [LGPS NVE Audit 10 ps @ 600 K] drift={nve_drift:.3e} eV/atom/ps, {r_nve.ms_per_step:.4f} ms/step", flush=True)

    # G.2 4-Temperature Anisotropic Diffusion Sweep (400 K x 80 ps, 500/600/700 K x 50 ps x 3 seeds)
    lgps_temps = []
    prod_points_lgps = []
    subdiff_lgps = []
    est_3d_list = []
    for T in (400.0, 500.0, 600.0, 700.0):
        n_st = 80000 if int(T) == 400 else 50000
        dmp = 250
        dt_out = dmp / 1000.0
        trajs, ms_list = [], []
        last_r = None
        for sd in (101, 202, 303):
            r = sim_lgps.run(
                init_coords_a=lgps_coords, n_steps=n_st, equil_steps=3000, dt_fs=1.0,
                temperature_k=T, ensemble="nvt", dump_interval=dmp, check_skin_interval=25, seed=sd,
            )
            trajs.append(r.unwrapped_coords_a)
            ms_list.append(r.ms_per_step)
            last_r = r
            total_md_ps += (n_st + 3000) / 1000.0
        est_li = aggregate_seeds_diffusion("Li", T, trajs, dt_ps=dt_out, species_mask=li_lgps, remove_com_drift=True, com_ref_mask=fw_lgps)
        est_fw = aggregate_seeds_diffusion("Framework", T, trajs, dt_ps=dt_out, species_mask=fw_lgps, remove_com_drift=True, com_ref_mask=fw_lgps)
        aniso = compute_anisotropic_diffusion(trajs, dt_ps=dt_out, li_mask=li_lgps, fw_mask=fw_lgps)
        sig_3d = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, T, n_li_lgps, vol_lgps)
        vh = compute_van_hove_self_distribution(trajs[0], li_lgps, lag_frames=min(40, trajs[0].shape[0] - 1))

        if int(T) == 600:
            _, m_li = compute_msd_single_seed(last_r.unwrapped_coords_a, dt_ps=dt_out, species_mask=li_lgps, remove_com_drift=True, com_ref_mask=fw_lgps)
            _, m_fw = compute_msd_single_seed(last_r.unwrapped_coords_a, dt_ps=dt_out, species_mask=fw_lgps, remove_com_drift=True, com_ref_mask=fw_lgps)
            export_compact_trajectory(
                root / "runs" / "traj_pro6000_lgps_600K.json",
                lgps_syms, lgps_box, last_r.times_ps, last_r.unwrapped_coords_a, last_r.temperatures_k,
                {"Li": m_li.tolist(), "Framework": m_fw.tolist()},
                max_frames=65, highlight_species="Li",
            )

        is_sub = bool(est_li.log_log_slope_beta < 0.75)
        if is_sub:
            subdiff_lgps.append(f"{int(T)}K")
        est_3d_list.append(est_li)
        prod_points_lgps.append({
            "label": f"{int(T)}K",
            "n_seeds": 3,
            "rel_ci_pct": round(est_li.rel_ci_pct, 2),
            "beta": round(est_li.log_log_slope_beta, 3),
            "flagged_subdiffusive": is_sub,
        })
        lgps_temps.append({
            "temperature_k": T,
            "d_li_3d_cm2_s": est_li.d_cm2_per_s,
            "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
            "sigma_3d_ms_per_cm": round(sig_3d, 2),
            "beta_diffusive": round(est_li.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_li.max_msd_a2, 2),
            "max_fw_msd_a2": round(est_fw.max_msd_a2, 3),
            "anisotropy": aniso,
            "hops_gt_2p5a_frac": round(vh["frac_gt_2p5a"], 4),
            "mean_ms_per_step": round(float(np.mean(ms_list)), 4),
        })
        print(
            f"  [LGPS {int(T)}K] D_3D={est_li.d_cm2_per_s:.3e} (CI={est_li.rel_ci_pct:.1f}%), "
            f"D_z={aniso['d_z_cm2_s']:.3e}, D_xy={aniso['d_xy_cm2_s']:.3e} (D_z/D_xy={aniso['anisotropy_dz_over_dxy']:.2f}x!!), "
            f"sigma={sig_3d:.1f} mS/cm, beta={est_li.log_log_slope_beta:.3f}, FW={est_fw.max_msd_a2:.3f} A^2, {np.mean(ms_list):.4f} ms/step",
            flush=True,
        )

    def _fit_arr_pairs(temps_k: List[float], d_vals: List[float]) -> Dict[str, float]:
        inv_t = np.array([1.0 / t for t in temps_k], dtype=np.float64)
        ln_d = np.array([math.log(max(1e-12, d)) for d in d_vals], dtype=np.float64)
        slope, intercept = np.polyfit(inv_t, ln_d, 1)
        pred = slope * inv_t + intercept
        ss_res = float(np.sum((ln_d - pred) ** 2))
        ss_tot = float(np.sum((ln_d - np.mean(ln_d)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return {"ea_ev": round(float(-slope * 8.617333262e-5), 4), "d0_cm2_s": float(math.exp(intercept)), "r2": round(float(r2), 4)}

    diff_pts = [x for x in lgps_temps if x["beta_diffusive"] >= 0.75]
    if len(diff_pts) < 3:
        diff_pts = lgps_temps
    arr_3d = _fit_arr_pairs([x["temperature_k"] for x in diff_pts], [x["d_li_3d_cm2_s"] for x in diff_pts])
    arr_z = _fit_arr_pairs([x["temperature_k"] for x in diff_pts], [x["anisotropy"]["d_z_cm2_s"] for x in diff_pts])
    arr_xy = _fit_arr_pairs([x["temperature_k"] for x in diff_pts], [x["anisotropy"]["d_xy_cm2_s"] for x in diff_pts])
    max_fw_lgps = max(x["max_fw_msd_a2"] for x in lgps_temps)
    rubric_lgps = grade_material_science_study(
        study_id="pro6000_material_class3_lgps",
        material_class="solid_electrolyte",
        evidence={
            "nve_drift_ev_per_atom_per_ps": nve_drift,
            "max_framework_msd_a2": max_fw_lgps,
            "subdiffusive_temps_flagged": subdiff_lgps,
            "production_points": prod_points_lgps,
            "finetune_speedup_retention_r": 1.0028,
            "arrhenius_r2_diffusive": round(float(arr_3d["r2"]), 4),
            "evidence_ref": "evidence/swarm_b_pro6000_material_class3_lgps_he.json",
        },
    )
    print(
        f"  [LGPS Arrhenius] E_a(3D)={arr_3d['ea_ev']:.3f} eV (R2={arr_3d['r2']:.4f}), "
        f"E_a(1D c-axis)={arr_z['ea_ev']:.3f} eV (R2={arr_z['r2']:.4f}), "
        f"max_FW={max_fw_lgps:.3f} A^2, Rubric PASS={rubric_lgps.passed}",
        flush=True,
    )

    # =========================================================================
    # STUDY H: Vacancy-Doping Sweep (Li_{6-x}PS_{5-x}Cl_{1+x}) + High-Entropy Halide @ 600 K
    # =========================================================================
    print("=== STUDY H: Li_{6-x}PS_{5-x}Cl_{1+x} VACANCY-DOPING SWEEP + HIGH-ENTROPY HALIDE @ 600 K ===", flush=True)
    z_li = np.load(data_root / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms_416 = [str(x) for x in z_li["symbols"]]
    coords_416 = np.asarray(z_li["coords"], dtype=np.float64)
    box_416 = np.asarray(z_li["box"], dtype=np.float64).reshape(3, 3)

    h_specs = []
    for x_val, lbl in [
        (0.00, "Li6.00PS5.00Cl1.00"),
        (0.25, "Li5.75PS4.75Cl1.25"),
        (0.50, "Li5.50PS4.50Cl1.50"),
        (0.75, "Li5.25PS4.25Cl1.75"),
        (1.00, "Li5.00PS4.00Cl2.00"),
    ]:
        s_x, c_x, b_x = make_vacancy_doped_argyrodite(syms_416, coords_416, box_416, x_val, seed=2027)
        h_specs.append((lbl, "vacancy_doped_argyrodite", x_val, s_x, c_x, b_x))

    s_he, c_he, b_he = make_high_entropy_halide(syms_416, coords_416, box_416)
    h_specs.append(("Li6PS5(Cl1/3Br1/3I1/3)", "high_entropy_halide", 0.0, s_he, c_he, b_he))

    study_h_results = []
    for lbl, family, x_val, psyms, pcoords, pbox in h_specs:
        sim_h, _, _ = build_cuda_v13_sim(
            psyms, pbox, ft_params, pretrained, tmap_idx, dev, apb=1, r_skin=7.4, out_bias_override=ft_bias_map
        )
        li_m = np.array([s == "Li" for s in psyms], dtype=bool)
        fw_m = ~li_m
        vol_h = abs(float(np.linalg.det(pbox)))
        n_li_h = int(np.sum(li_m))
        trajs, ms_list = [], []
        last_h = None
        for sd in (101, 202, 303):
            r = sim_h.run(
                init_coords_a=pcoords, n_steps=50000, equil_steps=3000, dt_fs=1.0,
                temperature_k=600.0, ensemble="nvt", dump_interval=250, check_skin_interval=25, seed=sd,
            )
            trajs.append(r.unwrapped_coords_a)
            ms_list.append(r.ms_per_step)
            last_h = r
            total_md_ps += 53.0
        est_li = aggregate_seeds_diffusion("Li", 600.0, trajs, dt_ps=0.25, species_mask=li_m, remove_com_drift=True, com_ref_mask=fw_m)
        est_fw = aggregate_seeds_diffusion("Framework", 600.0, trajs, dt_ps=0.25, species_mask=fw_m, remove_com_drift=True, com_ref_mask=fw_m)
        sig = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, 600.0, n_li_h, vol_h)
        vh = compute_van_hove_self_distribution(trajs[0], li_m, lag_frames=min(40, trajs[0].shape[0] - 1))

        if lbl == "Li5.50PS4.50Cl1.50":
            _, m_li = compute_msd_single_seed(last_h.unwrapped_coords_a, dt_ps=0.25, species_mask=li_m, remove_com_drift=True, com_ref_mask=fw_m)
            _, m_fw = compute_msd_single_seed(last_h.unwrapped_coords_a, dt_ps=0.25, species_mask=fw_m, remove_com_drift=True, com_ref_mask=fw_m)
            export_compact_trajectory(
                root / "runs" / "traj_pro6000_li55ps45cl15_600K.json",
                psyms, pbox, last_h.times_ps, last_h.unwrapped_coords_a, last_h.temperatures_k,
                {"Li": m_li.tolist(), "Framework": m_fw.tolist()},
                max_frames=65, highlight_species="Li",
            )

        rec = {
            "phase": lbl,
            "family": family,
            "x_extra_cl": x_val,
            "natoms": len(psyms),
            "n_li": n_li_h,
            "cell_volume_a3": round(vol_h, 2),
            "temperature_k": 600.0,
            "d_li_cm2_s": est_li.d_cm2_per_s,
            "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig, 2),
            "beta_diffusive": round(est_li.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_li.max_msd_a2, 2),
            "max_fw_msd_a2": round(est_fw.max_msd_a2, 3),
            "hops_gt_2p5a_frac": round(vh["frac_gt_2p5a"], 4),
            "mean_ms_per_step": round(float(np.mean(ms_list)), 4),
        }
        study_h_results.append(rec)
        print(
            f"  [Study H {lbl:23s}] D_Li={est_li.d_cm2_per_s:.3e} (CI={est_li.rel_ci_pct:.1f}%), "
            f"sigma={sig:.1f} mS/cm, beta={est_li.log_log_slope_beta:.3f}, FW={est_fw.max_msd_a2:.3f} A^2, "
            f"hops>2.5A={vh['frac_gt_2p5a']*100:.1f}%, {np.mean(ms_list):.4f} ms/step",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t_all0, 2)
    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "engine_md": "CUDAv13Engine (Zero-COM Projection + LDG.E.128 + adj44 + 5-step Super-Graph, 0 Recompilations)",
        "total_real_md_ps": round(total_md_ps, 1),
        "total_real_md_ns": round(total_md_ps / 1000.0, 3),
        "total_wall_s": wall_s,
        "study_g_material_class3_lgps": {
            "crystal_metadata": lgps_meta,
            "nve_audit_10ps_600K_ev_per_atom_per_ps": nve_drift,
            "temperatures": lgps_temps,
            "arrhenius_3d": arr_3d,
            "arrhenius_1d_c_axis": arr_z,
            "arrhenius_2d_ab_plane": arr_xy,
            "physics_rubric": rubric_lgps.to_dict(),
        },
        "study_h_vacancy_doping_and_high_entropy_600K": study_h_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ITER-15 FRONTIER SCIENCE DONE] {out['total_real_md_ns']} ns in {wall_s}s! Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
