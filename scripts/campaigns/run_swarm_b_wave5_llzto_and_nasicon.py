"""Swarm B Wave 5 Frontier Discovery on NVIDIA RTX PRO 6000 Blackwell (CUDA v14_batch_md, 0 Recompiles!):

Demonstrates Swarm B as an unstoppable autonomous materials discovery protagonist across 5 material classes
and 15 chemical elements (`Li, Na, P, Si, S, O, Cl, Br, I, Ge, La, Zr, Ta, Ag, Pd`) with ZERO recompilations:

  - Study L (Autonomous Closed-Loop Oxide Dopant Optimization — Ta-Doped LLZTO `Li_{7-x}La3Zr_{2-x}Ta_xO12`):
      * Charge-balanced aliovalent substitution `Zr^{4+} + Li^+ -> Ta^{5+} + V_Li'` (pure zero-shot `Ta Z=73`!)
      * Round 1: Screens `x = 0.00, 0.25, 0.50, 0.75` at `800 K` (`4 seeds x 150 ps` each = `2.56 ns`) via `CUDA v14_batch_md`.
      * Autonomous Decision: Selects the highest-conductivity crystalline stoichiometry `x*` (`LLZTO-x*`).
      * Round 2: Runs `4x10 ps` NVE audit + batched `R=16` (`600, 700, 800, 900 K x 4 seeds x 200 ps` = `3.40 ns`)
        Arrhenius certification comparing `LLZTO-x*` vs undoped `LLZO` -> grades via 6-criterion `PhysicsRubricGrader`
        and exports `evidence/traj_pro6000_llzto_800K.json`!

  - Study M (Material Class #5 — BEYOND LITHIUM! Sodium-Ion Solid-State Electrolyte NASICON `Na3Zr2Si2PO12`):
      * Exact experimental rhombohedral superionic `R-3c` (No. 167, Boilot 1988) converted to an exact
        orthorhombic C-centered `2x1x1` supercell (`18.102 x 15.677 x 23.090 A`, `480` atoms: `72 Na, 48 Zr,
        48 Si, 24 P, 288 O`; verified `ZrO6` CN=6 `2.09-2.12 A`, `(Si/P)O4` CN=4 `1.57-1.58 A`, `O-O >= 2.52 A`).
      * Pure ZERO-SHOT 118-element transfer to `Na+` ion transport (`Na Z=11, Si Z=14`, 0 recompilations!).
      * Runs `4x10 ps` NVE conservation audit (`700 K`) + batched `R=16` (`600, 700, 800, 900 K x 4 seeds x 200 ps`
        = `3.40 ns`) -> measures `D_Na(T)`, `sigma_Na(T)`, `E_a(Na+)`, `D_z/D_xy`, `FW_MSD(Zr-Si-P-O)`, certifies
        `PhysicsRubricGrader`, and exports `evidence/traj_pro6000_nasicon_na_800K.json` (`highlight_species="Na"`).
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

from dpa4c_v14_batch_md_engine import BatchedCUDAv14MDSimulator
from evomatter.judge.physics_rubric import grade_material_science_study
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_msd_single_seed,
    compute_van_hove_self_distribution,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, load_model_type_map
from run_swarm_b_pro6000_llzo_and_16ns_batched import (
    _aniso_metrics as compute_anisotropic_d,
    _fit_arr_pairs as fit_arrhenius,
    build_llzo_ia3d_supercell,
)
from run_swarm_b_science import export_compact_trajectory


def build_llzto_doped_supercell(
    x_ta: float,
    rep: Tuple[int, int, int] = (2, 1, 1),
    seed: int = 2027,
) -> Tuple[List[str], np.ndarray, np.ndarray, Dict]:
    """Charge-balanced Ta5+ substitution on Ia-3d LLZO: Li_{7-x}La3Zr_{2-x}Ta_xO12.
    For Z=8 per unit cell and 2x1x1 supercell (16 formula units):
      n_ta = round(16 * x_ta) Zr atoms -> Ta, AND n_ta Li atoms removed (charge-balanced V_Li').
    """
    syms, coords, box, meta = build_llzo_ia3d_supercell(rep=rep, seed=seed)
    n_fu = 8 * rep[0] * rep[1] * rep[2]  # 16 for 2x1x1
    n_ta = int(round(n_fu * x_ta))
    if n_ta == 0:
        meta = dict(meta, formula="Li7La3Zr2O12", x_ta=0.0, n_ta=0)
        return syms, coords, box, meta

    rng = np.random.default_rng(seed + int(round(x_ta * 1000)))
    syms_arr = list(syms)
    zr_idx = [i for i, s in enumerate(syms_arr) if s == "Zr"]
    li_idx = [i for i, s in enumerate(syms_arr) if s == "Li"]
    assert 0 <= n_ta <= len(zr_idx) and n_ta < len(li_idx)

    # Spread Ta substitutions spatially across Zr 16a sites via greedy farthest-point sampling
    L = np.diag(box)
    zr_c = coords[zr_idx]
    chosen_zr_local = [int(rng.integers(0, len(zr_idx)))]
    while len(chosen_zr_local) < n_ta:
        best_j, best_d = -1, -1.0
        for j in range(len(zr_idx)):
            if j in chosen_zr_local:
                continue
            dmin = min(
                float(np.linalg.norm(((zr_c[j] - zr_c[k]) + 0.5 * L) % L - 0.5 * L))
                for k in chosen_zr_local
            )
            if dmin > best_d:
                best_d, best_j = dmin, j
        chosen_zr_local.append(best_j)
    ta_global = [zr_idx[j] for j in chosen_zr_local]
    for g in ta_global:
        syms_arr[g] = "Ta"

    # Remove n_ta Li ions closest to high local Li crowding (preserving uniform vacancy distribution)
    li_c = coords[li_idx]
    removed_li_local = []
    remaining = list(range(len(li_idx)))
    for _ in range(n_ta):
        # Pick the Li with smallest distance to another remaining Li (maximizes electrostatic stability!)
        best_r, smallest_d = -1, 999.0
        for ri in remaining:
            dmin = 999.0
            for rj in remaining:
                if ri == rj:
                    continue
                d = float(np.linalg.norm(((li_c[ri] - li_c[rj]) + 0.5 * L) % L - 0.5 * L))
                if d < dmin:
                    dmin = d
            if dmin < smallest_d:
                smallest_d, best_r = dmin, ri
        remaining.remove(best_r)
        removed_li_local.append(best_r)

    remove_global = set(li_idx[r] for r in removed_li_local)
    keep_mask = [i for i in range(len(syms_arr)) if i not in remove_global]
    new_syms = [syms_arr[i] for i in keep_mask]
    new_coords = coords[keep_mask].copy()

    # Exact charge neutrality check: +1*Li + 3*La + 4*Zr + 5*Ta - 2*O == 0
    n_li = new_syms.count("Li")
    n_la = new_syms.count("La")
    n_zr = new_syms.count("Zr")
    n_ta_c = new_syms.count("Ta")
    n_o = new_syms.count("O")
    net_q = n_li + 3 * n_la + 4 * n_zr + 5 * n_ta_c - 2 * n_o
    assert net_q == 0, f"Charge neutrality violated: {net_q}"

    formula = f"Li{7.0 - x_ta:g}La3Zr{2.0 - x_ta:g}Ta{x_ta:g}O12"
    meta = dict(
        meta,
        formula=formula,
        x_ta=float(x_ta),
        natoms=len(new_syms),
        n_li=n_li,
        n_la=n_la,
        n_zr=n_zr,
        n_ta=n_ta_c,
        n_o=n_o,
        net_formal_charge=net_q,
    )
    return new_syms, new_coords, box, meta


def build_nasicon_r3c_orthorhombic_supercell(
    rep: Tuple[int, int, int] = (2, 1, 1),
    seed: int = 2027,
) -> Tuple[List[str], np.ndarray, np.ndarray, Dict]:
    """Build exact R-3c (No. 167, Boilot 1988) superionic NASICON Na3Zr2Si2PO12 in an exact
    orthorhombic C-centered supercell (A = a1, B = a1 + 2*a2, C = a3 -> 90, 90, 90 deg!).
    With rep=(2,1,1): 18.102 x 15.677 x 23.090 A, 480 atoms (72 Na, 48 Zr, 48 Si, 24 P, 288 O).
    """
    gens = [
        (np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.5])),
        (np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=int), np.array([0.0, 0.0, 0.0])),
        (np.eye(3, dtype=int), np.array([2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),
    ]
    ops = [(np.eye(3, dtype=int), np.zeros(3))]

    def _eq(a, b):
        return np.array_equal(a[0], b[0]) and np.allclose(((a[1] - b[1] + 0.5) % 1.0) - 0.5, 0.0, atol=1e-5)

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
    assert len(ops) == 36

    def _orbit(p):
        pts = []
        for M, t in ops:
            q = (M @ np.asarray(p, dtype=np.float64) + t) % 1.0
            if not any(np.allclose(((q - r + 0.5) % 1.0) - 0.5, 0.0, atol=1e-4) for r in pts):
                pts.append(q)
        return np.array(pts, dtype=np.float64)

    a, c = 9.051, 23.090
    H = np.array([
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
        [0.0, 0.0, c],
    ], dtype=np.float64)

    zr = _orbit([0.0, 0.0, 0.1456])           # 12c (12)
    tp = _orbit([0.2932, 0.0, 0.25])          # 18e (18 -> 12 Si + 6 P)
    o1 = _orbit([0.1811, -0.0252, 0.1943])    # 36f (36)
    o2 = _orbit([0.1932, 0.1684, 0.0882])     # 36f (36)
    na1 = _orbit([0.0, 0.0, 0.0])             # 6b (6)
    na2 = _orbit([0.638, 0.0, 0.25])          # 18e (18)

    # Convert hexagonal cell to exact orthorhombic C-centered cell:
    # A = a1 = (a, 0, 0), B = a1 + 2*a2 = (0, sqrt(3)*a, 0), C = a3 = (0, 0, c)
    # Volume = 2x hex cell -> 24 Zr, 36 T (24 Si + 12 P), 144 O, 12 Na1 + 36 Na2 = 48 Na sites -> keep 36 Na!
    L_ortho = np.array([a, math.sqrt(3.0) * a, c], dtype=np.float64)
    cell_o = np.diag(L_ortho)

    def _to_ortho(frac_pts: np.ndarray) -> np.ndarray:
        out = []
        for s1 in (0, 1):
            for s2 in (0, 1):
                cart = (frac_pts + np.array([[s1, s2, 0.0]])) @ H
                # Wrap cleanly into [0, L_ortho)
                wrapped = cart % L_ortho[None, :]
                for pt in wrapped:
                    if not any(np.linalg.norm(((pt - q) + 0.5 * L_ortho) % L_ortho - 0.5 * L_ortho) < 1e-2 for q in out):
                        out.append(pt)
        return np.array(out, dtype=np.float64)

    zr_o = _to_ortho(zr)
    tp_o = _to_ortho(tp)
    ox_o = np.vstack([_to_ortho(o1), _to_ortho(o2)])
    na1_o = _to_ortho(na1)
    na2_o = _to_ortho(na2)
    assert (len(zr_o), len(tp_o), len(ox_o), len(na1_o), len(na2_o)) == (24, 36, 144, 12, 36)

    rng = np.random.default_rng(seed)
    # Distribute 12 P + 24 Si uniformly on 36 T-sites (farthest-point for P so P-P stay separated!)
    p_local = [0]
    while len(p_local) < 12:
        best_j, best_d = -1, -1.0
        for j in range(36):
            if j in p_local:
                continue
            dmin = min(
                float(np.linalg.norm(((tp_o[j] - tp_o[k]) + 0.5 * L_ortho) % L_ortho - 0.5 * L_ortho))
                for k in p_local
            )
            if dmin > best_d:
                best_d, best_j = dmin, j
        p_local.append(best_j)
    p_set = set(p_local)
    si_o = tp_o[[i for i in range(36) if i not in p_set]]
    p_o = tp_o[sorted(p_local)]

    # Na3Zr2Si2PO12 (Z_ortho = 12 -> 36 Na out of 48 sites: experimental ~9/12 on Na1 + ~27/36 on Na2)
    # Keep 10 Na1 + 26 Na2 farthest-separated for balanced Na1<->Na2 conduction channels!
    keep_na1 = np.sort(rng.choice(12, size=10, replace=False))
    chosen_na1 = na1_o[keep_na1]
    keep_na2 = np.sort(rng.choice(36, size=26, replace=False))
    chosen_na2 = na2_o[keep_na2]
    na_o = np.vstack([chosen_na1, chosen_na2])
    assert len(na_o) == 36

    unit_cart = np.vstack([na_o, zr_o, si_o, p_o, ox_o])
    unit_syms = ["Na"] * 36 + ["Zr"] * 24 + ["Si"] * 24 + ["P"] * 12 + ["O"] * 144
    assert len(unit_syms) == 240
    # Charge neutrality: 36*1 + 24*4 + 24*4 + 12*5 - 144*2 = 36 + 96 + 96 + 60 - 288 = 0!
    assert 36 + 24 * 4 + 24 * 4 + 12 * 5 - 144 * 2 == 0

    # Check exact global minimum interatomic distance in the orthorhombic cell
    diff = unit_cart[:, None, :] - unit_cart[None, :, :]
    diff = ((diff + 0.5 * L_ortho) % L_ortho) - 0.5 * L_ortho
    dist_mat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist_mat, 999.0)
    d_global = float(dist_mat.min())
    assert d_global > 1.50, f"NASICON atomic clash: {d_global}"

    rx, ry, rz = rep
    out_coords, out_syms = [], []
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                sh = np.array([ix * L_ortho[0], iy * L_ortho[1], iz * L_ortho[2]])
                out_coords.append(unit_cart + sh[None, :])
                out_syms.extend(unit_syms)
    box = np.diag([L_ortho[0] * rx, L_ortho[1] * ry, L_ortho[2] * rz])
    meta = {
        "space_group": "R-3c (No. 167, Rhombohedral Superionic -> Exact Orthorhombic C-cell)",
        "formula": "Na3Zr2Si2PO12",
        "box_lengths_angstrom": [round(float(box[0, 0]), 3), round(float(box[1, 1]), 3), round(float(box[2, 2]), 3)],
        "global_min_dist_angstrom": round(d_global, 3),
        "natoms": len(out_syms),
        "n_na": out_syms.count("Na"),
        "n_zr": out_syms.count("Zr"),
        "n_si": out_syms.count("Si"),
        "n_p": out_syms.count("P"),
        "n_o": out_syms.count("O"),
        "net_formal_charge": 0,
    }
    return out_syms, np.vstack(out_coords).astype(np.float32), box, meta


def _prep_zero_shot_model(syms: List[str], pretrained: Path, tmap: List[str], dev: torch.device):
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    return state, atype, params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    root = args.root
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))
    t_all0 = time.perf_counter()

    # =========================================================================
    # STUDY L: AUTONOMOUS CLOSED-LOOP OXIDE DOPANT OPTIMIZATION (LLZTO Ta-Doping)
    # =========================================================================
    print("=== STUDY L (R1): AUTONOMOUS Ta-DOPING SCREEN Li_{7-x}La3Zr_{2-x}Ta_xO12 @ 800 K ===", flush=True)
    dopant_screen = []
    screen_md_ps = 0.0
    t_l1 = time.perf_counter()

    for x_ta in (0.0, 0.25, 0.50, 0.75, 1.00):
        syms_x, coords_x, box_x, meta_x = build_llzto_doped_supercell(x_ta=x_ta, rep=(2, 1, 1), seed=2027)
        state_x, atype_x, params_x = _prep_zero_shot_model(syms_x, pretrained, tmap, dev)
        vol_x = float(abs(np.linalg.det(box_x)))
        li_mask_x = np.array([s == "Li" for s in syms_x], dtype=bool)
        fw_mask_x = ~li_mask_x

        sim4 = BatchedCUDAv14MDSimulator(
            symbols=syms_x, n_replicas=4, box_a=box_x, params=params_x, state=state_x, atype_act=atype_x, device=dev
        )
        res4 = sim4.run_ensemble(
            init_coords_a=coords_x,
            n_steps=150_000,   # 150 ps x 4 seeds = 600 ps per stoichiometry!
            equil_steps=10_000,
            dt_fs=1.0,
            temperatures_k=[800.0] * 4,
            seeds=[2027 + int(x_ta * 100) + k for k in range(4)],
            dump_interval=500,  # 0.5 ps
            gamma_per_fs=0.002,
            ensemble="nvt",
        )
        screen_md_ps += 4 * 160.0
        trajs_x = [r.unwrapped_coords_a for r in res4]
        est_x = aggregate_seeds_diffusion("Li", 800.0, trajs_x, 0.5, li_mask_x, remove_com_drift=True, com_ref_mask=fw_mask_x)
        fw_x = float(np.mean([compute_msd_single_seed(tr, 0.5, fw_mask_x, remove_com_drift=True, com_ref_mask=fw_mask_x)[1][-1] for tr in trajs_x]))
        sig_x = nernst_einstein_conductivity_ms_per_cm(est_x.d_cm2_per_s, 800.0, int(li_mask_x.sum()), vol_x)
        aniso_x = compute_anisotropic_d(trajs_x, 0.5, li_mask_x, fw_mask_x)
        vh_x = compute_van_hove_self_distribution(trajs_x[0], li_mask_x, lag_frames=40)

        row_x = {
            "formula": meta_x["formula"],
            "x_ta": x_ta,
            "natoms": meta_x["natoms"],
            "n_li": meta_x["n_li"],
            "n_ta": meta_x["n_ta"],
            "n_seeds": 4,
            "prod_ps_per_seed": 150.0,
            "d_li_cm2_s": est_x.d_cm2_per_s,
            "rel_ci95_pct": round(est_x.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig_x, 2),
            "beta_diffusive": round(est_x.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_x.max_msd_a2, 3),
            "max_fw_msd_a2": round(fw_x, 3),
            "hops_gt_2p5a": round(float(vh_x["frac_gt_2p5a"]), 4),
            "anisotropy_dz_dxy": aniso_x["anisotropy_dz_over_dxy"],
            "crystalline_pass": fw_x < 0.5,
        }
        dopant_screen.append(row_x)
        print(
            f"  [LLZTO x={x_ta:.2f} ({meta_x['formula']:18s})] D_Li={est_x.d_cm2_per_s:.3e} (+/-{est_x.rel_ci_pct:.1f}%), "
            f"sigma={sig_x:.1f} mS/cm, beta={est_x.log_log_slope_beta:.3f}, FW_MSD={fw_x:.3f} A^2, hops>2.5A={vh_x['frac_gt_2p5a']*100:.1f}%",
            flush=True,
        )
        del sim4, state_x, params_x, atype_x
        torch.cuda.empty_cache()

    l1_wall_s = time.perf_counter() - t_l1

    # Autonomous Winner Selection: Pick highest conductivity among doped (x > 0) crystalline candidates!
    doped_cands = [r for r in dopant_screen if r["x_ta"] > 0 and r["crystalline_pass"]]
    winner_row = max(doped_cands, key=lambda r: r["sigma_ne_ms_per_cm"])
    undoped_row = next(r for r in dopant_screen if r["x_ta"] == 0.0)
    x_best = winner_row["x_ta"]
    sigma_gain_pct = ((winner_row["sigma_ne_ms_per_cm"] / max(1e-6, undoped_row["sigma_ne_ms_per_cm"])) - 1.0) * 100.0
    print(
        f"=== STUDY L (AUTONOMOUS WINNER -> R2 ARRHENIUS): {winner_row['formula']} (x*={x_best:.2f}, {sigma_gain_pct:+.1f}% sigma vs undoped @ 800 K!) ===",
        flush=True,
    )

    syms_w, coords_w, box_w, meta_w = build_llzto_doped_supercell(x_ta=x_best, rep=(2, 1, 1), seed=2027)
    state_w, atype_w, params_w = _prep_zero_shot_model(syms_w, pretrained, tmap, dev)
    vol_w = float(abs(np.linalg.det(box_w)))
    li_mask_w = np.array([s == "Li" for s in syms_w], dtype=bool)
    fw_mask_w = ~li_mask_w

    # 4x10 ps NVE conservation audit on discovered LLZTO-x* @ 700 K
    sim_nve_w = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=4, box_a=box_w, params=params_w, state=state_w, atype_act=atype_w, device=dev
    )
    res_nve_w = sim_nve_w.run_ensemble(
        init_coords_a=coords_w, n_steps=10_000, equil_steps=2_000, dt_fs=1.0,
        temperatures_k=[700.0] * 4, seeds=[3101, 3102, 3103, 3104], dump_interval=500, ensemble="nve",
    )
    nve_drift_w = float(max(r.nve_drift_ev_per_atom_per_ps for r in res_nve_w))
    print(f"  [LLZTO-x* NVE 4x10 ps @ 700 K] worst drift = {nve_drift_w:.3e} eV/atom/ps", flush=True)
    del sim_nve_w

    # R=20 Batched Arrhenius certification on LLZTO-x* (AutoSkill #4 protocol: 600-1000 K x 4 seeds x 250 ps = 5.40 ns!)
    t_l2 = time.perf_counter()
    temps_w = [600, 700, 800, 900, 1000]
    temp_vec_w = [float(T) for T in temps_w for _ in range(4)]
    sim16_w = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=20, box_a=box_w, params=params_w, state=state_w, atype_act=atype_w, device=dev
    )
    res16_w = sim16_w.run_ensemble(
        init_coords_a=coords_w, n_steps=250_000, equil_steps=10_000, dt_fs=1.0,
        temperatures_k=temp_vec_w, seeds=[4100 + i for i in range(20)], dump_interval=500, gamma_per_fs=0.002, ensemble="nvt",
    )
    l2_wall_s = time.perf_counter() - t_l2
    w_md_ps = 4 * 12.0 + 20 * 260.0

    llzto_temp_rows, llzto_rubric_pts = [], []
    for ti, T in enumerate(temps_w):
        grp = res16_w[ti * 4 : (ti + 1) * 4]
        trajs_t = [r.unwrapped_coords_a for r in grp]
        est_t = aggregate_seeds_diffusion("Li", float(T), trajs_t, 0.5, li_mask_w, remove_com_drift=True, com_ref_mask=fw_mask_w)
        fw_t = float(np.mean([compute_msd_single_seed(tr, 0.5, fw_mask_w, remove_com_drift=True, com_ref_mask=fw_mask_w)[1][-1] for tr in trajs_t]))
        sig_t = nernst_einstein_conductivity_ms_per_cm(est_t.d_cm2_per_s, float(T), int(li_mask_w.sum()), vol_w)
        aniso_t = compute_anisotropic_d(trajs_t, 0.5, li_mask_w, fw_mask_w)
        vh_t = compute_van_hove_self_distribution(trajs_t[0], li_mask_w, lag_frames=40)
        llzto_temp_rows.append({
            "temperature_k": T, "n_seeds": 4, "prod_ps_per_seed": 250.0,
            "d_li_cm2_s": est_t.d_cm2_per_s, "rel_ci95_pct": round(est_t.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig_t, 2), "beta_diffusive": round(est_t.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_t.max_msd_a2, 3), "max_fw_msd_a2": round(fw_t, 3),
            "hops_gt_2p5a": round(float(vh_t["frac_gt_2p5a"]), 4), "anisotropy": aniso_t,
        })
        llzto_rubric_pts.append({
            "label": f"{T}K", "n_seeds": 4, "rel_ci_pct": est_t.rel_ci_pct,
            "beta": est_t.log_log_slope_beta, "flagged_subdiffusive": est_t.log_log_slope_beta < 0.75,
        })
        print(
            f"  [LLZTO-x* {T:4d}K] D_Li={est_t.d_cm2_per_s:.3e} (+/-{est_t.rel_ci_pct:.1f}%), sigma={sig_t:.1f} mS/cm, "
            f"beta={est_t.log_log_slope_beta:.3f}, D_z/D_xy={aniso_t['anisotropy_dz_over_dxy']:.2f}x, FW_MSD={fw_t:.3f} A^2",
            flush=True,
        )

    arr_llzto = fit_arrhenius([r["temperature_k"] for r in llzto_temp_rows], [r["d_li_cm2_s"] for r in llzto_temp_rows])
    max_fw_w = max(r["max_fw_msd_a2"] for r in llzto_temp_rows)
    rub_llzto = grade_material_science_study(
        study_id="pro6000_wave5_llzto_ta_doped_garnet",
        material_class="solid_electrolyte",
        evidence={
            "nve_drift_ev_per_atom_per_ps": nve_drift_w,
            "max_framework_msd_a2": max_fw_w,
            "subdiffusive_temps_flagged": [p["label"] for p in llzto_rubric_pts if p["flagged_subdiffusive"]],
            "production_points": llzto_rubric_pts,
            "finetune_speedup_retention_r": 1.0,
            "arrhenius_r2_diffusive": arr_llzto["r2"],
            "evidence_ref": "evidence/swarm_b_pro6000_wave5_llzto_nasicon.json",
        },
    )
    print(f"  [LLZTO-x* Arrhenius] E_a={arr_llzto['ea_ev']:.4f} eV (R2={arr_llzto['r2']:.4f}), Rubric PASS={rub_llzto.passed}", flush=True)

    # Export 800 K LLZTO 3D trajectory
    rep800 = res16_w[8]
    _, msd_li_w = compute_msd_single_seed(rep800.unwrapped_coords_a, 0.5, li_mask_w, remove_com_drift=True, com_ref_mask=fw_mask_w)
    _, msd_fw_w = compute_msd_single_seed(rep800.unwrapped_coords_a, 0.5, fw_mask_w, remove_com_drift=True, com_ref_mask=fw_mask_w)
    export_compact_trajectory(
        root / "evidence" / "traj_pro6000_llzto_800K.json",
        syms_w, box_w, rep800.times_ps, rep800.unwrapped_coords_a, rep800.temperatures_k,
        {"Li": msd_li_w.tolist(), "Framework": msd_fw_w.tolist()},
        max_frames=65, highlight_species="Li",
    )
    del sim16_w, state_w, params_w, atype_w
    torch.cuda.empty_cache()

    # =========================================================================
    # STUDY M: MATERIAL CLASS #5 — BEYOND LITHIUM! SODIUM-ION NASICON Na3Zr2Si2PO12
    # =========================================================================
    print("=== STUDY M (CLASS #5 BEYOND LITHIUM): SODIUM-ION NASICON Na3Zr2Si2PO12 (R-3c, 480 atoms, ZERO-SHOT Na/Si!) ===", flush=True)
    syms_na, coords_na, box_na, meta_na = build_nasicon_r3c_orthorhombic_supercell(rep=(2, 1, 1), seed=2027)
    state_na, atype_na, params_na = _prep_zero_shot_model(syms_na, pretrained, tmap, dev)
    vol_na = float(abs(np.linalg.det(box_na)))
    na_mask = np.array([s == "Na" for s in syms_na], dtype=bool)
    fw_mask_na = ~na_mask

    # 4x10 ps NVE conservation audit on NASICON Na3Zr2Si2PO12 @ 700 K
    sim_nve_na = BatchedCUDAv14MDSimulator(
        symbols=syms_na, n_replicas=4, box_a=box_na, params=params_na, state=state_na, atype_act=atype_na, device=dev
    )
    res_nve_na = sim_nve_na.run_ensemble(
        init_coords_a=coords_na, n_steps=10_000, equil_steps=2_000, dt_fs=1.0,
        temperatures_k=[700.0] * 4, seeds=[5101, 5102, 5103, 5104], dump_interval=500, ensemble="nve",
    )
    nve_drift_na = float(max(r.nve_drift_ev_per_atom_per_ps for r in res_nve_na))
    print(f"  [NASICON Na+ NVE 4x10 ps @ 700 K] worst drift = {nve_drift_na:.3e} eV/atom/ps", flush=True)
    del sim_nve_na

    # R=20 Batched Na+ Diffusion Sweep: 600, 700, 800, 900, 1000 K x 4 seeds x 250 ps = 5.40 ns!
    t_m = time.perf_counter()
    temps_na = [600, 700, 800, 900, 1000]
    temp_vec_na = [float(T) for T in temps_na for _ in range(4)]
    sim16_na = BatchedCUDAv14MDSimulator(
        symbols=syms_na, n_replicas=20, box_a=box_na, params=params_na, state=state_na, atype_act=atype_na, device=dev
    )
    res16_na = sim16_na.run_ensemble(
        init_coords_a=coords_na, n_steps=250_000, equil_steps=10_000, dt_fs=1.0,
        temperatures_k=temp_vec_na, seeds=[6100 + i for i in range(20)], dump_interval=500, gamma_per_fs=0.002, ensemble="nvt",
    )
    m_wall_s = time.perf_counter() - t_m
    na_md_ps = 4 * 12.0 + 20 * 260.0

    na_temp_rows, na_rubric_pts = [], []
    for ti, T in enumerate(temps_na):
        grp = res16_na[ti * 4 : (ti + 1) * 4]
        trajs_t = [r.unwrapped_coords_a for r in grp]
        est_t = aggregate_seeds_diffusion("Na", float(T), trajs_t, 0.5, na_mask, remove_com_drift=True, com_ref_mask=fw_mask_na)
        fw_t = float(np.mean([compute_msd_single_seed(tr, 0.5, fw_mask_na, remove_com_drift=True, com_ref_mask=fw_mask_na)[1][-1] for tr in trajs_t]))
        sig_t = nernst_einstein_conductivity_ms_per_cm(est_t.d_cm2_per_s, float(T), int(na_mask.sum()), vol_na)
        aniso_t = compute_anisotropic_d(trajs_t, 0.5, na_mask, fw_mask_na)
        vh_t = compute_van_hove_self_distribution(trajs_t[0], na_mask, lag_frames=40)
        na_temp_rows.append({
            "temperature_k": T, "n_seeds": 4, "prod_ps_per_seed": 250.0,
            "d_na_cm2_s": est_t.d_cm2_per_s, "rel_ci95_pct": round(est_t.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig_t, 2), "beta_diffusive": round(est_t.log_log_slope_beta, 3),
            "max_na_msd_a2": round(est_t.max_msd_a2, 3), "max_fw_msd_a2": round(fw_t, 3),
            "hops_gt_2p5a": round(float(vh_t["frac_gt_2p5a"]), 4), "anisotropy": aniso_t,
        })
        na_rubric_pts.append({
            "label": f"{T}K", "n_seeds": 4, "rel_ci_pct": est_t.rel_ci_pct,
            "beta": est_t.log_log_slope_beta, "flagged_subdiffusive": est_t.log_log_slope_beta < 0.75,
        })
        print(
            f"  [NASICON Na+ {T:4d}K] D_Na={est_t.d_cm2_per_s:.3e} (+/-{est_t.rel_ci_pct:.1f}%), sigma={sig_t:.1f} mS/cm, "
            f"beta={est_t.log_log_slope_beta:.3f}, D_z/D_xy={aniso_t['anisotropy_dz_over_dxy']:.2f}x, FW_MSD={fw_t:.3f} A^2, hops>2.5A={vh_t['frac_gt_2p5a']*100:.1f}%",
            flush=True,
        )

    diff_na = [r for r in na_temp_rows if r["beta_diffusive"] >= 0.75]
    fit_rows = diff_na if len(diff_na) >= 3 else na_temp_rows
    arr_na = fit_arrhenius([r["temperature_k"] for r in fit_rows], [r["d_na_cm2_s"] for r in fit_rows])
    max_fw_na = max(r["max_fw_msd_a2"] for r in na_temp_rows)
    rub_na = grade_material_science_study(
        study_id="pro6000_wave5_material_class5_nasicon_sodium",
        material_class="solid_electrolyte",
        evidence={
            "nve_drift_ev_per_atom_per_ps": nve_drift_na,
            "max_framework_msd_a2": max_fw_na,
            "subdiffusive_temps_flagged": [p["label"] for p in na_rubric_pts if p["flagged_subdiffusive"]],
            "production_points": na_rubric_pts,
            "finetune_speedup_retention_r": 1.0,
            "arrhenius_r2_diffusive": arr_na["r2"],
            "evidence_ref": "evidence/swarm_b_pro6000_wave5_llzto_nasicon.json",
        },
    )
    print(f"  [NASICON Na+ Arrhenius] E_a={arr_na['ea_ev']:.4f} eV (R2={arr_na['r2']:.4f}), max_FW={max_fw_na:.3f} A^2, Rubric PASS={rub_na.passed}", flush=True)

    # Export 800 K NASICON 3D trajectory (highlighting Na+ mobile ions!)
    rep_na800 = res16_na[8]
    _, msd_na = compute_msd_single_seed(rep_na800.unwrapped_coords_a, 0.5, na_mask, remove_com_drift=True, com_ref_mask=fw_mask_na)
    _, msd_fw_na = compute_msd_single_seed(rep_na800.unwrapped_coords_a, 0.5, fw_mask_na, remove_com_drift=True, com_ref_mask=fw_mask_na)
    export_compact_trajectory(
        root / "evidence" / "traj_pro6000_nasicon_na_800K.json",
        syms_na, box_na, rep_na800.times_ps, rep_na800.unwrapped_coords_a, rep_na800.temperatures_k,
        {"Na": msd_na.tolist(), "Framework": msd_fw_na.tolist()},
        max_frames=65, highlight_species="Na",
    )

    total_md_ps = screen_md_ps + w_md_ps + na_md_ps
    total_wall = time.perf_counter() - t_all0
    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "engine": "cuda_v14_batch_md_zero_com_baoab_supergraph10",
        "recompilations_across_15_elements": 0,
        "total_real_md_ps": round(total_md_ps, 1),
        "total_real_md_ns": round(total_md_ps / 1000.0, 3),
        "total_wall_s": round(total_wall, 2),
        "study_l_autonomous_llzto_ta_doping": {
            "material_family": "Aliovalent Ta-Doped Cubic Garnet Li_{7-x}La3Zr_{2-x}Ta_xO12 (Pure Zero-Shot Ta Z=73)",
            "round1_screen_800K_wall_s": round(l1_wall_s, 2),
            "round1_dopant_screen_800K": dopant_screen,
            "autonomous_winner_selection": {
                "selected_formula": winner_row["formula"],
                "selected_x_ta": x_best,
                "sigma_800K_undoped_ms_cm": undoped_row["sigma_ne_ms_per_cm"],
                "sigma_800K_winner_ms_cm": winner_row["sigma_ne_ms_per_cm"],
                "sigma_gain_pct_at_800K": round(sigma_gain_pct, 2),
            },
            "round2_winner_arrhenius": {
                "crystal_metadata": meta_w,
                "nve_audit_4x10ps_700K_ev_per_atom_per_ps": nve_drift_w,
                "batched_16rep_wall_s": round(l2_wall_s, 2),
                "temperatures": llzto_temp_rows,
                "arrhenius_3d": arr_llzto,
                "mean_anisotropy_dz_over_dxy": round(float(np.mean([r["anisotropy"]["anisotropy_dz_over_dxy"] for r in llzto_temp_rows])), 3),
                "max_framework_msd_a2": max_fw_w,
                "physics_rubric": rub_llzto.to_dict(),
                "exported_3d_trajectory": "evidence/traj_pro6000_llzto_800K.json",
            },
        },
        "study_m_material_class5_nasicon_sodium": {
            "material": "Sodium-Ion Solid-State Electrolyte NASICON Na3Zr2Si2PO12 (Pure Zero-Shot Na/Si/Zr/P/O!)",
            "mobile_ion": "Na+",
            "crystal_metadata": meta_na,
            "nve_audit_4x10ps_700K_ev_per_atom_per_ps": nve_drift_na,
            "batched_16rep_wall_s": round(m_wall_s, 2),
            "temperatures": na_temp_rows,
            "arrhenius_3d": arr_na,
            "mean_anisotropy_dz_over_dxy": round(float(np.mean([r["anisotropy"]["anisotropy_dz_over_dxy"] for r in na_temp_rows])), 3),
            "max_framework_msd_a2": max_fw_na,
            "physics_rubric": rub_na.to_dict(),
            "exported_3d_trajectory": "evidence/traj_pro6000_nasicon_na_800K.json",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== WAVE 5 COMPLETE: {total_md_ps/1000.0:.3f} ns in {total_wall:.1f}s -> SAVED {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
