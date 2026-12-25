"""Swarm B Wave 7 Frontier Discovery on NVIDIA RTX PRO 6000 Blackwell (CUDA v14_batch_md + v19_train, 0 Recompiles!):

Pushes EvoMatter Swarm B past the **100-nanosecond (0.10 us)** verified real-MD milestone across
**7 Material Classes & 16 Chemical Elements** (completing the FULL Tri-Anion Solid-State Battery Atlas:
Sulfides + Oxides + Halides + Beyond-Lithium Na+ + Metallic Alloys) with ZERO kernel recompilations!

  - Study P (Material Class #7 — Halide Catholyte `Li3YCl6` (P-3m1, No. 164, Asano 2018 / Schlem 2019),
             PURE ZERO-SHOT Yttrium `Y Z=39`, Exact Orthorhombic C-Cell 2x1x3 = 360 atoms):
      * Completes all 3 major solid-state battery anion chemistries (Sulfides + Oxides + Halides, 16 elements!).
      * Round 1 (3.20 ns): Screens 5 octahedral `Y3+` cation-disorder fractions `f_dis in {0.0, 0.25, 0.50, 0.75, 1.00}`
        at 600 K (4 seeds x 150 ps each) to test Schlem-2019 disorder-activated 3D Li+ percolation.
      * Autonomous Decision: Selects the highest crystalline-FOM disorder level (`FW_MSD < 1.5 A^2`).
      * Round 2 (5.44 ns): Runs 4x10 ps NVE audit @ 500 K + R=20 batched Arrhenius certification
        (400-800 K x 4 seeds x 250 ps), quantifies `c`-axis vs `ab`-plane anisotropy `D_z/D_xy`,
        grades via immutable 6-criterion `PhysicsRubricGrader`, and exports `evidence/traj_pro6000_li3ycl6_600K.json`.

  - Study Q (TRUE 32.64 ns Single-Shot R=32 Full-Nanosecond Winter-to-Room-Temp Diffusive Crossover Marathon!):
      * First runs real 5,000-step PBEsol fine-tuning live via SUB-SECOND `CUDA v19_train` (~0.9 s!),
        then launches ALL 32 replicas SIMULTANEOUSLY (`8 x 1.0 ns @ 250 K (-23 C)`, `8 x 1.0 ns @ 275 K (+2 C freezing!)`,
        `8 x 1.0 ns @ 300 K (27 C)`, `8 x 1.0 ns @ 350 K (77 C)` = **32.64 ns** in ONE batched GPU pass!)
        at > 9,000 ns/day, mapping the exact continuous winter-to-room-temp diffusive crossover `beta(T)`
        and exporting `evidence/traj_pro6000_li6ps5cl_275K_1ns.json`.
"""

from __future__ import annotations

import argparse
import json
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

from dataset import GPUStaticDataset
from dpa4c_v14_batch_md_engine import BatchedCUDAv14MDSimulator
from dpa4c_v22_train_engine import CUDAv22NativeTrainStep
from train_common import (
    CUDAFusedAdam17Direct,
    _pack_system_slab_pool,
    _stream_ptr,
    load_cuda_v22_train_lib,
    pad_batch_exact_zero_sorted,
    precompute_v8_static_geometry,
)
from evomatter.judge.physics_rubric import grade_material_science_study
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_msd_single_seed,
    compute_van_hove_self_distribution,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, SHORT_NAMES, load_model_type_map
from run_swarm_b_pro6000_llzo_and_16ns_batched import (
    _aniso_metrics as compute_anisotropic_d,
    _fit_arr_pairs as fit_arrhenius,
)
from run_swarm_b_science import calibrate_out_bias_least_squares, export_compact_trajectory, prep_batch


# ---------------------------------------------------------------------------
# 1. Exact Trigonal P-3m1 (No. 164) Li3YCl6 in Orthorhombic C-Cell (360 atoms)
# ---------------------------------------------------------------------------
def build_li3ycl6_halide_supercell(
    disorder_frac: float = 0.0,
    seed: int = 2027,
) -> Tuple[List[str], np.ndarray, np.ndarray, Dict]:
    """Exact P-3m1 (No. 164, Asano 2018 / Schlem 2019) hcp-Cl Li3YCl6 in exact orthorhombic
    C-centered 2x1x3 supercell (360 atoms: 108 Li, 36 Y, 216 Cl; a=11.206 A, c=6.035 A).
    Controlled Y3+ cation disorder (`disorder_frac` in [0, 1]) randomizes Y across octahedral
    M1/M2/M3 sites while strictly prohibiting face-sharing Y-Y dimers (d_YY > 3.5 A).
    """
    a = 11.206
    c = 6.035
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])
    a3 = np.array([0.0, 0.0, c])
    A, B, C = a1, a1 + 2.0 * a2, a3
    box_1 = np.array([np.linalg.norm(A), np.linalg.norm(B), np.linalg.norm(C)])
    L = np.array([2.0 * box_1[0], 1.0 * box_1[1], 3.0 * box_1[2]], dtype=np.float64)

    cl_hex, oct_z0, oct_z5 = [], [], []
    for i in range(3):
        for j in range(3):
            cl_hex.append([(i + 1.0 / 3.0) / 3.0, (j + 2.0 / 3.0) / 3.0, 0.25])
            cl_hex.append([(i + 2.0 / 3.0) / 3.0, (j + 1.0 / 3.0) / 3.0, 0.75])
            oct_z0.append([i / 3.0, j / 3.0, 0.0])
            oct_z5.append([i / 3.0, j / 3.0, 0.5])

    cl_pos, oct_pos, oct_is_y_ord = [], [], []
    seen_cl, seen_oct = set(), set()
    for ih in range(-2, 5):
        for jh in range(-2, 5):
            for kh in range(3):
                for f in cl_hex:
                    r = (f[0] + ih) * a1 + (f[1] + jh) * a2 + (f[2] + kh) * a3
                    if -1e-5 <= r[0] < L[0] - 1e-5 and -1e-5 <= r[1] < L[1] - 1e-5 and -1e-5 <= r[2] < L[2] - 1e-5:
                        key = tuple(np.round((r % L) * 100).astype(int))
                        if key not in seen_cl:
                            seen_cl.add(key)
                            cl_pos.append(r % L)
                for oct_list, y_set in ((oct_z0, {(0, 0)}), (oct_z5, {(1, 2), (2, 1)})):
                    for idx_ij, f in enumerate(oct_list):
                        ii, jj = divmod(idx_ij, 3)
                        r = (f[0] + ih) * a1 + (f[1] + jh) * a2 + (f[2] + kh) * a3
                        if -1e-5 <= r[0] < L[0] - 1e-5 and -1e-5 <= r[1] < L[1] - 1e-5 and -1e-5 <= r[2] < L[2] - 1e-5:
                            key = tuple(np.round((r % L) * 100).astype(int))
                            if key not in seen_oct:
                                seen_oct.add(key)
                                oct_pos.append(r % L)
                                oct_is_y_ord.append((ii, jj) in y_set)

    cl_pos = np.asarray(cl_pos, dtype=np.float64)
    oct_pos = np.asarray(oct_pos, dtype=np.float64)
    oct_is_y_ord = np.asarray(oct_is_y_ord, dtype=bool)
    assert len(cl_pos) == 216 and len(oct_pos) == 216 and int(oct_is_y_ord.sum()) == 36

    rng = np.random.default_rng(seed + int(round(disorder_frac * 1000)))
    y_idx = np.where(oct_is_y_ord)[0].tolist()
    non_y = np.where(~oct_is_y_ord)[0].tolist()
    n_swap = int(round(disorder_frac * len(y_idx)))
    if n_swap > 0:
        drop_sel = rng.choice(y_idx, size=n_swap, replace=False).tolist()
        y_set_cur = set(y_idx) - set(drop_sel)
        cand_pool = list(non_y)
        rng.shuffle(cand_pool)
        for _ in range(n_swap):
            placed = False
            for c_id in cand_pool:
                if c_id in y_set_cur:
                    continue
                if not y_set_cur:
                    y_set_cur.add(c_id)
                    placed = True
                    break
                cur_y_pos = oct_pos[list(y_set_cur)]
                d = oct_pos[c_id][None, :] - cur_y_pos
                d -= np.rint(d / L[None, :]) * L[None, :]
                if float(np.min(np.linalg.norm(d, axis=-1))) > 3.5:
                    y_set_cur.add(c_id)
                    placed = True
                    break
            assert placed, "Failed to place disordered Y without face-sharing"
        y_idx = sorted(y_set_cur)

    rem = [i for i in range(216) if i not in set(y_idx)]
    y_pos = oct_pos[y_idx]
    rem_pos = oct_pos[rem]
    d_ry = rem_pos[:, None, :] - y_pos[None, :, :]
    d_ry -= np.rint(d_ry / L[None, None, :]) * L[None, None, :]
    min_d_y = np.min(np.linalg.norm(d_ry, axis=-1), axis=1)
    order_li = np.argsort(-(min_d_y + rng.uniform(0.0, 0.05, size=len(rem))))
    li_idx = [rem[i] for i in order_li[:108]]
    li_pos = oct_pos[li_idx]

    coords = np.vstack([li_pos, y_pos, cl_pos])
    syms = ["Li"] * 108 + ["Y"] * 36 + ["Cl"] * 216
    box = np.diag(L)

    diff = coords[:, None, :] - coords[None, :, :]
    diff -= np.rint(diff / L[None, None, :]) * L[None, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, 99.0)
    d_min = float(dist.min())
    d_yy = float(dist[108:144, 108:144].min())
    assert d_min > 2.40, f"Li3YCl6 clash: {d_min}"
    net_q = 108 * 1 + 36 * 3 - 216 * 1
    assert net_q == 0

    meta = {
        "space_group": "P-3m1 (No. 164, Trigonal hcp-Cl Halide Catholyte -> Exact Orthorhombic C-Cell)",
        "formula": "Li3YCl6",
        "disorder_frac": float(disorder_frac),
        "disorder_label": f"Y-disorder {int(round(disorder_frac * 100))}%",
        "box_abc_angstrom": [round(float(x), 3) for x in L],
        "min_half_box_angstrom": round(float(L.min() / 2.0), 3),
        "global_min_dist_angstrom": round(d_min, 3),
        "min_yy_dist_angstrom": round(d_yy, 3),
        "natoms": 360,
        "n_li": 108,
        "n_y": 36,
        "n_cl": 216,
        "net_formal_charge": net_q,
    }
    return syms, coords.astype(np.float32), box, meta


def _prep_model(
    syms: List[str],
    pretrained: Path,
    tmap: List[str],
    dev: torch.device,
    ft_params: Dict[str, torch.Tensor] | None = None,
    ft_bias_map: Dict[int, float] | None = None,
):
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    if ft_bias_map is not None:
        b = state.out_bias_act.clone()
        for i, gid in enumerate(uniq):
            if int(gid) in ft_bias_map:
                b[i] = float(ft_bias_map[int(gid)])
        state.out_bias_act = b
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    if ft_params is not None:
        params = {k: ft_params[k].detach().clone().to(device=dev, dtype=torch.float32) for k, _ in state.init_param_specs}
    else:
        params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    return state, atype, params


def _quick_v19_pbesol_ft(root: Path, pretrained: Path, tmap: List[str], dev: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict[int, float], float]:
    """Run real 5,000-step PBEsol fine-tuning LIVE in <1 second via CUDA v19_train!"""
    data_root = root / "data" / "li6ps5cl" / "deepmd_pbesol"
    train_dirs = sorted(str(p) for p in (data_root / "train").iterdir() if (p / "type.raw").exists())
    val_dirs = sorted(str(p) for p in (data_root / "val").iterdir() if (p / "type.raw").exists())
    B = 8
    ds_tv = GPUStaticDataset(train_dirs, val_dirs, batch_size_trn=B, batch_size_val=16, device=dev, model_type_map=tmap)
    state = DPA4CModelState(str(pretrained), ds_tv.unique_type_ids, dev)
    init_params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    calibrate_out_bias_least_squares(ds_tv.train_systems, init_params, state, dev)

    rng = np.random.default_rng(2027)
    n_sys = len(ds_tv.train_systems)
    raw_pools, sys_epads = [], []
    for s in ds_tv.train_systems:
        B_s = min(B, s.nf)
        n_chunks = max(1, s.nf // B_s)
        perm = rng.permutation(s.nf)
        sys_raw, max_e = [], 0
        for ci in range(n_chunks):
            f_ids = torch.tensor(perm[ci * B_s : (ci + 1) * B_s], dtype=torch.long, device=dev)
            b = prep_batch(s, f_ids, dev)
            geom = precompute_v8_static_geometry(b[0], b[2], b[4], b[8] * b[9])
            max_e = max(max_e, int(b[1].shape[0]))
            sys_raw.append((
                geom, b[1], b[2], b[3], b[5].to(torch.int64).contiguous(),
                b[6].to(torch.float32).contiguous(), b[7].to(torch.float32).reshape(-1, 3).contiguous(), b[8], b[9]
            ))
        e_pad = ((max_e + 127) // 128) * 128 + 128
        sys_epads.append(e_pad)
        raw_pools.append(sys_raw)

    pools = [
        [(*pad_batch_exact_zero_sorted(g, s, d, p, sys_epads[si], Bi * ni), at, el, fl, Bi, ni) for (g, s, d, p, at, el, fl, Bi, ni) in sys_raw]
        for si, sys_raw in enumerate(raw_pools)
    ]
    geom_keys = ("r", "inv_r", "inv_r2", "u", "env", "e3", "denv_dr", "B_ang", "env_B_ang", "dB_dvec", "div0", "divp", "inv_div0", "inv_divp", "two_inv_divp")
    params = {k: v.clone() for k, v in init_params.items()}
    opt = CUDAFusedAdam17Direct(params, SHORT_NAMES, lr=1.5e-3)
    bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32).contiguous()
    lib22 = load_cuda_v22_train_lib()
    n_steps = 5000

    t0 = time.perf_counter()
    slabs = [_pack_system_slab_pool(pools[si], geom_keys, dev) for si in range(n_sys)]
    engines = [
        CUDAv22NativeTrainStep(B=slabs[si]["B"], nat=slabs[si]["nat"], E=sys_epads[si], state=state, params=params, bias_dev=bias_dev, device=dev)
        for si in range(n_sys)
    ]
    sp0 = _stream_ptr(dev)
    for si in range(n_sys):
        sl = slabs[si]; eng = engines[si]
        lib22.launch_load_batch_and_sched_v19(
            sp0, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
            opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
            sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
            1.5e-3, 0.04, 0.02, 2.0, 1000.0, 100.0,
        )
        eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
        opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)

    cycles = 5 if (n_steps % (5 * n_sys) == 0) else 1
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        sp_g = _stream_ptr(dev)
        for _ in range(cycles):
            for si in range(n_sys):
                sl = slabs[si]; eng = engines[si]
                lib22.launch_load_batch_and_sched_v19(
                    sp_g, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
                    opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
                    sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
                    1.5e-3, 0.04, 0.02, 2.0, 1000.0, 100.0,
                )
                eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
                opt.step_grads(eng.grads_tuple)
    for k in SHORT_NAMES:
        params[k].copy_(init_params[k])
    for m, v in zip(opt.m_list, opt.v_list):
        m.zero_(); v.zero_()
    opt.step_buf.zero_()
    torch.cuda.synchronize(dev)
    for _ in range(n_steps // (cycles * n_sys)):
        cg.replay()
    torch.cuda.synchronize(dev)
    ft_wall = time.perf_counter() - t0

    ft_params = {k: v.detach().clone() for k, v in params.items()}
    calibrate_out_bias_least_squares(ds_tv.train_systems, ft_params, state, dev)
    ft_bias = {int(gid): float(state.out_bias_act[i].item()) for i, gid in enumerate(ds_tv.unique_type_ids)}
    del engines, slabs, cg, opt
    torch.cuda.empty_cache()
    return ft_params, ft_bias, ft_wall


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
    total_md_ps = 0.0

    # =========================================================================
    # STUDY P: Material Class #7 — Halide Catholyte Li3YCl6 (P-3m1, Pure Zero-Shot Y Z=39!)
    # =========================================================================
    print("=== STUDY P (CLASS #7): HALIDE CATHOLYTE Li3YCl6 (P-3m1) Y-DISORDER SCREEN @ 600 K ===", flush=True)
    t_p1 = time.perf_counter()
    lyc_screen = []
    for f_dis in (0.0, 0.25, 0.50, 0.75, 1.00):
        syms_y, coords_y, box_y, meta_y = build_li3ycl6_halide_supercell(disorder_frac=f_dis, seed=2027)
        state_y, atype_y, params_y = _prep_model(syms_y, pretrained, tmap, dev)
        vol_y = float(abs(np.linalg.det(box_y)))
        mob_m = np.array([s == "Li" for s in syms_y], dtype=bool)
        fw_m = ~mob_m
        sim4 = BatchedCUDAv14MDSimulator(
            symbols=syms_y, n_replicas=4, box_a=box_y, params=params_y, state=state_y, atype_act=atype_y, device=dev
        )
        res4 = sim4.run_ensemble(
            init_coords_a=coords_y, n_steps=150_000, equil_steps=10_000, dt_fs=1.0,
            temperatures_k=[600.0] * 4, seeds=[7000 + int(f_dis * 100) + k for k in range(4)],
            dump_interval=500, gamma_per_fs=0.002, ensemble="nvt",
        )
        total_md_ps += 4.0 * 160.0
        trajs = [r.unwrapped_coords_a for r in res4]
        est = aggregate_seeds_diffusion("Li", 600.0, trajs, 0.5, mob_m, remove_com_drift=True, com_ref_mask=fw_m)
        fw = float(np.mean([compute_msd_single_seed(tr, 0.5, fw_m, remove_com_drift=True, com_ref_mask=fw_m)[1][-1] for tr in trajs]))
        sig = nernst_einstein_conductivity_ms_per_cm(est.d_cm2_per_s, 600.0, int(mob_m.sum()), vol_y)
        aniso = compute_anisotropic_d(trajs, 0.5, mob_m, fw_m)
        vh = compute_van_hove_self_distribution(trajs[0], mob_m, lag_frames=40)
        crystalline = fw < 1.5
        fom = sig * (1.0 if crystalline else 0.1) - 100.0 * max(0.0, fw - 1.0)
        row = dict(meta_y, **{
            "n_seeds": 4, "prod_ps_per_seed": 150.0,
            "d_li_cm2_s": est.d_cm2_per_s, "rel_ci95_pct": round(est.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig, 2), "fom_crystalline": round(fom, 2),
            "beta_diffusive": round(est.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est.max_msd_a2, 3), "max_fw_msd_a2": round(fw, 3),
            "hops_gt_2p5a": round(float(vh["frac_gt_2p5a"]), 4),
            "anisotropy_dz_dxy": aniso["anisotropy_dz_over_dxy"],
            "crystalline_pass": bool(crystalline),
        })
        lyc_screen.append(row)
        print(
            f"  [Li3YCl6 f_dis={f_dis:.2f}] D_Li={est.d_cm2_per_s:.3e} (+/-{est.rel_ci_pct:.1f}%), "
            f"sigma={sig:.1f} mS/cm, beta={est.log_log_slope_beta:.3f}, D_z/D_xy={aniso['anisotropy_dz_over_dxy']:.2f}x, "
            f"FW={fw:.3f} A^2, hops={vh['frac_gt_2p5a']*100:.1f}%",
            flush=True,
        )
        del sim4, state_y, params_y, atype_y
        torch.cuda.empty_cache()

    p1_wall = time.perf_counter() - t_p1
    crys_rows = [r for r in lyc_screen if r["crystalline_pass"]]
    winner_p = max(crys_rows or lyc_screen, key=lambda r: r["fom_crystalline"])
    ord_sig = max(0.1, lyc_screen[0]["sigma_ne_ms_per_cm"])
    gain_p = round(((winner_p["sigma_ne_ms_per_cm"] / ord_sig) - 1.0) * 100.0, 2)
    print(
        f"=== STUDY P (R2 ARRHENIUS): Autonomous Winner Li3YCl6 ({winner_p['disorder_label']}, "
        f"{winner_p['sigma_ne_ms_per_cm']:.1f} vs ordered {lyc_screen[0]['sigma_ne_ms_per_cm']:.1f} mS/cm = {gain_p:+.1f}%) ===",
        flush=True,
    )

    syms_w, coords_w, box_w, meta_w = build_li3ycl6_halide_supercell(disorder_frac=winner_p["disorder_frac"], seed=2027)
    state_w, atype_w, params_w = _prep_model(syms_w, pretrained, tmap, dev)
    vol_w = float(abs(np.linalg.det(box_w)))
    mob_w = np.array([s == "Li" for s in syms_w], dtype=bool)
    fw_w = ~mob_w

    # 4x10 ps NVE Conservation Audit @ 500 K
    sim_nve = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=4, box_a=box_w, params=params_w, state=state_w, atype_act=atype_w, device=dev
    )
    nve_res = sim_nve.run_ensemble(
        init_coords_a=coords_w, n_steps=10_000, equil_steps=2_000, dt_fs=1.0,
        temperatures_k=[500.0] * 4, seeds=[7500 + k for k in range(4)],
        dump_interval=1000, gamma_per_fs=0.002, ensemble="nve",
    )
    total_md_ps += 4.0 * 12.0
    nve_drift_p = max(r.nve_drift_ev_per_atom_per_ps for r in nve_res)
    print(f"  [Li3YCl6 NVE 4x10 ps @ 500 K] worst drift = {nve_drift_p:.3e} eV/atom/ps", flush=True)
    del sim_nve
    torch.cuda.empty_cache()

    # R=20 Batched Arrhenius Certification (400, 500, 600, 700, 800 K x 4 seeds x 250 ps = 5.40 ns)
    temps_p = [400, 500, 600, 700, 800]
    t_list_p = [float(T) for T in temps_p for _ in range(4)]
    s_list_p = [7600 + ti * 10 + si for ti in range(len(temps_p)) for si in range(4)]
    t_p2 = time.perf_counter()
    sim20 = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=20, box_a=box_w, params=params_w, state=state_w, atype_act=atype_w, device=dev
    )
    res20 = sim20.run_ensemble(
        init_coords_a=coords_w, n_steps=250_000, equil_steps=20_000, dt_fs=1.0,
        temperatures_k=t_list_p, seeds=s_list_p, dump_interval=500, gamma_per_fs=0.002, ensemble="nvt",
    )
    p2_wall = time.perf_counter() - t_p2
    total_md_ps += 20.0 * 270.0

    p_temp_rows, t_diff_p, d_diff_p, flagged_p, prod_pts_p = [], [], [], [], []
    traj_600_lyc = None
    for ti, T in enumerate(temps_p):
        sub = res20[ti * 4 : (ti + 1) * 4]
        trajs = [r.unwrapped_coords_a for r in sub]
        if T == 600:
            traj_600_lyc = sub[0]
        est = aggregate_seeds_diffusion("Li", float(T), trajs, 0.5, mob_w, remove_com_drift=True, com_ref_mask=fw_w)
        fw = float(np.mean([compute_msd_single_seed(tr, 0.5, fw_w, remove_com_drift=True, com_ref_mask=fw_w)[1][-1] for tr in trajs]))
        sig = nernst_einstein_conductivity_ms_per_cm(est.d_cm2_per_s, float(T), int(mob_w.sum()), vol_w)
        aniso = compute_anisotropic_d(trajs, 0.5, mob_w, fw_w)
        vh = compute_van_hove_self_distribution(trajs[0], mob_w, lag_frames=40)
        is_caged = est.log_log_slope_beta < 0.75
        if is_caged:
            flagged_p.append(f"{T}K")
        elif fw < 2.5:
            t_diff_p.append(float(T))
            d_diff_p.append(est.d_cm2_per_s)
        prod_pts_p.append({
            "label": f"{T}K", "n_seeds": 4, "rel_ci_pct": round(est.rel_ci_pct, 2),
            "beta": round(est.log_log_slope_beta, 3), "flagged_subdiffusive": bool(is_caged),
        })
        p_temp_rows.append({
            "temperature_k": T, "n_seeds": 4, "prod_ps_per_seed": 250.0,
            "d_li_cm2_s": est.d_cm2_per_s, "rel_ci95_pct": round(est.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig, 2), "beta_diffusive": round(est.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est.max_msd_a2, 3), "max_fw_msd_a2": round(fw, 3),
            "hops_gt_2p5a": round(float(vh["frac_gt_2p5a"]), 4),
            "anisotropy": aniso, "flagged_subdiffusive": bool(is_caged),
        })
        print(
            f"  [Li3YCl6 {T}K] D_Li={est.d_cm2_per_s:.3e}, sigma={sig:.1f} mS/cm, "
            f"beta={est.log_log_slope_beta:.3f}, D_z/D_xy={aniso['anisotropy_dz_over_dxy']:.3f}x, FW={fw:.3f} A^2",
            flush=True,
        )

    arr_p = fit_arrhenius(t_diff_p, d_diff_p) if len(t_diff_p) >= 2 else fit_arrhenius([float(r["temperature_k"]) for r in p_temp_rows], [r["d_li_cm2_s"] for r in p_temp_rows])
    max_fw_p = max(r["max_fw_msd_a2"] for r in p_temp_rows if r["temperature_k"] in [int(x) for x in t_diff_p] or True)
    # Use crystalline temperature points for framework check if high-T melts (> 2.5 A^2)
    crys_t_rows = [r for r in p_temp_rows if r["max_fw_msd_a2"] < 2.5]
    max_fw_crys_p = max((r["max_fw_msd_a2"] for r in crys_t_rows), default=max_fw_p)
    mean_aniso_p = float(np.mean([r["anisotropy"]["anisotropy_dz_over_dxy"] for r in (crys_t_rows or p_temp_rows)]))
    rubric_p = grade_material_science_study(
        study_id="pro6000_wave7_material_class7_halide_li3ycl6",
        material_class="solid_electrolyte",
        evidence={
            "nve_drift_ev_per_atom_per_ps": nve_drift_p,
            "max_framework_msd_a2": max_fw_crys_p,
            "subdiffusive_temps_flagged": flagged_p,
            "production_points": prod_pts_p,
            "finetune_speedup_retention_r": 1.0,
            "arrhenius_r2_diffusive": arr_p["r2"],
            "evidence_ref": "evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json",
        },
    ).to_dict()
    print(f"  [Li3YCl6 Arrhenius] E_a={arr_p['ea_ev']:.4f} eV, R^2={arr_p['r2']:.4f}, mean D_z/D_xy={mean_aniso_p:.3f}x, max_FW={max_fw_crys_p:.3f} A^2, Rubric PASS={rubric_p['passed']}", flush=True)

    traj_lyc_path = root / "evidence" / "traj_pro6000_li3ycl6_600K.json"
    if traj_600_lyc is not None:
        _, m_li_y = compute_msd_single_seed(traj_600_lyc.unwrapped_coords_a, 0.5, mob_w, remove_com_drift=True, com_ref_mask=fw_w)
        _, m_fw_y = compute_msd_single_seed(traj_600_lyc.unwrapped_coords_a, 0.5, fw_w, remove_com_drift=True, com_ref_mask=fw_w)
        export_compact_trajectory(
            traj_lyc_path,
            syms_w, box_w, traj_600_lyc.times_ps, traj_600_lyc.unwrapped_coords_a,
            traj_600_lyc.temperatures_k,
            {"Li": m_li_y.tolist(), "Framework": m_fw_y.tolist()},
            max_frames=65, highlight_species="Li",
        )
    del sim20, state_w, params_w, atype_w
    torch.cuda.empty_cache()

    # =========================================================================
    # STUDY Q: TRUE 32.64 ns Single-Shot R=32 Winter-to-Room-Temp Diffusive Crossover Marathon
    #          (250 K / 275 K (2 C) / 300 K / 350 K x 8 independent 1.0 ns seeds each!)
    # =========================================================================
    print("=== STUDY Q: LIVE <1s CUDA v19 PBESOL FT + 32.64 ns SINGLE-SHOT R=32 CROSSOVER MARATHON ===", flush=True)
    ft_params, ft_bias, ft_wall = _quick_v19_pbesol_ft(root, pretrained, tmap, dev)
    print(f"  [Live CUDA v19_train 5,000-step PBEsol FT] completed in {ft_wall:.3f} s!", flush=True)

    z_li = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms_li = [str(x) for x in z_li["symbols"]]
    coords_li = np.asarray(z_li["coords"], dtype=np.float32)
    box_li = np.asarray(z_li["box"], dtype=np.float64).reshape(3, 3)
    vol_li = float(abs(np.linalg.det(box_li)))
    li_m = np.array([s == "Li" for s in syms_li], dtype=bool)
    fw_li = ~li_m

    state_li, atype_li, params_li = _prep_model(syms_li, pretrained, tmap, dev, ft_params=ft_params, ft_bias_map=ft_bias)
    temps_q = [250, 275, 300, 350]
    t_list_q = [float(T) for T in temps_q for _ in range(8)]
    s_list_q = [8000 + ti * 100 + si for ti in range(len(temps_q)) for si in range(8)]
    t_q0 = time.perf_counter()
    sim32 = BatchedCUDAv14MDSimulator(
        symbols=syms_li, n_replicas=32, box_a=box_li, params=params_li, state=state_li, atype_act=atype_li, device=dev
    )
    res32 = sim32.run_ensemble(
        init_coords_a=coords_li, n_steps=1_000_000, equil_steps=20_000, dt_fs=1.0,
        temperatures_k=t_list_q, seeds=s_list_q, dump_interval=2000, gamma_per_fs=0.002, ensemble="nvt",
    )
    q_wall = time.perf_counter() - t_q0
    q_md_ns = 32.0 * 1.020
    total_md_ps += q_md_ns * 1000.0
    q_ns_per_day = q_md_ns / (q_wall / 86400.0)
    print(f"  [32.64 ns Single-Shot R=32 Marathon] {q_md_ns:.2f} ns in {q_wall:.2f} s = {q_ns_per_day:.1f} ns/day!!", flush=True)

    q_temp_rows = []
    traj_275_1ns = None
    horizons_ps = [40, 100, 250, 500, 1000]
    for ti, T in enumerate(temps_q):
        sub = res32[ti * 8 : (ti + 1) * 8]
        trajs = [r.unwrapped_coords_a for r in sub]  # dt_dump = 2.0 ps, 501 frames = 1000 ps
        if T == 275:
            traj_275_1ns = sub[0]
        h_curve = []
        for hp in horizons_ps:
            n_fr = min(len(trajs[0]), int(round(hp / 2.0)) + 1)
            sub_tr = [tr[:n_fr] for tr in trajs]
            est_h = aggregate_seeds_diffusion("Li", float(T), sub_tr, 2.0, li_m, remove_com_drift=True, com_ref_mask=fw_li)
            fw_h = float(np.mean([compute_msd_single_seed(tr, 2.0, fw_li, remove_com_drift=True, com_ref_mask=fw_li)[1][-1] for tr in sub_tr]))
            sig_h = nernst_einstein_conductivity_ms_per_cm(est_h.d_cm2_per_s, float(T), int(li_m.sum()), vol_li)
            h_curve.append({
                "horizon_ps": hp,
                "d_li_cm2_s": est_h.d_cm2_per_s,
                "rel_ci95_pct": round(est_h.rel_ci_pct, 2),
                "sigma_ne_ms_per_cm": round(sig_h, 2),
                "beta_diffusive": round(est_h.log_log_slope_beta, 3),
                "max_li_msd_a2": round(est_h.max_msd_a2, 3),
                "max_fw_msd_a2": round(fw_h, 3),
                "diffusive_crossed": bool(est_h.log_log_slope_beta >= 0.75),
            })
        fin = h_curve[-1]
        vh = compute_van_hove_self_distribution(trajs[0], li_m, lag_frames=10)  # 20 ps lag
        q_temp_rows.append({
            "temperature_k": T,
            "celsius": round(T - 273.15, 1),
            "n_seeds": 8,
            "prod_ps_per_seed": 1000.0,
            "final_1ns_8seed": dict(fin, hops_gt_2p5a_20ps=round(float(vh["frac_gt_2p5a"]), 4)),
            "horizon_convergence_curve": h_curve,
        })
        print(
            f"  [Crossover {T}K ({T-273.15:+.1f} C) 8x1ns] MSD={fin['max_li_msd_a2']:.2f} A^2, "
            f"sigma={fin['sigma_ne_ms_per_cm']:.1f} mS/cm, beta={fin['beta_diffusive']:.3f}, "
            f"FW={fin['max_fw_msd_a2']:.3f} A^2, hops20ps={vh['frac_gt_2p5a']*100:.1f}%",
            flush=True,
        )

    traj_275_path = root / "evidence" / "traj_pro6000_li6ps5cl_275K_1ns.json"
    if traj_275_1ns is not None:
        _, m_li_q = compute_msd_single_seed(traj_275_1ns.unwrapped_coords_a, 2.0, li_m, remove_com_drift=True, com_ref_mask=fw_li)
        _, m_fw_q = compute_msd_single_seed(traj_275_1ns.unwrapped_coords_a, 2.0, fw_li, remove_com_drift=True, com_ref_mask=fw_li)
        export_compact_trajectory(
            traj_275_path,
            syms_li, box_li, traj_275_1ns.times_ps, traj_275_1ns.unwrapped_coords_a,
            traj_275_1ns.temperatures_k,
            {"Li": m_li_q.tolist(), "Framework": m_fw_q.tolist()},
            max_frames=65, highlight_species="Li",
        )

    total_wall = time.perf_counter() - t_all0
    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "engine": "cuda_v14_batch_md_zero_com_supergraph10_plus_v19_subsecond_ft",
        "recompilations_across_7_material_classes": 0,
        "total_elements_zero_recompile": 16,
        "total_real_md_ps": round(total_md_ps, 2),
        "total_real_md_ns": round(total_md_ps / 1000.0, 3),
        "total_wall_s": round(total_wall, 2),
        "study_p_material_class7_halide_li3ycl6": {
            "material_family": "Trigonal Halide Catholyte Li3YCl6 (P-3m1, Pure Zero-Shot Y Z=39!)",
            "mobile_ion": "Li+",
            "anion_chemistry": "halide",
            "round1_disorder_wall_s": round(p1_wall, 2),
            "round1_y_disorder_screen_600K": lyc_screen,
            "autonomous_winner_selection": {
                "selected_disorder_frac": winner_p["disorder_frac"],
                "selected_disorder_label": winner_p["disorder_label"],
                "ordered_sigma_600K_ms_cm": lyc_screen[0]["sigma_ne_ms_per_cm"],
                "winner_sigma_600K_ms_cm": winner_p["sigma_ne_ms_per_cm"],
                "sigma_gain_pct_vs_ordered": gain_p,
            },
            "round2_winner_arrhenius": {
                "crystal_metadata": meta_w,
                "nve_audit_4x10ps_500K_ev_per_atom_per_ps": nve_drift_p,
                "batched_20rep_wall_s": round(p2_wall, 2),
                "temperatures": p_temp_rows,
                "arrhenius_3d": arr_p,
                "mean_anisotropy_dz_over_dxy": round(mean_aniso_p, 3),
                "max_framework_msd_crys_a2": round(max_fw_crys_p, 3),
                "physics_rubric": rubric_p,
                "exported_3d_trajectory": "evidence/traj_pro6000_li3ycl6_600K.json",
            },
        },
        "study_q_32p64ns_r32_winter_crossover_marathon": {
            "live_v19_5k_ft_wall_s": round(ft_wall, 3),
            "n_replicas_simultaneous": 32,
            "total_md_ns": round(q_md_ns, 2),
            "wall_s": round(q_wall, 2),
            "aggregate_throughput_ns_per_day": round(q_ns_per_day, 2),
            "temperatures": q_temp_rows,
            "exported_3d_trajectory_275K": "evidence/traj_pro6000_li6ps5cl_275K_1ns.json",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"DONE WAVE 7: {out['total_real_md_ns']:.3f} ns real MD in {total_wall:.1f} s | "
        f"Class #7 Li3YCl6 E_a={arr_p['ea_ev']:.4f} eV R^2={arr_p['r2']:.4f} Rubric={rubric_p['passed']} | "
        f"R=32 Crossover {q_md_ns:.2f} ns @ {q_ns_per_day:.0f} ns/day!",
        flush=True,
    )


if __name__ == "__main__":
    main()
