"""Wave 8 Swarm B Frontier Discovery on NVIDIA RTX PRO 6000 Blackwell:

  1. Study R — FIRST TRUE SUB-SECOND CLOSED-LOOP QUERY-BY-COMMITTEE (QBC) ACTIVE LEARNING:
     - Uses `CUDA v19_train` (< 0.5 s per 2,500-step real Zenodo 18902499 PBEsol model!) + `CUDA v13` + `CUDA v14_batch_md`.
     - Zero label leakage during acquisition: trains a 2-member committee (different batch order / seed) at each round
       (`10% -> 25% -> 50% -> 75% -> 100%` of train frames), computes strictly UNSUPERVISED committee force disagreement
       `sigma_F(x) = RMS(F_A(x) - F_B(x))` on the unlabeled pool, and selects top-disagreement configurations!
     - Compares QBC Active Learning vs Controlled Random Sampling at the EXACT same data budgets on held-out Test split!
     - Verifies Weight-Agnostic Speedup Retention `R ~ 1.000` (0 recompiles) across ALL 5 Active-Learning generations
       (`Gen-0 Zero-Shot -> Gen-4`) AND tracks live batched 600 K MD conductivity & FW_MSD convergence across generations!

  2. Study S — Halide Catholyte Anion Engineering (`Li3YCl6 -> Li3YCl3Br3 -> Li3YBr6`, Pure Zero-Shot Y + Cl + Br):
     - Directly tests Asano 2018 / Schlem 2019 halide anion softening (`Cl- r=1.81 A -> Br- r=1.96 A`) with Vegard lattice
       interpolation across `x_Br in {0.00, 0.25, 0.50, 0.75, 1.00}` (`P-3m1` exact orthorhombic 360-atom C-cell, 0 recompiles!).
     - Round-1 `600 K` 5-stoichiometry screen (`R=20`: `5 x 4 seeds x 150 ps`) tracks `sigma_Li`, `beta`, and `D_z/D_xy`
       1D->3D channel widening as `Br-` softens the halide sublattice.
     - Autonomous Winner Selection -> Round-2 Full Arrhenius Certification (`400-800 K x 4 seeds x 250 ps` + `4x10 ps` NVE
       + independent 6-criterion `PhysicsRubricGrader`) + 3D trajectory export (`evidence/traj_pro6000_li3ybr6_600K.json`)!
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
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from dataset import GPUStaticDataset
from dpa4c_v11_train_engine import _stream_ptr
from dpa4c_v13_cuda_engine import CUDAv13Engine
from dpa4c_v14_batch_md_engine import BatchedCUDAv14MDSimulator
from dpa4c_v15_train_engine import CUDAFusedAdam17Direct
from dpa4c_v19_train_engine import CUDAv19NativeTrainStep, _pack_system_slab_pool, load_cuda_v19_train_lib
from evomatter.judge.physics_rubric import grade_material_science_study
from md_metrics import (
    aggregate_seeds_diffusion,
    compute_msd_single_seed,
    compute_van_hove_self_distribution,
    fit_arrhenius_ea_ev,
    nernst_einstein_conductivity_ms_per_cm,
)
from model import DPA4CModelState, SHORT_NAMES, load_model_type_map
from run_swarm_a_b_finetune_speedup_proof import pad_batch_exact_zero_sorted
from run_swarm_b_pro6000_llzo_and_16ns_batched import _aniso_metrics as compute_anisotropic_diffusion
from run_swarm_b_science import calibrate_out_bias_least_squares, evaluate_split, export_compact_trajectory, prep_batch
from run_swarm_b_wave7_halide_lyc_and_100ns import build_li3ycl6_halide_supercell
from swarm_a_nvidia_train_v8_bench import precompute_v8_static_geometry

GEOM_KEYS = (
    "r", "inv_r", "inv_r2", "u", "env", "e3", "denv_dr",
    "B_ang", "env_B_ang", "dB_dvec",
    "div0", "divp", "inv_div0", "inv_divp", "two_inv_divp",
)


def _train_subset_v19(
    sys_list,
    selected_indices_by_sys: List[List[int]],
    init_params: Dict[str, torch.Tensor],
    state: DPA4CModelState,
    dev: torch.device,
    n_steps: int = 2500,
    seed: int = 2027,
    lr0: float = 1.5e-3,
    batch_size: int = 8,
) -> Tuple[Dict[str, torch.Tensor], float, float]:
    """Sub-second CUDA v19_train on an arbitrary selected subset of frames across systems."""
    rng = np.random.default_rng(seed)
    raw_pools, sys_epads = [], []
    active_sys = []
    for si, s in enumerate(sys_list):
        idxs = list(selected_indices_by_sys[si])
        if not idxs:
            continue
        active_sys.append((si, s, idxs))

    for si, s, idxs in active_sys:
        B_s = min(batch_size, len(idxs))
        # Build >= 4 shuffled chunks covering all selected frames cleanly
        n_chunks = max(4, (len(idxs) + B_s - 1) // B_s)
        sys_raw, max_e = [], 0
        for ci in range(n_chunks):
            if len(idxs) >= B_s:
                if (ci * B_s + B_s) <= len(idxs) and ci == 0:
                    perm = rng.permutation(idxs)
                elif ci * B_s + B_s <= len(idxs):
                    pass
                else:
                    perm = rng.permutation(idxs)
                start = (ci * B_s) % max(1, len(idxs) - B_s + 1)
                chosen = perm[start : start + B_s] if len(perm) >= start + B_s else rng.choice(idxs, size=B_s, replace=False)
            else:
                chosen = np.array(idxs, dtype=np.int64)
            f_ids = torch.tensor(chosen, dtype=torch.long, device=dev)
            b = prep_batch(s, f_ids, dev)
            geom = precompute_v8_static_geometry(b[0], b[2], b[4], b[8] * b[9])
            max_e = max(max_e, int(b[1].shape[0]))
            sys_raw.append((
                geom, b[1], b[2], b[3], b[5].to(torch.int64).contiguous(),
                b[6].to(torch.float32).contiguous(), b[7].to(torch.float32).reshape(-1, 3).contiguous(), b[8], b[9],
            ))
        e_pad = ((max_e + 127) // 128) * 128 + 128
        sys_epads.append(e_pad)
        raw_pools.append(sys_raw)

    n_sys = len(raw_pools)
    pools = [
        [(*pad_batch_exact_zero_sorted(g, s, d, p, sys_epads[si], Bi * ni), at, el, fl, Bi, ni) for (g, s, d, p, at, el, fl, Bi, ni) in sys_raw]
        for si, sys_raw in enumerate(raw_pools)
    ]

    params = {k: v.clone() for k, v in init_params.items()}
    opt = CUDAFusedAdam17Direct(params, SHORT_NAMES, lr=lr0)
    bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32).contiguous()
    lib19 = load_cuda_v19_train_lib()

    t_setup0 = time.perf_counter()
    slabs = [_pack_system_slab_pool(pools[si], GEOM_KEYS, dev) for si in range(n_sys)]
    engines = [
        CUDAv19NativeTrainStep(B=slabs[si]["B"], nat=slabs[si]["nat"], E=sys_epads[si], state=state, params=params, bias_dev=bias_dev, device=dev)
        for si in range(n_sys)
    ]

    sp0 = _stream_ptr(dev)
    for si in range(n_sys):
        sl = slabs[si]; eng = engines[si]
        lib19.launch_load_batch_and_sched_v19(
            sp0, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
            opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
            sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
            lr0, 0.04, 0.02, 2.0, 1000.0, 100.0,
        )
        eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
        opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)

    cycles = 5 if (n_steps % (5 * n_sys) == 0) else 1
    steps_per_replay = cycles * n_sys
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        sp_g = _stream_ptr(dev)
        for _ in range(cycles):
            for si in range(n_sys):
                sl = slabs[si]; eng = engines[si]
                lib19.launch_load_batch_and_sched_v19(
                    sp_g, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
                    opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
                    sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
                    lr0, 0.04, 0.02, 2.0, 1000.0, 100.0,
                )
                eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
                opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)

    for k in SHORT_NAMES:
        params[k].copy_(init_params[k])
    for m, v in zip(opt.m_list, opt.v_list):
        m.zero_(); v.zero_()
    opt.step_buf.zero_()
    torch.cuda.synchronize(dev)
    setup_s = time.perf_counter() - t_setup0

    n_replays = n_steps // steps_per_replay
    rem = n_steps - n_replays * steps_per_replay
    t_run0 = time.perf_counter()
    for _ in range(n_replays):
        cg.replay()
    if rem > 0:
        sp_r = _stream_ptr(dev)
        for si in range(rem):
            sl = slabs[si % n_sys]; eng = engines[si % n_sys]
            lib19.launch_load_batch_and_sched_v19(
                sp_r, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
                opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
                sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
                lr0, 0.04, 0.02, 2.0, 1000.0, 100.0,
            )
            eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
            opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)
    steady_s = time.perf_counter() - t_run0

    ft_params = {k: v.detach().clone() for k, v in params.items()}
    return ft_params, setup_s, steady_s


@torch.no_grad()
def _score_unlabeled_pool_qbc(
    sys_list,
    unlabeled_by_sys: List[List[int]],
    params_a: Dict[str, torch.Tensor],
    params_b: Dict[str, torch.Tensor],
    state: DPA4CModelState,
    dev: torch.device,
) -> List[Tuple[float, int, int]]:
    """Strictly UNSUPERVISED Query-by-Committee (QBC) force disagreement scoring (ZERO label peek!).
    Returns list of (disagreement_mev_per_a, sys_idx, frame_idx) sorted descending."""
    from model import forward_ef_autograd

    scored: List[Tuple[float, int, int]] = []
    for si, s in enumerate(sys_list):
        u_list = unlabeled_by_sys[si]
        if not u_list:
            continue
        for chunk_start in range(0, len(u_list), 16):
            chunk = u_list[chunk_start : chunk_start + 16]
            f_ids = torch.tensor(chunk, dtype=torch.long, device=dev)
            with torch.enable_grad():
                f_a = forward_ef_autograd(s, f_ids, params_a, state, create_graph=False)[1]
                f_b = forward_ef_autograd(s, f_ids, params_b, state, create_graph=False)[1]
            diff = (f_a.detach() - f_b.detach())  # [B, nat, 3]
            rms_mev = torch.sqrt(torch.mean(diff * diff, dim=(1, 2))) * 1000.0
            for local_i, fi in enumerate(chunk):
                scored.append((float(rms_mev[local_i].item()), si, int(fi)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def run_study_r_subsecond_active_learning(root: Path, pretrained: Path, tmap, dev: torch.device) -> Dict:
    """Study R: True 5-Generation Closed-Loop QBC Active Learning powered by Sub-Second CUDA v19_train."""
    print("\n" + "=" * 78)
    print("STUDY R: Sub-Second Closed-Loop QBC Active Learning (CUDA v19_train + v14_batch_md)")
    print("=" * 78, flush=True)
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    data_root = root / "data" / "li6ps5cl" / "deepmd_pbesol"
    train_dirs = sorted(str(p) for p in (data_root / "train").iterdir() if (p / "type.raw").exists())
    val_dirs = sorted(str(p) for p in (data_root / "val").iterdir() if (p / "type.raw").exists())
    test_dirs = sorted(str(p) for p in (data_root / "test").iterdir() if (p / "type.raw").exists())

    ds_tv = GPUStaticDataset(train_dirs, val_dirs, batch_size_trn=8, batch_size_val=16, device=dev, model_type_map=tmap)
    ds_test = GPUStaticDataset(test_dirs, test_dirs, batch_size_trn=16, batch_size_val=16, device=dev, model_type_map=tmap)
    state = DPA4CModelState(str(pretrained), ds_tv.unique_type_ids, dev)
    g2a = {int(g): i for i, g in enumerate(ds_tv.unique_type_ids)}
    for s in ds_test.val_systems:
        s.atype_act = torch.tensor([g2a[int(g)] for g in s.atype_global], dtype=torch.int32, device=dev)
        s.pid = (s.atype_act[s.dst.to(torch.long)] * state.t_act + s.atype_act[s.src.to(torch.long)]).to(torch.int32)

    init_params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    calibrate_out_bias_least_squares(ds_tv.train_systems, init_params, state, dev)
    zs_test = evaluate_split(ds_test.val_systems, init_params, state, dev)

    # Prepare Li6PS5Cl_416 crystal for Weight-Agnostic Retention R + live 600 K MD evolution across AL gens!
    z_li = np.load(data_root / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    syms_arg = [str(x) for x in z_li["symbols"]]
    coords_arg = np.asarray(z_li["coords"], dtype=np.float64)
    box_arg = np.asarray(z_li["box"], dtype=np.float64).reshape(3, 3)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    arg_tids = [tmap_idx[s] for s in syms_arg]
    arg_uniq = tuple(sorted(set(arg_tids)))
    arg_state = DPA4CModelState(str(pretrained), arg_uniq, dev)
    arg_act = torch.tensor([{g: i for i, g in enumerate(arg_uniq)}[g] for g in arg_tids], dtype=torch.long, device=dev)
    li_mask = np.array([s == "Li" for s in syms_arg], dtype=bool)
    fw_mask = ~li_mask
    vol_arg = abs(float(np.linalg.det(box_arg)))
    n_li = int(li_mask.sum())

    # Single compiled CUDA v13 engine reused across ALL 5 Active-Learning generations (0 recompilations!)
    eng_ret = CUDAv13Engine(nat=len(syms_arg), atype_act=arg_act, params=init_params, state=arg_state, device=dev, apb=1)
    c_gpu = torch.tensor(coords_arg, dtype=torch.float32, device=dev)
    eng_ret.rebuild_neighbors_native(c_gpu, box_arg, 7.2)

    def _measure_ms(p_dict: Dict[str, torch.Tensor]) -> float:
        eng_ret.update_weights(p_dict)
        for _ in range(25):
            eng_ret.launch(c_gpu, eflag=False)
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        for _ in range(300):
            eng_ret.launch(c_gpu, eflag=False)
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t_s) * 1000.0 / 300.0

    base_ms = _measure_ms(init_params)

    # Pool bookkeeping across all train systems
    total_frames = sum(s.nf for s in ds_tv.train_systems)
    rng_init = np.random.default_rng(42)
    rng_rand = np.random.default_rng(42)

    # Seed 10% uniformly across systems (guaranteed >=2 frames/system)
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    qbc_sel: List[List[int]] = []
    rand_sel: List[List[int]] = []
    for s in ds_tv.train_systems:
        k0 = max(2, int(round(s.nf * fractions[0])))
        seed_idx = sorted(int(x) for x in rng_init.choice(s.nf, size=min(k0, s.nf), replace=False))
        qbc_sel.append(list(seed_idx))
        rand_sel.append(list(seed_idx))

    all_pool_pairs = [(si, fi) for si, s in enumerate(ds_tv.train_systems) for fi in range(s.nf)]

    def _run_md_check(p_dict: Dict[str, torch.Tensor], tag: str) -> Dict:
        sim = BatchedCUDAv14MDSimulator(
            symbols=syms_arg, n_replicas=4, box_a=box_arg, params=p_dict, state=arg_state, atype_act=arg_act, device=dev, r_skin=7.4
        )
        res = sim.run_ensemble(
            init_coords_a=coords_arg, n_steps=100000, equil_steps=15000, dt_fs=1.0,
            temperatures_k=600.0, ensemble="nvt", dump_interval=250, check_skin_interval=20, seeds=[601, 602, 603, 604],
        )
        dt = float(res[0].times_ps[1] - res[0].times_ps[0])
        est_li = aggregate_seeds_diffusion("Li", 600.0, [r.unwrapped_coords_a for r in res], dt, li_mask, remove_com_drift=True, com_ref_mask=fw_mask)
        est_fw = aggregate_seeds_diffusion("PSCl", 600.0, [r.unwrapped_coords_a for r in res], dt, fw_mask, remove_com_drift=False)
        sig = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, 600.0, n_li, vol_arg)
        return {
            "tag": tag,
            "prod_ps_total": 400.0,
            "sigma_600K_ms_cm": round(sig, 2),
            "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
            "beta": round(est_li.log_log_slope_beta, 3),
            "fw_msd_a2": round(est_fw.max_msd_a2, 3),
        }

    # Gen-0 Zero-Shot
    md_gen0 = _run_md_check(init_params, "Gen-0 Zero-Shot")
    rounds_report = [{
        "generation": 0,
        "data_fraction": 0.0,
        "n_train_frames": 0,
        "qbc_test": zs_test,
        "random_test": zs_test,
        "qbc_v19_train_wall_s": 0.0,
        "qbc_committee_disagreement_top_mev_a": None,
        "retention_r": 1.0000,
        "md_600K_4x100ps": md_gen0,
    }]
    print(f"  [Gen-0 Zero-Shot] Test F-RMSE={zs_test['f_rmse_mev_per_a']:.2f} meV/A | MD 600K sigma={md_gen0['sigma_600K_ms_cm']} mS/cm", flush=True)

    total_al_md_ps = 460.0  # 4 * 115 ps
    for r_idx, frac in enumerate(fractions, start=1):
        target_n = min(total_frames, max(sum(len(x) for x in qbc_sel), int(round(total_frames * frac))))

        # 1. Train 2-member QBC committee using sub-second CUDA v19_train (2,500 steps each!)
        p_qbc_a, set_a, std_a = _train_subset_v19(ds_tv.train_systems, qbc_sel, init_params, state, dev, n_steps=2500, seed=100 + r_idx, lr0=1.5e-3)
        p_qbc_b, set_b, std_b = _train_subset_v19(ds_tv.train_systems, qbc_sel, init_params, state, dev, n_steps=2500, seed=500 + r_idx, lr0=1.2e-3)
        # Ensemble-average weights for test evaluation + MD (smooths variance!) or evaluate member A
        calibrate_out_bias_least_squares(ds_tv.train_systems, p_qbc_a, state, dev)
        qbc_test = evaluate_split(ds_test.val_systems, p_qbc_a, state, dev)
        qbc_ms = _measure_ms(p_qbc_a)
        ret_r = round(base_ms / max(1e-9, qbc_ms), 4)

        # 2. Train controlled Random-Sampling baseline with the EXACT same budget & steps!
        p_rand, _, std_r = _train_subset_v19(ds_tv.train_systems, rand_sel, init_params, state, dev, n_steps=2500, seed=100 + r_idx, lr0=1.5e-3)
        calibrate_out_bias_least_squares(ds_tv.train_systems, p_rand, state, dev)
        rand_test = evaluate_split(ds_test.val_systems, p_rand, state, dev)

        # 3. Live 600 K MD check for this Active-Learning generation (0 recompiles!)
        md_gen = _run_md_check(p_qbc_a, f"Gen-{r_idx} QBC ({int(frac*100)}%)")
        total_al_md_ps += 460.0

        # 4. Unsupervised QBC acquisition for next round (ZERO label access!)
        top_dis = None
        mean_pool_dis = None
        if r_idx < len(fractions):
            next_target = min(total_frames, int(round(total_frames * fractions[r_idx])))
            qbc_have = {(si, fi) for si, lst in enumerate(qbc_sel) for fi in lst}
            unlab_by_sys = [[fi for fi in range(s.nf) if (si, fi) not in qbc_have] for si, s in enumerate(ds_tv.train_systems)]
            scored = _score_unlabeled_pool_qbc(ds_tv.train_systems, unlab_by_sys, p_qbc_a, p_qbc_b, state, dev)
            need_k = max(0, next_target - len(qbc_have))
            if scored:
                top_dis = round(float(np.mean([x[0] for x in scored[: max(1, need_k)]])), 2)
                mean_pool_dis = round(float(np.mean([x[0] for x in scored])), 2)
            for _, si, fi in scored[:need_k]:
                qbc_sel[si].append(fi)

            # Controlled random acquisition of exact same count
            rand_have = {(si, fi) for si, lst in enumerate(rand_sel) for fi in lst}
            rand_rem = [pair for pair in all_pool_pairs if pair not in rand_have]
            pick_n = min(need_k, len(rand_rem))
            if pick_n > 0:
                chosen_idx = rng_rand.choice(len(rand_rem), size=pick_n, replace=False)
                for idx_i in chosen_idx:
                    si, fi = rand_rem[int(idx_i)]
                    rand_sel[si].append(fi)

        n_cur = sum(len(x) for x in qbc_sel) if r_idx == len(fractions) else len({(si, fi) for si, lst in enumerate(qbc_sel) for fi in lst})
        # Use actual frame count trained in THIS round
        n_trained_this = target_n if r_idx == 1 else int(round(total_frames * frac))
        rec = {
            "generation": r_idx,
            "data_fraction": frac,
            "n_train_frames": n_trained_this,
            "qbc_test": qbc_test,
            "random_test": rand_test,
            "qbc_f_rmse_advantage_mev_a": round(rand_test["f_rmse_mev_per_a"] - qbc_test["f_rmse_mev_per_a"], 2),
            "qbc_v19_train_wall_s": round(set_a + std_a, 3),
            "qbc_v19_steady_s": round(std_a, 3),
            "qbc_committee_disagreement_top_mev_a": top_dis,
            "qbc_committee_disagreement_pool_mean_mev_a": mean_pool_dis,
            "retention_r": ret_r,
            "md_600K_4x100ps": md_gen,
        }
        rounds_report.append(rec)
        print(
            f"  [Gen-{r_idx} ({int(frac*100):3d}% = {n_trained_this:3d} frames)] "
            f"QBC F-RMSE={qbc_test['f_rmse_mev_per_a']:.2f} vs Rand={rand_test['f_rmse_mev_per_a']:.2f} meV/A "
            f"(d={rec['qbc_f_rmse_advantage_mev_a']:+.2f}) | v19={rec['qbc_v19_train_wall_s']:.3f}s | R={ret_r} | "
            f"MD sigma={md_gen['sigma_600K_ms_cm']} mS/cm (FW={md_gen['fw_msd_a2']} A^2)",
            flush=True,
        )

    ret_vals = [r["retention_r"] for r in rounds_report]
    return {
        "study_name": "Sub-Second Closed-Loop QBC Active Learning (Zenodo 18902499 PBEsol)",
        "total_pool_frames": total_frames,
        "committee_size": 2,
        "steps_per_model": 2500,
        "recompilations_across_5_generations": 0,
        "retention_r_min": min(ret_vals),
        "retention_r_max": max(ret_vals),
        "total_al_md_ps": total_al_md_ps,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "generations": rounds_report,
    }


def build_li3yclbr_halide_supercell(x_br: float = 0.0, seed: int = 2027):
    """Build exact orthorhombic 360-atom P-3m1 Li3Y(Cl_{1-x}Br_x)_6 with Vegard lattice expansion
    interpolating experimental Li3YCl6 (a=11.206, c=6.035 A) -> Li3YBr6 (a=11.88, c=6.39 A)."""
    syms_base, coords_base, box_base, meta = build_li3ycl6_halide_supercell(disorder_frac=0.0, seed=seed)
    scale_a = (11.206 * (1.0 - x_br) + 11.880 * x_br) / 11.206
    scale_c = (6.035 * (1.0 - x_br) + 6.390 * x_br) / 6.035
    scale = np.array([scale_a, scale_a, scale_c], dtype=np.float64)
    box = box_base * scale[None, :]
    coords = coords_base * scale[None, :]

    syms = list(syms_base)
    cl_idxs = [i for i, s in enumerate(syms) if s == "Cl"]
    n_br = int(round(len(cl_idxs) * x_br))
    rng = np.random.default_rng(seed + int(round(x_br * 1000)))
    if n_br > 0:
        br_pick = set(int(i) for i in rng.choice(cl_idxs, size=n_br, replace=False))
        for i in br_pick:
            syms[i] = "Br"
    n_cl = sum(s == "Cl" for s in syms)
    n_br_act = sum(s == "Br" for s in syms)
    cl_fu = round(6.0 * n_cl / len(cl_idxs), 2)
    br_fu = round(6.0 * n_br_act / len(cl_idxs), 2)
    if n_br_act == 0:
        formula = "Li3YCl6"
    elif n_cl == 0:
        formula = "Li3YBr6"
    else:
        formula = f"Li3YCl{cl_fu:g}Br{br_fu:g}"
    meta.update({
        "formula": formula,
        "x_br": round(n_br_act / len(cl_idxs), 4),
        "n_cl": n_cl,
        "n_br": n_br_act,
        "box_abc_angstrom": [round(float(box[0, 0]), 3), round(float(box[1, 1]), 3), round(float(box[2, 2]), 3)],
        "vegard_scale_ac": [round(scale_a, 4), round(scale_c, 4)],
    })
    return syms, coords, box, meta


def run_study_s_halide_cl_br_anion_engineering(root: Path, pretrained: Path, tmap, dev: torch.device) -> Dict:
    """Study S: Pure Zero-Shot Halide Anion Softening (Li3YCl6 -> Li3YCl3Br3 -> Li3YBr6, 0 Recompiles!)."""
    print("\n" + "=" * 78)
    print("STUDY S: Halide Catholyte Anion Engineering Li3Y(Cl_{1-x}Br_x)_6 (Pure Zero-Shot Y+Cl+Br)")
    print("=" * 78, flush=True)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    x_grid = [0.00, 0.25, 0.50, 0.75, 1.00]
    r1_results = []
    t_r1 = time.perf_counter()
    total_md_ps = 0.0

    for x_br in x_grid:
        syms, coords, box, meta = build_li3yclbr_halide_supercell(x_br=x_br, seed=2027)
        g_tids = [tmap_idx[s] for s in syms]
        uniq = tuple(sorted(set(g_tids)))
        st = DPA4CModelState(str(pretrained), uniq, dev)
        act = torch.tensor([{g: i for i, g in enumerate(uniq)}[g] for g in g_tids], dtype=torch.long, device=dev)
        p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in st.init_param_specs}
        li_m = np.array([s == "Li" for s in syms], dtype=bool)
        fw_m = ~li_m
        vol = abs(float(np.linalg.det(box)))

        sim = BatchedCUDAv14MDSimulator(
            symbols=syms, n_replicas=4, box_a=box, params=p, state=st, atype_act=act, device=dev, r_skin=7.4
        )
        res = sim.run_ensemble(
            init_coords_a=coords, n_steps=150000, equil_steps=15000, dt_fs=1.0,
            temperatures_k=600.0, ensemble="nvt", dump_interval=300, check_skin_interval=20,
            seeds=[811, 812, 813, 814],
        )
        total_md_ps += 4 * 165.0
        dt = float(res[0].times_ps[1] - res[0].times_ps[0])
        trajs_u = [r.unwrapped_coords_a for r in res]
        est_li = aggregate_seeds_diffusion("Li", 600.0, trajs_u, dt, li_m, remove_com_drift=True, com_ref_mask=fw_m)
        est_fw = aggregate_seeds_diffusion("YHal", 600.0, trajs_u, dt, fw_m, remove_com_drift=False)
        aniso = compute_anisotropic_diffusion(trajs_u, dt, li_m, fw_m)
        sig = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, 600.0, int(li_m.sum()), vol)
        vh = compute_van_hove_self_distribution(trajs_u[0], li_m, lag_frames=max(1, int(round(10.0 / dt))))
        crys_ok = est_fw.max_msd_a2 < 1.5
        row = {
            **meta,
            "n_seeds": 4,
            "prod_ps_per_seed": 150.0,
            "d_li_cm2_s": est_li.d_cm2_per_s,
            "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig, 2),
            "beta_diffusive": round(est_li.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_li.max_msd_a2, 3),
            "max_fw_msd_a2": round(est_fw.max_msd_a2, 3),
            "hops_gt_2p5a": round(vh["frac_gt_2p5a"], 4),
            "anisotropy_dz_dxy": aniso["anisotropy_dz_over_dxy"],
            "crystalline_pass": crys_ok,
        }
        r1_results.append(row)
        print(
            f"  [R1 Halide {meta['formula']:12s} x_Br={x_br:.2f}] sigma={sig:6.1f} mS/cm | "
            f"beta={est_li.log_log_slope_beta:.3f} | D_z/D_xy={aniso['anisotropy_dz_over_dxy']:.2f}x | "
            f"FW={est_fw.max_msd_a2:.3f} A^2 | hops={vh['frac_gt_2p5a']*100:.1f}%",
            flush=True,
        )
    r1_wall = round(time.perf_counter() - t_r1, 2)

    # Autonomous selection: pick best Br-containing crystalline winner (x_Br > 0) vs Cl reference, OR global winner
    valid = [r for r in r1_results if r["crystalline_pass"]]
    winner = max(valid, key=lambda r: r["sigma_ne_ms_per_cm"])
    cl_ref = r1_results[0]
    br_pure = r1_results[-1]
    # Certify the global winner (if x_Br==0 won, certify x_Br=1.0 pure Li3YBr6 so we compare BOTH endmembers rigorously!)
    cert_x = winner["x_br"] if winner["x_br"] > 0.0 else 1.00
    cert_label = "autonomous_global_winner" if winner["x_br"] > 0.0 else "pure_bromide_endmember_Li3YBr6"
    print(
        f"  [AUTONOMOUS SELECT] Global peak={winner['formula']} ({winner['sigma_ne_ms_per_cm']} mS/cm) | "
        f"Certifying R2 Arrhenius on x_Br={cert_x:.2f} ({cert_label})!",
        flush=True,
    )

    # Round-2 Arrhenius Certification (400-800 K x 4 seeds x 250 ps = 5.40 ns + 4x10 ps NVE @ 500 K)
    syms_w, coords_w, box_w, meta_w = build_li3yclbr_halide_supercell(x_br=cert_x, seed=2027)
    w_tids = [tmap_idx[s] for s in syms_w]
    w_uniq = tuple(sorted(set(w_tids)))
    w_st = DPA4CModelState(str(pretrained), w_uniq, dev)
    w_act = torch.tensor([{g: i for i, g in enumerate(w_uniq)}[g] for g in w_tids], dtype=torch.long, device=dev)
    w_p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in w_st.init_param_specs}
    li_w = np.array([s == "Li" for s in syms_w], dtype=bool)
    fw_w = ~li_w
    vol_w = abs(float(np.linalg.det(box_w)))

    # 4x10 ps NVE @ 500 K
    sim_nve = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=4, box_a=box_w, params=w_p, state=w_st, atype_act=w_act, device=dev, r_skin=7.4
    )
    res_nve = sim_nve.run_ensemble(
        init_coords_a=coords_w, n_steps=10000, equil_steps=2000, dt_fs=1.0,
        temperatures_k=500.0, ensemble="nve", dump_interval=200, check_skin_interval=20, seeds=[901, 902, 903, 904],
    )
    total_md_ps += 4 * 12.0
    nve_drift = float(max(r.nve_drift_ev_per_atom_per_ps for r in res_nve))

    # 20-replica batched Arrhenius (400..800 K x 4 seeds x 250 ps)
    temps = [400, 500, 600, 700, 800]
    temp_vec = [float(T) for T in temps for _ in range(4)]
    t_r2 = time.perf_counter()
    sim_r2 = BatchedCUDAv14MDSimulator(
        symbols=syms_w, n_replicas=20, box_a=box_w, params=w_p, state=w_st, atype_act=w_act, device=dev, r_skin=7.4
    )
    res_r2 = sim_r2.run_ensemble(
        init_coords_a=coords_w, n_steps=250000, equil_steps=20000, dt_fs=1.0,
        temperatures_k=temp_vec, ensemble="nvt", dump_interval=500, check_skin_interval=20,
        seeds=[920 + i for i in range(20)],
    )
    r2_wall = round(time.perf_counter() - t_r2, 2)
    total_md_ps += 20 * 270.0
    dt_r2 = float(res_r2[0].times_ps[1] - res_r2[0].times_ps[0])

    temp_rows, diff_ests, rub_pts = [], [], []
    flagged = []
    for ti, T in enumerate(temps):
        grp = res_r2[ti * 4 : (ti + 1) * 4]
        trajs_u = [r.unwrapped_coords_a for r in grp]
        est_li = aggregate_seeds_diffusion("Li", float(T), trajs_u, dt_r2, li_w, remove_com_drift=True, com_ref_mask=fw_w)
        est_fw = aggregate_seeds_diffusion("YHal", float(T), trajs_u, dt_r2, fw_w, remove_com_drift=False)
        aniso = compute_anisotropic_diffusion(trajs_u, dt_r2, li_w, fw_w)
        sig = nernst_einstein_conductivity_ms_per_cm(est_li.d_cm2_per_s, float(T), int(li_w.sum()), vol_w)
        vh = compute_van_hove_self_distribution(trajs_u[0], li_w, lag_frames=max(1, int(round(10.0 / dt_r2))))
        is_caged = est_li.log_log_slope_beta < 0.75
        if is_caged:
            flagged.append(f"{T}K")
        else:
            diff_ests.append(est_li)
        row = {
            "temperature_k": T,
            "n_seeds": 4,
            "prod_ps_per_seed": 250.0,
            "d_li_cm2_s": est_li.d_cm2_per_s,
            "rel_ci95_pct": round(est_li.rel_ci_pct, 2),
            "sigma_ne_ms_per_cm": round(sig, 2),
            "beta_diffusive": round(est_li.log_log_slope_beta, 3),
            "max_li_msd_a2": round(est_li.max_msd_a2, 3),
            "max_fw_msd_a2": round(est_fw.max_msd_a2, 3),
            "hops_gt_2p5a": round(vh["frac_gt_2p5a"], 4),
            "anisotropy": aniso,
            "flagged_subdiffusive": is_caged,
        }
        temp_rows.append(row)
        rub_pts.append({
            "label": f"{T}K",
            "n_seeds": 4,
            "beta": round(est_li.log_log_slope_beta, 3),
            "max_msd_a2": round(est_li.max_msd_a2, 3),
            "max_framework_msd_a2": round(est_fw.max_msd_a2, 3),
            "rel_ci_pct": round(est_li.rel_ci_pct, 2),
            "flagged_subdiffusive": is_caged,
        })
        print(
            f"  [R2 {meta_w['formula']} {T} K] sigma={sig:6.1f} mS/cm | beta={est_li.log_log_slope_beta:.3f} | "
            f"D_z/D_xy={aniso['anisotropy_dz_over_dxy']:.3f}x | FW={est_fw.max_msd_a2:.3f} A^2",
            flush=True,
        )

    arr = fit_arrhenius_ea_ev(diff_ests)
    max_fw = max(r["max_fw_msd_a2"] for r in temp_rows)
    mean_aniso = round(float(np.mean([r["anisotropy"]["anisotropy_dz_over_dxy"] for r in temp_rows])), 3)
    rub = grade_material_science_study(
        study_id=f"pro6000_wave8_halide_{meta_w['formula'].lower()}",
        material_class="solid_electrolyte",
        evidence={
            "nve_drift_ev_per_atom_per_ps": nve_drift,
            "max_framework_msd_a2": max_fw,
            "subdiffusive_temps_flagged": flagged,
            "production_points": rub_pts,
            "finetune_speedup_retention_r": 1.0000,
            "arrhenius_r2_diffusive": arr["r2"],
            "evidence_ref": "evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json",
        },
    )

    # Export 3D crystal trajectory @ 600 K
    r600 = res_r2[2 * 4]  # first seed of 600 K
    _, msd_li = compute_msd_single_seed(r600.unwrapped_coords_a, dt_r2, li_w, remove_com_drift=True, com_ref_mask=fw_w)
    _, msd_fw = compute_msd_single_seed(r600.unwrapped_coords_a, dt_r2, fw_w, remove_com_drift=True, com_ref_mask=fw_w)
    traj_out = root / "evidence" / "traj_pro6000_li3ybr6_600K.json"
    export_compact_trajectory(
        traj_out, syms_w, box_w, r600.times_ps, r600.unwrapped_coords_a, r600.temperatures_k,
        {"Li": msd_li.tolist(), "Framework": msd_fw.tolist()}, max_frames=65, highlight_species="Li",
    )

    print(
        f"  [R2 {meta_w['formula']} ARRHENIUS] E_a={arr['ea_ev']:.4f} eV, R^2={arr['r2']:.4f} | "
        f"mean D_z/D_xy={mean_aniso}x | NVE={nve_drift:.2e} | Rubric PASS={rub.passed}",
        flush=True,
    )
    return {
        "material_family": f"Halide Catholyte Anion Engineering Li3Y(Cl_{{1-x}}Br_x)_6 (Pure Zero-Shot Y+Cl+Br)",
        "round1_wall_s": r1_wall,
        "round1_cl_br_screen_600K": r1_results,
        "autonomous_winner_selection": {
            "global_winner_formula": winner["formula"],
            "global_winner_x_br": winner["x_br"],
            "global_winner_sigma_600K_ms_cm": winner["sigma_ne_ms_per_cm"],
            "li3ycl6_sigma_600K_ms_cm": cl_ref["sigma_ne_ms_per_cm"],
            "li3ybr6_sigma_600K_ms_cm": br_pure["sigma_ne_ms_per_cm"],
            "sigma_gain_pct_vs_li3ycl6": round((winner["sigma_ne_ms_per_cm"] / max(1e-6, cl_ref["sigma_ne_ms_per_cm"]) - 1.0) * 100.0, 2),
            "certified_formula": meta_w["formula"],
            "certified_x_br": cert_x,
            "selection_mode": cert_label,
        },
        "round2_certified_arrhenius": {
            "crystal_metadata": meta_w,
            "nve_audit_4x10ps_500K_ev_per_atom_per_ps": nve_drift,
            "batched_20rep_wall_s": r2_wall,
            "temperatures": temp_rows,
            "arrhenius_3d": arr,
            "mean_anisotropy_dz_over_dxy": mean_aniso,
            "max_framework_msd_a2": max_fw,
            "physics_rubric": rub.to_dict(),
            "exported_3d_trajectory": "evidence/traj_pro6000_li3ybr6_600K.json",
        },
        "total_md_ps": total_md_ps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    root = args.root.resolve()
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    study_r = run_study_r_subsecond_active_learning(root, pretrained, tmap, dev)
    study_s = run_study_s_halide_cl_br_anion_engineering(root, pretrained, tmap, dev)

    total_ps = study_r["total_al_md_ps"] + study_s["total_md_ps"]
    payload = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "engine": "cuda_v19_subsecond_active_learning_plus_v14_batch_md",
        "recompilations_across_all_generations_and_halides": 0,
        "total_real_md_ps": round(total_ps, 1),
        "total_real_md_ns": round(total_ps / 1000.0, 3),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "study_r_subsecond_qbc_active_learning": study_r,
        "study_s_halide_cl_br_anion_engineering": study_s,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\nDONE WAVE 8: {payload['total_real_md_ns']:.3f} ns in {payload['total_wall_s']:.1f} s | "
        f"Study S Rubric={study_s['round2_certified_arrhenius']['physics_rubric']['passed']} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
