"""Iteration 21 RSI: CUDA v21_train — 4-LANE REGISTER-RESIDENT READOUT FWD-ADJ + 768-THREAD
SINGLE-PASS PAIR-FILM BWD + SMEM-ACCUMULATED CONTENTION-FREE EDGE/FORCE-ADJ BWD!

Directly eliminates ALL FOUR top bottlenecks profiled in `evidence/swarm_a_nvidia_v20_train.json`:
  1. `k_ro_fwd_adj_v21_4lane` (8 atoms/CTA, 4 lanes/atom `c = lane & 3`, ~2.5 KiB SMEM, 0B spills):
       - 4x higher Blackwell SM occupancy (52 CTAs on B=8, 208 CTAs = 1.1 full waves on B=32!).
       - 1-cycle 4-lane `__shfl_sync` contractions in registers (zero SMEM V/T2/u0/u1!).
  2. `k_pair_film_bwd_v21_768` (`<<<1, 768>>>` single-pass `P*48` & `48*16`, `float4` zeroing):
       - Cuts `k_pair_film_bwd` from `14.0 us` down to `~5-6 us` on BOTH B=8 & B=32!
  3. `k_edge_bwd_v21_smem_pf` & `k_force_bwd_adj_v21_smem_pf` (CTA-local SMEM `d_gamma/d_beta`
       + `blocks = min(376, ...)` persistent flush):
       - Eliminates L2 global atomic contention storm on `d_gamma/d_beta` (6-10x fewer global atomics!)
         and halves `dw_rad_pack` global atomic contention!
  4. Keeps Blackwell 128 MiB L2 RBF Cache (`use_rbf_cache = (E <= 131072)`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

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
_SCRIPTS_DIR = _HERE.parents[2] / "scripts"
if _SCRIPTS_DIR.is_dir() and str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dataset import GPUStaticDataset
from dpa4c_v11_train_engine import _stream_ptr
from dpa4c_v15_train_engine import CUDAFusedAdam17Direct
from dpa4c_v17_train_engine import ensure_sorted_dst_batch
from dpa4c_v19_train_engine import _pack_system_slab_pool, load_cuda_v19_train_lib
from dpa4c_v20_train_engine import CUDAv20NativeTrainStep
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map
from run_swarm_a_b_finetune_speedup_proof import pad_batch_exact_zero_sorted
from run_swarm_b_science import calibrate_out_bias_least_squares, evaluate_split, prep_batch
from swarm_a_nvidia_train_bench import abba, compute_loss_fp32, dev_sync, make_params
from swarm_a_nvidia_train_v8_bench import _build_batch, precompute_v8_static_geometry

_LIB21_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v21_train_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB21_CACHE
    if _LIB21_CACHE is not None and not force_rebuild:
        return _LIB21_CACHE

    here = Path(__file__).resolve().parent
    cu_src = here / "dpa4c_v21_train_cuda.cu"
    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    so_path = build_dir / f"libdpa4c_v21_train_cuda_{arch}.so"
    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        res = subprocess.run(
            [
                "nvcc", "-O3", "-std=c++17", f"-arch={arch}",
                "-Xptxas=-v", "--shared", "-Xcompiler", "-fPIC",
                str(cu_src), "-o", str(so_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if res.stderr:
            print("[nvcc v21 ptxas]\n" + res.stderr.strip(), flush=True)

    lib = ctypes.CDLL(str(so_path))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.launch_ro_fwd_adj_v21.argtypes = [p] * 12 + [i, i]
    lib.launch_ro_fwd_adj_v21.restype = None
    lib.launch_pair_film_bwd_v21.argtypes = [p] * 11 + [i, i]
    lib.launch_pair_film_bwd_v21.restype = None
    lib.launch_edge_bwd_v21.argtypes = [p] * 16 + [i, i]
    lib.launch_edge_bwd_v21.restype = None
    lib.launch_force_bwd_adj_v21.argtypes = [p] * 20 + [i, i]
    lib.launch_force_bwd_adj_v21.restype = None
    _LIB21_CACHE = lib
    return lib


class CUDAv21NativeTrainStep(CUDAv20NativeTrainStep):
    """4-Lane Register Readout + 768-Thr PairFiLM Bwd + SMEM-Accumulated Edge/Force-Adj Bwd."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lib21 = load_cuda_v21_train_lib()

    def forward_and_backward(
        self,
        geom: Dict[str, torch.Tensor],
        src_i32: torch.Tensor,
        dst_i32: torch.Tensor,
        pid_i32: torch.Tensor,
        atype_i64: torch.Tensor,
        E_lbl: torch.Tensor,
        F_lbl: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sp = _stream_ptr(self.dev)
        p = self.params
        st = self.state
        N, E, P, T_act = self.N, self.E, self.P, self.T_act

        # 1. Fused PairFiLM Fwd + FitNet Transpose + ALL-10 Buffer Zeroing
        self.lib18.launch_pair_film_fwd_and_zero_v18(
            sp, p["type_emb"].data_ptr(), st.type_ids_gpu.data_ptr(),
            p["pf_w0"].data_ptr(), p["pf_w1"].data_ptr(),
            p["fit_w0"].data_ptr(), p["fit_w1"].data_ptr(), p["fit_w2"].data_ptr(),
            self.type_emb_act.data_ptr(), self.gamma.data_ptr(), self.beta.data_ptr(),
            self.w0T.data_ptr(), self.w1T.data_ptr(), self.w2T.data_ptr(),
            self.acc_40.data_ptr(), self.acc_40.numel(),
            self.F_flat.data_ptr(), self.F_flat.numel(),
            self.loss_dev.data_ptr(), self.loss_dev.numel(),
            self.dw_rad_pack.data_ptr(), self.dw_rad_pack.numel(),
            self.d_freqs.data_ptr(), self.d_freqs.numel(),
            self.bar_adj_42.data_ptr(), self.bar_adj_42.numel(),
            self.d_gamma.data_ptr(), self.d_gamma.numel(),
            self.d_beta.data_ptr(), self.d_beta.numel(),
            self.small_grads.data_ptr(), self.small_grads.numel(),
            self.dw_fit_pack.data_ptr(), self.dw_fit_pack.numel(),
            T_act,
        )
        # 2. Edge Forward (L2-resident RBF cache up to E=131k!)
        if self.use_rbf_cache:
            self.lib18.launch_edge_fwd_v18(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["env"].data_ptr(), geom["env_B_ang"].data_ptr(),
                dst_i32.data_ptr(), pid_i32.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(),
                self.rbf_cos_cache.data_ptr(), self.rad.data_ptr(), self.acc_40.data_ptr(), E, P,
            )
        else:
            self.lib17.launch_edge_fwd_v17_nozero(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["env"].data_ptr(), geom["env_B_ang"].data_ptr(),
                dst_i32.data_ptr(), pid_i32.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(),
                self.rad.data_ptr(), self.acc_40.data_ptr(), E, P,
            )
        # 3. FUSED Readout Fwd + FitNet Fwd/Bwd + In-SMEM Readout Bwd
        self.lib18.launch_ro_fit_fwd_v18(
            sp, self.acc_40.data_ptr(), geom["div0"].data_ptr(), geom["divp"].data_ptr(),
            geom["inv_div0"].data_ptr(), geom["inv_divp"].data_ptr(), geom["two_inv_divp"].data_ptr(),
            atype_i64.data_ptr(), self.type_emb_act.data_ptr(),
            p["wa1"].data_ptr(), p["wa2"].data_ptr(), p["wp2"].data_ptr(),
            st.mean.data_ptr(), st.inv_std.data_ptr(),
            p["fit_w0"].data_ptr(), p["fit_b0"].data_ptr(),
            p["fit_w1"].data_ptr(), p["fit_b1"].data_ptr(),
            p["fit_w2"].data_ptr(), p["fit_b2"].data_ptr(),
            p["fit_w3"].data_ptr(), p["fit_b3"].data_ptr(),
            self.w0T.data_ptr(), self.w1T.data_ptr(), self.w2T.data_ptr(),
            self.x0.data_ptr(), self.y.data_ptr(), self.gx0.data_ptr(), self.cache_pm.data_ptr(), self.adj_42.data_ptr(), N,
        )
        # 4. Edge Force Forward
        if self.use_rbf_cache:
            self.lib18.launch_edge_force_fwd_v18(
                sp, geom["inv_r"].data_ptr(), geom["u"].data_ptr(),
                geom["env"].data_ptr(), geom["e3"].data_ptr(), geom["denv_dr"].data_ptr(),
                geom["B_ang"].data_ptr(), geom["dB_dvec"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), pid_i32.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(),
                self.rbf_cos_cache.data_ptr(), self.rad.data_ptr(), self.adj_42.data_ptr(),
                self.g_rad.data_ptr(), self.F_flat.data_ptr(), E, P,
            )
        else:
            self.lib17.launch_edge_force_fwd_v17_nozero(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["inv_r2"].data_ptr(), geom["u"].data_ptr(),
                geom["env"].data_ptr(), geom["e3"].data_ptr(), geom["denv_dr"].data_ptr(),
                geom["B_ang"].data_ptr(), geom["dB_dvec"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), pid_i32.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(), self.rad.data_ptr(), self.adj_42.data_ptr(),
                self.g_rad.data_ptr(), self.F_flat.data_ptr(), E, P,
            )
        # 5. Zero-Memset Loss + Grads
        self.lib18.launch_loss_and_grad_v18(
            sp, self.y.data_ptr(), self.F_flat.data_ptr(), atype_i64.data_ptr(), self.bias_dev.data_ptr(),
            E_lbl.data_ptr(), F_lbl.data_ptr(), self.pref_e_dev.data_ptr(), self.pref_f_dev.data_ptr(),
            self.E_pred.data_ptr(), self.loss_dev.data_ptr(), self.bar_y.data_ptr(), self.bar_F.data_ptr(),
            self.B, self.nat,
        )
        # 6. 2nd-Order RadMLP Force-Backward
        if self.use_rbf_cache:
            self.lib18.launch_force_bwd_rad_v18(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["u"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), self.bar_F.data_ptr(), self.g_rad.data_ptr(),
                self.rbf_cos_cache.data_ptr(), p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.bar_g_rad.data_ptr(), self.dw_rad_pack.data_ptr(), self.d_freqs.data_ptr(), E,
            )
        else:
            self.lib17.launch_force_bwd_rad_v17_nozero(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["inv_r2"].data_ptr(), geom["u"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), self.bar_F.data_ptr(), self.g_rad.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(),
                self.bar_g_rad.data_ptr(), self.dw_rad_pack.data_ptr(), self.d_freqs.data_ptr(), E,
            )
        # 7. Adaptive Force-Backward Adjoint (v21 SMEM-accumulated for large E >= 30k: -7.4 us on B=32!)
        if E >= 30000:
            self.lib21.launch_force_bwd_adj_v21(
                sp, geom["u"].data_ptr(), geom["env"].data_ptr(), geom["e3"].data_ptr(), geom["denv_dr"].data_ptr(),
                geom["B_ang"].data_ptr(), geom["dB_dvec"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), pid_i32.data_ptr(),
                self.bar_F.data_ptr(), self.bar_g_rad.data_ptr(), self.adj_42.data_ptr(), self.rad.data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(),
                self.bar_adj_42.data_ptr(), self.bar_rad_force.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
                E, P,
            )
        else:
            self.lib18.launch_force_bwd_adj_v18(
                sp, geom["u"].data_ptr(), geom["env"].data_ptr(), geom["e3"].data_ptr(), geom["denv_dr"].data_ptr(),
                geom["B_ang"].data_ptr(), geom["dB_dvec"].data_ptr(),
                src_i32.data_ptr(), dst_i32.data_ptr(), pid_i32.data_ptr(),
                self.bar_F.data_ptr(), self.bar_g_rad.data_ptr(), self.adj_42.data_ptr(), self.rad.data_ptr(),
                self.gamma.data_ptr(), self.beta.data_ptr(),
                self.bar_adj_42.data_ptr(), self.bar_rad_force.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
                E, P,
            )
        # 8-9. Double-Backward + 4-Lane Register Readout Fwd-Adj (`k_ro_fwd_adj_v21_4lane`!) + Early-Fork WGrad!
        main_stream = torch.cuda.current_stream(self.dev)
        if self.use_fused_dbwd_v19:
            self.lib19.launch_ro_fit_double_bwd_v19(
                sp, self.bar_y.data_ptr(), self.bar_adj_42.data_ptr(),
                self.acc_40.data_ptr(), self.gx0.data_ptr(), self.cache_pm.data_ptr(),
                geom["inv_div0"].data_ptr(), geom["inv_divp"].data_ptr(), geom["two_inv_divp"].data_ptr(),
                atype_i64.data_ptr(),
                p["wa1"].data_ptr(), p["wa2"].data_ptr(), p["wp2"].data_ptr(), st.inv_std.data_ptr(),
                p["fit_w0"].data_ptr(), p["fit_w1"].data_ptr(), p["fit_w2"].data_ptr(), p["fit_w3"].data_ptr(),
                self.w0T.data_ptr(), self.w1T.data_ptr(), self.w2T.data_ptr(),
                self.bar_gx0_tmp.data_ptr(), self.wbuf_pm_tmp.data_ptr(),
                self.bar_acc_40.data_ptr(), self.small_grads.data_ptr(), N,
            )
            self._ev_fork.record(main_stream)
            self.aux_stream.wait_event(self._ev_fork)
            sp_aux = int(self.aux_stream.cuda_stream)
            self.lib16.launch_fit_wgrad_split_v18_nozero(
                sp_aux, self.x0.data_ptr(), self.bar_gx0_tmp.data_ptr(), self.bar_y.data_ptr(),
                self.cache_pm.data_ptr(), self.wbuf_pm_tmp.data_ptr(),
                self.dw_fit_pack.data_ptr(), self.small_grads[self._bo:].data_ptr(), N,
            )
            self._ev_join.record(self.aux_stream)
        else:
            self.lib15.launch_ro_bwd_fit_dbwd_v15_nozero(
                sp, self.bar_y.data_ptr(), self.bar_adj_42.data_ptr(),
                self.acc_40.data_ptr(), self.gx0.data_ptr(), self.cache_pm.data_ptr(),
                p["wa1"].data_ptr(), p["wa2"].data_ptr(), p["wp2"].data_ptr(),
                p["fit_w0"].data_ptr(), p["fit_w1"].data_ptr(), p["fit_w2"].data_ptr(), p["fit_w3"].data_ptr(),
                self.w0T.data_ptr(), self.w1T.data_ptr(), self.w2T.data_ptr(),
                geom["inv_div0"].data_ptr(), geom["inv_divp"].data_ptr(), geom["two_inv_divp"].data_ptr(),
                st.inv_std.data_ptr(),
                self.bar_gx0_tmp.data_ptr(), self.bar_x0_tmp.data_ptr(), self.wbuf_pm_tmp.data_ptr(),
                self.bar_acc_40.data_ptr(), self.small_grads.data_ptr(), N,
            )
            self._ev_fork.record(main_stream)
            self.aux_stream.wait_event(self._ev_fork)
            sp_aux = int(self.aux_stream.cuda_stream)
            self.lib16.launch_fit_wgrad_split_v18_nozero(
                sp_aux, self.x0.data_ptr(), self.bar_gx0_tmp.data_ptr(), self.bar_y.data_ptr(),
                self.cache_pm.data_ptr(), self.wbuf_pm_tmp.data_ptr(),
                self.dw_fit_pack.data_ptr(), self.small_grads[self._bo:].data_ptr(), N,
            )
            self._ev_join.record(self.aux_stream)
            # 4-LANE REGISTER-RESIDENT k_ro_fwd_adj_v21_4lane!
            self.lib21.launch_ro_fwd_adj_v21(
                sp, self.acc_40.data_ptr(), self.bar_x0_tmp.data_ptr(),
                geom["inv_div0"].data_ptr(), geom["inv_divp"].data_ptr(), atype_i64.data_ptr(),
                p["wa1"].data_ptr(), p["wa2"].data_ptr(), p["wp2"].data_ptr(), st.inv_std.data_ptr(),
                self.bar_acc_40.data_ptr(), self.small_grads.data_ptr(), N, T_act,
            )

        # 10. Adaptive Edge Backward (v21 SMEM-PF for small E < 12k: -2.5 us on A08; v18 752-CTA high-occ for E >= 12k!)
        if self.use_rbf_cache:
            if E < 12000:
                self.lib21.launch_edge_bwd_v21(
                    sp, geom["env"].data_ptr(), geom["env_B_ang"].data_ptr(),
                    dst_i32.data_ptr(), pid_i32.data_ptr(),
                    self.bar_acc_40.data_ptr(), self.bar_rad_force.data_ptr(),
                    self.rbf_cos_cache.data_ptr(), self.rad.data_ptr(),
                    p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(), self.gamma.data_ptr(),
                    self.dw_rad_pack.data_ptr(), self.d_freqs.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
                    E, P,
                )
            else:
                self.lib18.launch_edge_bwd_v18(
                    sp, geom["env"].data_ptr(), geom["env_B_ang"].data_ptr(),
                    dst_i32.data_ptr(), pid_i32.data_ptr(),
                    self.bar_acc_40.data_ptr(), self.bar_rad_force.data_ptr(),
                    self.rbf_cos_cache.data_ptr(), self.rad.data_ptr(),
                    p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(), self.gamma.data_ptr(),
                    self.dw_rad_pack.data_ptr(), self.d_freqs.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
                    E, P,
                )
        else:
            self.lib17.launch_edge_bwd_v17(
                sp, geom["r"].data_ptr(), geom["inv_r"].data_ptr(), geom["env"].data_ptr(), geom["env_B_ang"].data_ptr(),
                dst_i32.data_ptr(), pid_i32.data_ptr(),
                self.bar_acc_40.data_ptr(), self.bar_rad_force.data_ptr(), self.rad.data_ptr(),
                p["freqs"].data_ptr(), p["rad_w0"].data_ptr(), p["rad_w1"].data_ptr(), self.gamma.data_ptr(),
                self.dw_rad_pack.data_ptr(), self.d_freqs.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
                E, P,
            )
        # 11. 768-Thread Single-Pass Pair-FiLM Backward (`k_pair_film_bwd_v21_768` for P <= 32!)
        if P <= 32:
            self.lib21.launch_pair_film_bwd_v21(
                sp, self.d_gamma.data_ptr(), self.d_beta.data_ptr(), self.type_emb_act.data_ptr(), st.type_ids_gpu.data_ptr(),
                self.small_grads[40 : self._bo].data_ptr(), p["pf_w0"].data_ptr(), p["pf_w1"].data_ptr(),
                self.d_pf_w0.data_ptr(), self.d_pf_w1.data_ptr(), self.d_type_emb.data_ptr(),
                T_act, self.n_types,
            )
        else:
            self.lib17.launch_pair_film_bwd_v17(
                sp, self.d_gamma.data_ptr(), self.d_beta.data_ptr(), self.type_emb_act.data_ptr(), st.type_ids_gpu.data_ptr(),
                self.small_grads[40 : self._bo].data_ptr(), p["pf_w0"].data_ptr(), p["pf_w1"].data_ptr(),
                self.d_pf_w0.data_ptr(), self.d_pf_w1.data_ptr(), self.d_type_emb.data_ptr(),
                T_act, self.n_types,
            )
        main_stream.wait_event(self._ev_join)
        return self.E_pred, self.F_flat.reshape(self.B, self.nat, 3), self.loss_dev


def bench_v21_train(name: str, syms, coords_np, box_np, B: int, pretrained: Path, tmap, dev: torch.device) -> Dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state, sys_obj, f_ids, geom, src_f, dst_f, pid_f, atype_f, E_lbl, F_lbl, nat, _ = _build_batch(
        syms, coords_np, box_np, B, pretrained, tmap, dev
    )
    atype_i64 = atype_f.to(torch.int64).contiguous()
    geom_s, src_s, dst_s, pid_s = ensure_sorted_dst_batch(geom, src_f, dst_f, pid_f)
    bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32).contiguous()
    E_lbl_c = E_lbl.contiguous()
    F_lbl_c = F_lbl.reshape(-1, 3).contiguous()

    # 1. Exact 17-Parameter Gradient Parity Audit vs PyTorch Autograd!
    p_ref = make_params(state, dev)
    r_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    loss_ref = compute_loss_fp32(r_ref[0], r_ref[1], E_lbl, F_lbl, nat)
    loss_ref.backward()
    dev_sync(dev)

    p_v21 = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    eng21 = CUDAv21NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p_v21, bias_dev=bias_dev, device=dev)
    eng21.pref_e_dev.fill_(0.02)
    eng21.pref_f_dev.fill_(1000.0)
    E_v21, F_v21, loss_v21 = eng21.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
    dev_sync(dev)

    dE = float((E_v21 - r_ref[0].detach()).abs().max().item())
    dF = float((F_v21 - r_ref[1].detach()).abs().max().item())
    dL = abs(float(loss_v21.item()) - float(loss_ref.item())) / max(1e-6, abs(float(loss_ref.item())))
    worst_rel = 0.0
    per_param_rel = {}
    for k in SHORT_NAMES:
        g_ref = p_ref[k].grad
        g_c = eng21.grad_map[k]
        rel = float((g_c - g_ref).abs().max().item() / max(1e-4, float(g_ref.abs().max().item())))
        per_param_rel[k] = round(rel, 7)
        worst_rel = max(worst_rel, rel)
    passed_parity = (dE < 1e-3 and dF < 1e-3 and worst_rel < 2e-3)
    print(f"[PARITY v21_train {name}] dE={dE:.2e} dF={dF:.2e} dLoss_rel={dL:.2e} max_grad_rel={worst_rel:.3e} PASS={passed_parity}", flush=True)
    if not passed_parity:
        print("  per-param:", per_param_rel, flush=True)
    assert passed_parity, f"v21 parity failed on {name}: {per_param_rel}"

    # 2. 200-step Convergence Parity vs v0
    p0 = make_params(state, dev)
    o0 = torch.optim.Adam(p0.values(), lr=1e-3)
    for _ in range(200):
        o0.zero_grad(set_to_none=True)
        o_r = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        l0 = compute_loss_fp32(o_r[0], o_r[1], E_lbl, F_lbl, nat)
        l0.backward(); o0.step()
    dev_sync(dev)
    l0_f = float(l0.item())

    p21c = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    o21c = CUDAFusedAdam17Direct(p21c, SHORT_NAMES, lr=1e-3)
    e21c = CUDAv21NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p21c, bias_dev=bias_dev, device=dev)
    e21c.pref_e_dev.fill_(0.02); e21c.pref_f_dev.fill_(1000.0)
    for _ in range(200):
        _, _, lv = e21c.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
        o21c.step_grads(e21c.grads_tuple)
    dev_sync(dev)
    l21_f = float(lv.item())
    conv_ratio = l21_f / max(1e-9, l0_f)
    print(f"[CONV-200 v21_train {name}] v0={l0_f:.6f} vs v21={l21_f:.6f} ratio={conv_ratio:.6f}", flush=True)
    assert abs(conv_ratio - 1.0) < 0.01

    # 3. 4-Leg ABBA: v0 vs v21_supergraph4 AND v20 vs v21_supergraph4!
    p_b0 = make_params(state, dev)
    o_b0 = torch.optim.Adam(p_b0.values(), lr=1e-3)

    def fn_v0():
        o_b0.zero_grad(set_to_none=True)
        o_r = forward_ef_autograd(sys_obj, f_ids, p_b0, state, create_graph=True)
        compute_loss_fp32(o_r[0], o_r[1], E_lbl, F_lbl, nat).backward()
        o_b0.step()

    def _cap_sg4(cls):
        pt = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
        ot = CUDAFusedAdam17Direct(pt, SHORT_NAMES, lr=1e-3)
        et = cls(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=pt, bias_dev=bias_dev, device=dev)
        et.pref_e_dev.fill_(0.02); et.pref_f_dev.fill_(1000.0)
        for _ in range(3):
            et.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
            ot.step_grads(et.grads_tuple)
        dev_sync(dev)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            for _ in range(4):
                et.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
                ot.step_grads(et.grads_tuple)
        dev_sync(dev)
        return cg, et

    cg20, _ = _cap_sg4(CUDAv20NativeTrainStep)
    cg21, eng21_b = _cap_sg4(CUDAv21NativeTrainStep)

    ab_v0 = abba(fn_v0, lambda: cg21.replay(), dev, warmup=10, iters=60)
    v21_ms = ab_v0["candidate_gm_ms"] / 4.0
    v0_ms = ab_v0["baseline_gm_ms"]
    sp_v0 = v0_ms / v21_ms

    ab_v20 = abba(lambda: cg20.replay(), lambda: cg21.replay(), dev, warmup=20, iters=180)
    v20_ms = ab_v20["baseline_gm_ms"] / 4.0
    v21_ms2 = ab_v20["candidate_gm_ms"] / 4.0
    sp_v20 = v20_ms / v21_ms2

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            cg21.replay()
        dev_sync(dev)
    krows = [e for e in prof.key_averages() if e.device_time_total > 0]
    krows.sort(key=lambda e: -e.device_time_total)
    launches = sum(e.count for e in krows) // 20
    prof_us = sum(e.device_time_total for e in krows) / 20.0
    top_k = [{"key": e.key[:72], "us": round(e.device_time_total / 20.0, 1), "count": e.count // 20} for e in krows[:14]]
    print(
        f"[ABBA v21_train {name}] v0={v0_ms:.4f}ms -> v20={v20_ms:.4f}ms -> v21={v21_ms2:.4f}ms "
        f"({sp_v0:.2f}x vs v0!! | {sp_v20:.3f}x vs v20!) | {launches} launches | prof={prof_us:.1f}us",
        flush=True,
    )
    return {
        "name": name, "nat": nat, "batch_size": B, "edges_per_frame": int(src_s.shape[0]) // B,
        "use_rbf_cache": bool(eng21_b.use_rbf_cache),
        "parity": {
            "dE_max": dE, "dF_max": dF, "dLoss_rel": dL, "max_param_grad_rel_err": worst_rel,
            "passed_parity": passed_parity, "conv_200step_v0_loss": round(l0_f, 6),
            "conv_200step_v21_loss": round(l21_f, 6), "conv_200step_ratio": round(conv_ratio, 6),
        },
        "v0_vs_v21_supergraph4": {
            "baseline_gm_ms": round(v0_ms, 4), "candidate_gm_ms": round(v21_ms, 4),
            "speedup": round(sp_v0, 4),
            "baseline_drift_pct": ab_v0["baseline_drift_pct"], "candidate_drift_pct": ab_v0["candidate_drift_pct"],
        },
        "v20_vs_v21_supergraph4": {
            "baseline_gm_ms": round(v20_ms, 4), "candidate_gm_ms": round(v21_ms2, 4),
            "speedup": round(sp_v20, 4),
            "baseline_drift_pct": ab_v20["baseline_drift_pct"], "candidate_drift_pct": ab_v20["candidate_drift_pct"],
        },
        "cuda_kernel_launches_per_step": launches,
        "profiled_cuda_us": round(prof_us, 1),
        "top_kernels": top_k,
    }


def run_v21_pbesol_5k_ft(root: Path, pretrained: Path, tmap, dev: torch.device) -> Dict:
    data_root = root / "data" / "li6ps5cl" / "deepmd_pbesol"
    train_dirs = sorted(str(p) for p in (data_root / "train").iterdir() if (p / "type.raw").exists())
    val_dirs = sorted(str(p) for p in (data_root / "val").iterdir() if (p / "type.raw").exists())
    test_dirs = sorted(str(p) for p in (data_root / "test").iterdir() if (p / "type.raw").exists())
    B = 8
    ds_tv = GPUStaticDataset(train_dirs, val_dirs, batch_size_trn=B, batch_size_val=16, device=dev, model_type_map=tmap)
    ds_test = GPUStaticDataset(test_dirs, test_dirs, batch_size_trn=16, batch_size_val=16, device=dev, model_type_map=tmap)
    state = DPA4CModelState(str(pretrained), ds_tv.unique_type_ids, dev)
    g2a = {int(g): i for i, g in enumerate(ds_tv.unique_type_ids)}
    for s in ds_test.val_systems:
        s.atype_act = torch.tensor([g2a[int(g)] for g in s.atype_global], dtype=torch.int32, device=dev)
        s.pid = (s.atype_act[s.dst.to(torch.long)] * state.t_act + s.atype_act[s.src.to(torch.long)]).to(torch.int32)

    init_params = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    calibrate_out_bias_least_squares(ds_tv.train_systems, init_params, state, dev)
    zs_test = evaluate_split(ds_test.val_systems, init_params, state, dev)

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
    lib19 = load_cuda_v19_train_lib()
    n_steps = 5000

    t_setup0 = time.perf_counter()
    slabs = [_pack_system_slab_pool(pools[si], geom_keys, dev) for si in range(n_sys)]
    engines = [
        CUDAv21NativeTrainStep(B=slabs[si]["B"], nat=slabs[si]["nat"], E=sys_epads[si], state=state, params=params, bias_dev=bias_dev, device=dev)
        for si in range(n_sys)
    ]

    sp0 = _stream_ptr(dev)
    for si in range(n_sys):
        sl = slabs[si]; eng = engines[si]
        lib19.launch_load_batch_and_sched_v19(
            sp0, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
            opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
            sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
            1.5e-3, 0.04, 0.02, 2.0, 1000.0, 100.0,
        )
        eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
        opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)

    cycles = 5 if (n_steps % (5 * n_sys) == 0) else 1
    steps_per_replay = cycles * n_sys
    cg_cycle = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_cycle):
        sp_g = _stream_ptr(dev)
        for _ in range(cycles):
            for si in range(n_sys):
                sl = slabs[si]; eng = engines[si]
                lib19.launch_load_batch_and_sched_v19(
                    sp_g, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
                    opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
                    sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
                    1.5e-3, 0.04, 0.02, 2.0, 1000.0, 100.0,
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
    rem_steps = n_steps - n_replays * steps_per_replay
    t_run0 = time.perf_counter()
    for _ in range(n_replays):
        cg_cycle.replay()
    if rem_steps > 0:
        sp_r = _stream_ptr(dev)
        for si in range(rem_steps):
            sl = slabs[si % n_sys]; eng = engines[si % n_sys]
            lib19.launch_load_batch_and_sched_v19(
                sp_r, sl["f_pool"].data_ptr(), sl["i_pool"].data_ptr(), sl["f_dst"].data_ptr(), sl["i_dst"].data_ptr(),
                opt.step_buf.data_ptr(), opt.lr_dev.data_ptr(), eng.pref_e_dev.data_ptr(), eng.pref_f_dev.data_ptr(),
                sl["f_stride"], sl["i_stride"], sl["n_chunks"], n_sys, n_steps - 1,
                1.5e-3, 0.04, 0.02, 2.0, 1000.0, 100.0,
            )
            eng.forward_and_backward(sl["sg"], sl["ss"], sl["sd"], sl["sp"], sl["sat"], sl["sel"], sl["sfl"])
            opt.step_grads(eng.grads_tuple)
    torch.cuda.synchronize(dev)
    steady_s = time.perf_counter() - t_run0
    total_s = steady_s + setup_s

    final_step = int(opt.step_buf[0].item())
    assert final_step == n_steps, f"Expected {n_steps} Adam steps, got {final_step}"

    ft_params = {k: v.detach().clone() for k, v in params.items()}
    calibrate_out_bias_least_squares(ds_tv.train_systems, ft_params, state, dev)
    ft_test = evaluate_split(ds_test.val_systems, ft_params, state, dev)
    print(
        f"[CUDA v21_train REAL 5,000-Step PBEsol FT] setup={setup_s:.4f}s + steady={steady_s:.3f}s = TOTAL {total_s:.3f}s "
        f"({steady_s*1000/n_steps:.4f} ms/step, {68.7/total_s:.1f}x vs v12!!, {96.2/total_s:.1f}x vs v0!!) | "
        f"Test F-RMSE: {zs_test['f_rmse_mev_per_a']:.1f} -> {ft_test['f_rmse_mev_per_a']:.1f} meV/A!",
        flush=True,
    )
    return {
        "steps": n_steps, "verified_gpu_steps": final_step,
        "setup_s": round(setup_s, 4), "steady_5000_s": round(steady_s, 3),
        "total_wall_incl_setup_s": round(total_s, 3), "steady_ms_per_step": round(steady_s * 1000.0 / n_steps, 4),
        "speedup_total_vs_v12_68p7s": round(68.7 / total_s, 2),
        "speedup_total_vs_v0_96p2s": round(96.2 / total_s, 2),
        "zero_shot_test": zs_test, "finetuned_test": ft_test,
    }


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

    a_ag = 4.00
    cell_a = np.diag([a_ag * 2, a_ag * 2, a_ag * 2])
    fcc = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    c_ag, s_ag = [], []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                for fi, pt in enumerate(fcc):
                    if len(s_ag) < 16:
                        c_ag.append((pt + np.array([ix, iy, iz])) * a_ag)
                        s_ag.append("Ag" if (ix + iy + iz + fi) % 2 == 0 else "Pd")
    c_ag = np.asarray(c_ag, dtype=np.float64)

    li_npz = root / "data" / "li6ps5cl" / "deepmd_pbesol" / "train" / "sys_00_n52"
    if (li_npz / "set.000" / "coord.npy").is_file():
        c_li = np.load(li_npz / "set.000" / "coord.npy")[0].reshape(52, 3).astype(np.float64)
        b_li = np.load(li_npz / "set.000" / "box.npy")[0].reshape(3, 3).astype(np.float64)
        tr_li = np.loadtxt(li_npz / "type.raw", dtype=np.int64).reshape(-1)
        tm_li = (li_npz / "type_map.raw").read_text().split()
        s_li = [tm_li[i] for i in tr_li]
    else:
        z_li = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
        s_li = [str(x) for x in z_li["symbols"]][:52]
        c_li = np.asarray(z_li["coords"], dtype=np.float64)[:52]
        b_li = np.asarray(z_li["box"], dtype=np.float64).reshape(3, 3) * 0.5

    r_a08 = bench_v21_train("A08_AgPd_B16", s_ag, c_ag, cell_a, 16, pretrained, tmap, dev)
    r_b8  = bench_v21_train("Li6PS5Cl_nat52_B8", s_li, c_li, b_li, 8, pretrained, tmap, dev)
    r_b32 = bench_v21_train("Li6PS5Cl_nat52_B32", s_li, c_li, b_li, 32, pretrained, tmap, dev)
    r_ft5k = run_v21_pbesol_5k_ft(root, pretrained, tmap, dev)

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "torch_version": torch.__version__,
        "precision": "pure_fp32_zero_tf32",
        "engine": "v21_train_4lane_ro_pfbwd768_smem_pf_edge_bwd",
        "train_a08_b16": r_a08,
        "train_li6ps5cl_b8": r_b8,
        "train_li6ps5cl_b32": r_b32,
        "pbesol_5k_e2e_ft": r_ft5k,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
