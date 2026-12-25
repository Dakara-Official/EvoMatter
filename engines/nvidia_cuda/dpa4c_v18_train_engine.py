"""Iteration 16 RSI: CUDA v18_train — 13-KERNEL, ZERO-MEMSET, L2-RBF-CACHED, FUSED-READOUT+FITNET,
100% NATIVE CUDA Pure-IEEE-FP32 Training Engine (0 Triton / 0 cuBLAS / 0 Autograd / 0 Memsets / 0 JIT!).

Upgrades over CUDA v17.2 (117.2x B8 / 104.7x A08 / 83.6x B32, 26 launches, 1.25s 5k FT):
  1. `k_pair_film_fwd_and_zero_v18` (16 CTAs): fuses PairFiLM + w0T/w1T/w2T transpose + ALL-10 buffer zeroing
     -> ZERO cudaMemsetAsync launches (-10 launches, -7.1 us)!
  2. L2-resident `rbf_cos_cache[E, 32]` (`STG.128` once in `k_edge_fwd_v18`, `LDG.E.128` in 3 downstream kernels)
     -> eliminates 48 of 64 `sincosf` calls/edge (4x fewer SFU transcendentals!) via exact Clairaut identity!
  3. `k_ro_fit_fwd_v18<APB>`: fuses `k_ro_fwd + k_fit_fwd_bwd + k_ro_bwd` into ONE kernel (-2 launches, -10 us!),
     reusing `ROState` in SMEM with ZERO `x0`/`gx0` HBM readback!
  4. Zero-memset `launch_ro_fit_bwd_v15_nowgrad_nozero` + `split_n=16` `launch_fit_wgrad_split_v18_nozero` on `aux_stream`!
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
from dpa4c_v15_train_engine import CUDAFusedAdam17Direct, load_cuda_v15_train_lib
from dpa4c_v16_train_engine import load_cuda_v16_train_lib
from dpa4c_v17_train_engine import CUDAv17NativeTrainStep, ensure_sorted_dst_batch, load_cuda_v17_train_lib
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map
from run_swarm_a_b_finetune_speedup_proof import pad_batch_exact_zero_sorted
from run_swarm_b_science import calibrate_out_bias_least_squares, evaluate_split, prep_batch
from swarm_a_nvidia_train_bench import abba, compute_loss_fp32, dev_sync, make_params
from swarm_a_nvidia_train_v8_bench import _build_batch, precompute_v8_static_geometry

_LIB18_CACHE: Optional[ctypes.CDLL] = None


def load_cuda_v18_train_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB18_CACHE
    if _LIB18_CACHE is not None and not force_rebuild:
        return _LIB18_CACHE

    here = Path(__file__).resolve().parent
    cu_src = here / "dpa4c_v18_train_cuda.cu"
    build_dir = here / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ma, mi = torch.cuda.get_device_capability(0)
    arch = f"sm_{ma}{mi}"
    so_path = build_dir / f"libdpa4c_v18_train_cuda_{arch}.so"
    need_build = force_rebuild or (not so_path.is_file()) or (cu_src.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_src), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.launch_pair_film_fwd_and_zero_v18.argtypes = [p] * 14 + [p, i] * 10 + [i]
    lib.launch_edge_fwd_v18.argtypes = [p] * 15 + [i, i]
    lib.launch_ro_fit_fwd_v18.argtypes = [p] * 30 + [i]
    lib.launch_edge_force_fwd_v18.argtypes = [p] * 21 + [i, i]
    lib.launch_loss_and_grad_v18.argtypes = [p] * 13 + [i, i]
    lib.launch_force_bwd_rad_v18.argtypes = [p] * 15 + [i]
    lib.launch_force_bwd_adj_v18.argtypes = [p] * 20 + [i, i]
    lib.launch_edge_bwd_v18.argtypes = [p] * 16 + [i, i]
    for fn in (
        lib.launch_pair_film_fwd_and_zero_v18, lib.launch_edge_fwd_v18, lib.launch_ro_fit_fwd_v18,
        lib.launch_edge_force_fwd_v18, lib.launch_loss_and_grad_v18, lib.launch_force_bwd_rad_v18,
        lib.launch_force_bwd_adj_v18, lib.launch_edge_bwd_v18,
    ):
        fn.restype = None
    _LIB18_CACHE = lib
    return lib


class CUDAv18NativeTrainStep(CUDAv17NativeTrainStep):
    """14-Kernel Zero-Memset Adaptive-L2-RBF Fused-RO+FitNet Early-Fork-DAG Pure-FP32 Training Engine!"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lib18 = load_cuda_v18_train_lib()
        # Adaptive L2-RBF cache: wins on E <= 32768 (hot in L2, 4x fewer sincosf!);
        # for large E > 32768 (e.g. B=32, 72k edges), direct single-sincosf avoids 37 MB L2 cache pressure!
        self.use_rbf_cache = (self.E <= 32768)
        self.rbf_cos_cache = (
            torch.empty((self.E, 32), dtype=torch.float32, device=self.dev)
            if self.use_rbf_cache
            else None
        )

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
        """Launch ONLY 13 native CUDA kernels (+1 Direct Adam17 = 14 total, ZERO cudaMemsetAsync!)."""
        sp = _stream_ptr(self.dev)
        p = self.params
        st = self.state
        N, E, P, T_act = self.N, self.E, self.P, self.T_act

        # 1. Fused PairFiLM Fwd + 16-CTA FitNet Transpose + 111-CTA ALL-10 Buffer Zeroing (~2.5 us!)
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
        # 2. Edge Forward (Adaptive L2-RBF cache vs zero-cache direct sincosf)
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
        # 3. FUSED Readout Fwd + FitNet Fwd/Bwd + In-SMEM Readout Bwd (1 kernel instead of 3!)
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
        # 7. Zero-Memset Force-Backward Adjoint
        self.lib18.launch_force_bwd_adj_v18(
            sp, geom["u"].data_ptr(), geom["env"].data_ptr(), geom["e3"].data_ptr(), geom["denv_dr"].data_ptr(),
            geom["B_ang"].data_ptr(), geom["dB_dvec"].data_ptr(),
            src_i32.data_ptr(), dst_i32.data_ptr(), pid_i32.data_ptr(),
            self.bar_F.data_ptr(), self.bar_g_rad.data_ptr(), self.adj_42.data_ptr(), self.rad.data_ptr(),
            self.gamma.data_ptr(), self.beta.data_ptr(),
            self.bar_adj_42.data_ptr(), self.bar_rad_force.data_ptr(), self.d_gamma.data_ptr(), self.d_beta.data_ptr(),
            E, P,
        )
        # 8-9. Readout Bwd-Adj + FitNet Double-Bwd, then EARLY FORK FitNet WGrad onto aux_stream
        #      so FitNet WGrad overlaps concurrently with Readout Fwd-Adj + Edge Bwd + PairFiLM Bwd!
        main_stream = torch.cuda.current_stream(self.dev)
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

        # 10. Readout Fwd-Adj (runs concurrently with FitNet WGrad on aux_stream!)
        self.lib15.launch_ro_fwd_adj_v15_nozero(
            sp, self.acc_40.data_ptr(), self.bar_x0_tmp.data_ptr(),
            geom["inv_div0"].data_ptr(), geom["inv_divp"].data_ptr(), atype_i64.data_ptr(),
            p["wa1"].data_ptr(), p["wa2"].data_ptr(), p["wp2"].data_ptr(), st.inv_std.data_ptr(),
            self.bar_acc_40.data_ptr(), self.small_grads.data_ptr(), N, T_act,
        )
        # 11. Edge Backward (concurrent with FitNet WGrad!)
        if self.use_rbf_cache:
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
        # 12. Pair-FiLM Backward
        self.lib17.launch_pair_film_bwd_v17(
            sp, self.d_gamma.data_ptr(), self.d_beta.data_ptr(), self.type_emb_act.data_ptr(), st.type_ids_gpu.data_ptr(),
            self.small_grads[40 : self._bo].data_ptr(), p["pf_w0"].data_ptr(), p["pf_w1"].data_ptr(),
            self.d_pf_w0.data_ptr(), self.d_pf_w1.data_ptr(), self.d_type_emb.data_ptr(),
            T_act, self.n_types,
        )
        main_stream.wait_event(self._ev_join)
        return self.E_pred, self.F_flat.reshape(self.B, self.nat, 3), self.loss_dev


def bench_v18_train(name: str, syms, coords_np, box_np, B: int, pretrained: Path, tmap, dev: torch.device) -> Dict:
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

    p_v18 = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    eng18 = CUDAv18NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p_v18, bias_dev=bias_dev, device=dev)
    eng18.pref_e_dev.fill_(0.02)
    eng18.pref_f_dev.fill_(1000.0)
    E_v18, F_v18, loss_v18 = eng18.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
    dev_sync(dev)

    dE = float((E_v18 - r_ref[0].detach()).abs().max().item())
    dF = float((F_v18 - r_ref[1].detach()).abs().max().item())
    dL = abs(float(loss_v18.item()) - float(loss_ref.item())) / max(1e-6, abs(float(loss_ref.item())))
    worst_rel = 0.0
    per_param_rel = {}
    for k in SHORT_NAMES:
        g_ref = p_ref[k].grad
        g_c = eng18.grad_map[k]
        rel = float((g_c - g_ref).abs().max().item() / max(1e-4, float(g_ref.abs().max().item())))
        per_param_rel[k] = round(rel, 7)
        worst_rel = max(worst_rel, rel)
    passed_parity = (dE < 1e-3 and dF < 1e-3 and worst_rel < 2e-3)
    print(f"[PARITY v18_train {name}] dE={dE:.2e} dF={dF:.2e} dLoss_rel={dL:.2e} max_grad_rel={worst_rel:.3e} PASS={passed_parity}", flush=True)
    if not passed_parity:
        print("  per-param:", per_param_rel, flush=True)
    assert passed_parity, f"v18 parity failed on {name}: {per_param_rel}"

    # 2. 200-step Convergence Parity vs v0
    p_v0_c = make_params(state, dev)
    opt_v0_c = torch.optim.Adam(list(p_v0_c.values()), lr=1e-4)
    for _ in range(200):
        opt_v0_c.zero_grad(set_to_none=True)
        r = forward_ef_autograd(sys_obj, f_ids, p_v0_c, state, create_graph=True)
        lv0 = compute_loss_fp32(r[0], r[1], E_lbl, F_lbl, nat)
        lv0.backward()
        opt_v0_c.step()
    v0_loss200 = float(lv0.item())

    p_c = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    eng_c = CUDAv18NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p_c, bias_dev=bias_dev, device=dev)
    opt_c = CUDAFusedAdam17Direct(p_c, SHORT_NAMES, lr=1e-4)
    for _ in range(200):
        eng_c.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
        opt_c.step_grads(eng_c.grads_tuple)
    dev_sync(dev)
    v18_loss200 = float(eng_c.loss_dev.item())
    conv_ratio = v18_loss200 / max(1e-8, v0_loss200)
    print(f"[CONV 200-step {name}] v0={v0_loss200:.6f} vs v18={v18_loss200:.6f} (ratio={conv_ratio:.6f})", flush=True)

    # 3. Capture 4-step Super-Graphs for v17.2 and v18 (ZERO JIT!)
    p17 = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    eng17_b = CUDAv17NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p17, bias_dev=bias_dev, device=dev)
    opt17_b = CUDAFusedAdam17Direct(p17, SHORT_NAMES, lr=1e-4)
    for _ in range(3):
        eng17_b.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
        opt17_b.step_grads(eng17_b.grads_tuple)
    dev_sync(dev)
    cg17 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg17):
        for _ in range(4):
            eng17_b.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
            opt17_b.step_grads(eng17_b.grads_tuple)
    dev_sync(dev)

    p18 = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    eng18_b = CUDAv18NativeTrainStep(B=B, nat=nat, E=int(src_s.shape[0]), state=state, params=p18, bias_dev=bias_dev, device=dev)
    opt18_b = CUDAFusedAdam17Direct(p18, SHORT_NAMES, lr=1e-4)
    for _ in range(3):
        eng18_b.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
        opt18_b.step_grads(eng18_b.grads_tuple)
    dev_sync(dev)
    cg18 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg18):
        for _ in range(4):
            eng18_b.forward_and_backward(geom_s, src_s, dst_s, pid_s, atype_i64, E_lbl_c, F_lbl_c)
            opt18_b.step_grads(eng18_b.grads_tuple)
    dev_sync(dev)

    p_v0 = make_params(state, dev)
    opt_v0 = torch.optim.Adam(list(p_v0.values()), lr=1e-4)
    def _run_v0():
        opt_v0.zero_grad(set_to_none=True)
        r = forward_ef_autograd(sys_obj, f_ids, p_v0, state, create_graph=True)
        compute_loss_fp32(r[0], r[1], E_lbl_c, F_lbl, nat).backward()
        opt_v0.step()

    ab_v0 = abba(_run_v0, lambda: cg18.replay(), dev, warmup=10, iters=60)
    v18_ms = ab_v0["candidate_gm_ms"] / 4.0
    v0_ms = ab_v0["baseline_gm_ms"]
    sp_v0 = v0_ms / v18_ms

    ab_v17 = abba(lambda: cg17.replay(), lambda: cg18.replay(), dev, warmup=20, iters=180)
    v17_ms = ab_v17["baseline_gm_ms"] / 4.0
    v18_ms2 = ab_v17["candidate_gm_ms"] / 4.0
    sp_v17 = v17_ms / v18_ms2

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        cg18.replay()
        dev_sync(dev)
    events = [e for e in prof.key_averages() if e.device_time_total > 0]
    events.sort(key=lambda e: e.device_time_total, reverse=True)
    launches = int(round(sum(int(e.count) for e in events) / 4.0))
    prof_us = sum(float(e.device_time_total) for e in events) / 4.0
    top_k = [{"key": e.key[:72], "us": round(float(e.device_time_total) / 4.0, 1), "count": int(round(int(e.count) / 4.0))} for e in events[:20]]

    print(
        f"[CUDA v18_train {name:18s}] v0={v0_ms:.4f}ms -> v17={v17_ms:.4f}ms -> v18={v18_ms2:.4f}ms "
        f"({sp_v0:.2f}x vs v0!!, {sp_v17:.3f}x vs v17!!), launches={launches}, prof={prof_us:.1f}us, conv={conv_ratio:.6f}",
        flush=True,
    )
    return {
        "name": name, "nat": nat, "batch_size": B, "edges_per_frame": int(src_s.shape[0] // B),
        "parity": {
            "dE_max": dE, "dF_max": dF, "dLoss_rel": dL, "max_param_grad_rel_err": worst_rel,
            "passed_parity": passed_parity,
            "conv_200step_v0_loss": round(v0_loss200, 6),
            "conv_200step_v18_loss": round(v18_loss200, 6),
            "conv_200step_ratio": round(conv_ratio, 6),
        },
        "v0_vs_v18_supergraph4": {
            "baseline_gm_ms": round(v0_ms, 4), "candidate_gm_ms": round(v18_ms, 4),
            "speedup": round(sp_v0, 4),
            "baseline_drift_pct": ab_v0["baseline_drift_pct"], "candidate_drift_pct": ab_v0["candidate_drift_pct"],
        },
        "v17_vs_v18_supergraph4": {
            "baseline_gm_ms": round(v17_ms, 4), "candidate_gm_ms": round(v18_ms2, 4),
            "speedup": round(sp_v17, 4),
            "baseline_drift_pct": ab_v17["baseline_drift_pct"], "candidate_drift_pct": ab_v17["candidate_drift_pct"],
        },
        "cuda_kernel_launches_per_step": launches,
        "profiled_cuda_us": round(prof_us, 1),
        "top_kernels": top_k,
    }


def run_v18_pbesol_5k_ft(root: Path, pretrained: Path, tmap, dev: torch.device) -> Dict:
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
            sys_raw.append((geom, b[1], b[2], b[3], b[5].to(torch.int64).contiguous(), b[6].to(torch.float32).contiguous(), b[7].to(torch.float32).reshape(-1, 3).contiguous(), b[8], b[9]))
        e_pad = ((max_e + 127) // 128) * 128 + 128
        sys_epads.append(e_pad)
        raw_pools.append(sys_raw)

    pools = [
        [(*pad_batch_exact_zero_sorted(g, s, d, p, sys_epads[si], Bi * ni), at, el, fl, Bi, ni) for (g, s, d, p, at, el, fl, Bi, ni) in sys_raw]
        for si, sys_raw in enumerate(raw_pools)
    ]

    params = {k: v.clone() for k, v in init_params.items()}
    opt = CUDAFusedAdam17Direct(params, SHORT_NAMES, lr=1.5e-3)
    bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32).contiguous()
    geom_keys = ("r", "inv_r", "inv_r2", "u", "env", "e3", "denv_dr", "B_ang", "env_B_ang", "dB_dvec", "div0", "divp", "inv_div0", "inv_divp", "two_inv_divp")

    t_setup0 = time.perf_counter()
    sys_runners = []
    for si in range(n_sys):
        gp_ex, sp_ex, dp_ex, pp_ex, at_ex, el_ex, fl_ex, Bi, ni = pools[si][0]
        eng = CUDAv18NativeTrainStep(B=Bi, nat=ni, E=sys_epads[si], state=state, params=params, bias_dev=bias_dev, device=dev)
        sg = {k: gp_ex[k].clone() for k in geom_keys}
        ss, sd, sp_t, sat, sel, sfl = sp_ex.clone(), dp_ex.clone(), pp_ex.clone(), at_ex.clone(), el_ex.clone(), fl_ex.clone()
        eng.forward_and_backward(sg, ss, sd, sp_t, sat, sel, sfl)
        torch.cuda.synchronize(dev)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            eng.forward_and_backward(sg, ss, sd, sp_t, sat, sel, sfl)
            opt.step_grads(eng.grads_tuple)
        torch.cuda.synchronize(dev)
        sys_runners.append({"eng": eng, "cg": cg, "sg": sg, "ss": ss, "sd": sd, "sp": sp_t, "sat": sat, "sel": sel, "sfl": sfl})
    for k in SHORT_NAMES:
        params[k].copy_(init_params[k])
    for m, v in zip(opt.m_list, opt.v_list):
        m.zero_(); v.zero_()
    opt.step_buf.zero_()
    torch.cuda.synchronize(dev)
    setup_s = time.perf_counter() - t_setup0

    n_steps = 5000
    t_run0 = time.perf_counter()
    for st in range(n_steps):
        frac = st / max(1, n_steps - 1)
        si = st % n_sys
        gp, sp_t, dp_t, pp_t, at_i, el, fl, _, _ = pools[si][(st // n_sys) % len(pools[si])]
        rn = sys_runners[si]
        opt.lr_dev.fill_(1.5e-3 * (0.04 ** frac))
        rn["eng"].pref_e_dev.fill_(0.02 + (2.0 - 0.02) * frac)
        rn["eng"].pref_f_dev.fill_(1000.0 + (100.0 - 1000.0) * frac)
        for k in geom_keys:
            rn["sg"][k].copy_(gp[k])
        rn["ss"].copy_(sp_t); rn["sd"].copy_(dp_t); rn["sp"].copy_(pp_t)
        rn["sat"].copy_(at_i); rn["sel"].copy_(el); rn["sfl"].copy_(fl)
        rn["cg"].replay()
    torch.cuda.synchronize(dev)
    steady_s = time.perf_counter() - t_run0
    total_s = steady_s + setup_s

    ft_params = {k: v.detach().clone() for k, v in params.items()}
    calibrate_out_bias_least_squares(ds_tv.train_systems, ft_params, state, dev)
    ft_test = evaluate_split(ds_test.val_systems, ft_params, state, dev)
    print(
        f"[CUDA v18_train REAL 5,000-Step PBEsol FT] setup={setup_s:.4f}s + steady={steady_s:.3f}s = TOTAL {total_s:.3f}s "
        f"({steady_s*1000/n_steps:.4f} ms/step, {68.7/total_s:.1f}x vs v12!) | Test F-RMSE: {zs_test['f_rmse_mev_per_a']:.1f} -> {ft_test['f_rmse_mev_per_a']:.1f} meV/A!",
        flush=True,
    )
    return {
        "steps": n_steps, "setup_s": round(setup_s, 4), "steady_5000_s": round(steady_s, 3),
        "total_wall_incl_setup_s": round(total_s, 3), "steady_ms_per_step": round(steady_s * 1000.0 / n_steps, 4),
        "speedup_total_vs_v12_68p7s": round(68.7 / total_s, 2),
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

    r_a08 = bench_v18_train("A08_AgPd_B16", s_ag, c_ag, cell_a, 16, pretrained, tmap, dev)
    r_b8  = bench_v18_train("Li6PS5Cl_nat52_B8", s_li, c_li, b_li, 8, pretrained, tmap, dev)
    r_b32 = bench_v18_train("Li6PS5Cl_nat52_B32", s_li, c_li, b_li, 32, pretrained, tmap, dev)
    r_ft5k = run_v18_pbesol_5k_ft(root, pretrained, tmap, dev)

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "torch_version": torch.__version__,
        "precision": "pure_fp32_zero_tf32",
        "engine": "v18_train_13kernel_zero_memset_l2_rbf_fused_ro_fit_zero_jit_supergraph4",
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
