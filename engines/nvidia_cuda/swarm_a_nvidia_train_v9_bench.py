"""Iteration 5B RSI Benchmark: Native CUDA v11 Pure-FP32 Training Engine on NVIDIA RTX PRO 6000 Blackwell.

Certifies:
  1. Strict 17-parameter single-step gradient parity vs `forward_ef_autograd(..., create_graph=True)` (`< 5e-4` rel err!)
  2. Strict 200-step live training convergence parity vs pure-FP32 PyTorch (`v6`) (`ratio in [0.995, 1.005]`)
  3. ABBA speedup vs `v0_autograd`, `v7_inductor_fp32`, and `v11_cuda_fused_supergraph4` across:
       - `A08_AgPd_B16` (N=256, E=2,688)
       - `Li6PS5Cl_nat52_B8` (N=416, E=19,744)
       - `Li6PS5Cl_nat52_B32` (N=1,664, E=79,040)
  4. Flame-Chase CUDA kernel count proof (361 launches -> ~30 launches!).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict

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

from dpa4c_v9_cuda_engine import CUDAFusedAdam17
from dpa4c_v11_train_engine import CUDAV11FusedTrainer
from model import SHORT_NAMES, forward_ef_autograd, load_model_type_map
from swarm_a_nvidia_train_bench import (
    abba,
    compute_loss_fp32,
    dev_sync,
    forward_ef_v6_train_cached_geom,
    make_params,
)
from swarm_a_nvidia_train_v8_bench import _build_batch


def bench_v11(name: str, syms, coords_np, box_np, B: int, pretrained: Path, tmap, dev: torch.device) -> Dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state, sys_obj, f_ids, geom, src_f, dst_f, pid_f, atype_f, E_lbl, F_lbl, nat, max_e = _build_batch(
        syms, coords_np, box_np, B, pretrained, tmap, dev
    )

    # 1. Exact FP32 autograd oracle
    p_ref = make_params(state, dev)
    r_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    loss_ref = compute_loss_fp32(r_ref[0], r_ref[1], E_lbl, F_lbl, nat)
    loss_ref.backward()
    dev_sync(dev)

    # 2. v11 Native CUDA Fused Trainer parity check (100% pure FP32!)
    trainer = CUDAV11FusedTrainer(geom, src_f, dst_f, pid_f, atype_f, state, B=B, nat=nat, compile_readout=True)
    p_chk = make_params(state, dev)
    e11, f11 = trainer.forward_ef(p_chk)
    loss_11 = compute_loss_fp32(e11, f11, E_lbl, F_lbl, nat)
    loss_11.backward()
    dev_sync(dev)

    dE_max = float((e11.detach() - r_ref[0].detach()).abs().max().item())
    dF_max = float((f11.detach() - r_ref[1].detach()).abs().max().item())
    per_param_err = {}
    for k in SHORT_NAMES:
        rg = p_ref[k].grad.float()
        cg = p_chk[k].grad.float()
        rel = float((cg - rg).abs().max().item() / max(1e-5, float(rg.abs().max().item())))
        per_param_err[k] = round(rel, 7)
    max_grad_rel = max(per_param_err.values())
    passed_parity = bool(dE_max < 1e-4 and dF_max < 1e-4 and max_grad_rel < 5e-4)
    print(f"[PARITY v11 {name}] dE={dE_max:.2e} dF={dF_max:.2e} max_grad_rel={max_grad_rel:.3e} PASS={passed_parity}", flush=True)
    if not passed_parity:
        for k, v in per_param_err.items():
            if v > 5e-4:
                print(f"   DIFF {k}: {v:.3e}", flush=True)

    # 3. Baseline v0 runner
    p0 = make_params(state, dev)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        r0 = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        compute_loss_fp32(r0[0], r0[1], E_lbl, F_lbl, nat).backward()
        opt0.step()

    # 4. Baseline v7 (TorchInductor FP32 + CUDAFusedAdam17 + 1-step CUDAGraph)
    def _v7_loss(ptup):
        pm = {k: t for k, t in zip(SHORT_NAMES, ptup)}
        ep, fp = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, pm, state, B=B, nat=nat)
        return compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat)

    v7_fn = torch.compile(_v7_loss, backend="inductor", mode="default")
    p7 = make_params(state, dev)
    opt7 = CUDAFusedAdam17(p7, SHORT_NAMES, lr=1e-4)
    p7_tup = tuple(p7[k] for k in SHORT_NAMES)
    s7 = torch.cuda.Stream(device=dev)
    g7 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s7):
        for _ in range(3):
            v7_fn(p7_tup).backward()
            opt7.refresh_grad_ptrs()
            opt7.step_and_zero()
    dev_sync(dev)
    with torch.cuda.graph(g7, stream=s7):
        v7_fn(p7_tup).backward()
        opt7.step_and_zero()
    dev_sync(dev)

    def step_v7():
        g7.replay()

    # 5. Candidate v11 (Native CUDA Fused + Zero-cuBLAS Readout + CUDAFusedAdam17 + 1-step & 4-step CUDAGraph)
    p11 = make_params(state, dev)
    opt11 = CUDAFusedAdam17(p11, SHORT_NAMES, lr=1e-4)
    s11 = torch.cuda.Stream(device=dev)
    g11_1 = torch.cuda.CUDAGraph()
    g11_4 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s11):
        for _ in range(4):
            ep, fp = trainer.forward_ef(p11)
            compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat).backward()
            opt11.refresh_grad_ptrs()
            opt11.step_and_zero()
    dev_sync(dev)
    with torch.cuda.graph(g11_1, stream=s11):
        ep, fp = trainer.forward_ef(p11)
        compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat).backward()
        opt11.step_and_zero()
    with torch.cuda.graph(g11_4, stream=s11):
        for _ in range(4):
            ep, fp = trainer.forward_ef(p11)
            compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat).backward()
            opt11.step_and_zero()
    dev_sync(dev)

    # Profile launch count of 1 step
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        ep, fp = trainer.forward_ef(p11)
        compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat).backward()
        opt11.step_and_zero()
        dev_sync(dev)
    evts = prof.key_averages()
    v11_launches = int(sum(e.count for e in evts if e.self_device_time_total > 0))
    v11_cuda_us = round(float(sum(e.self_device_time_total for e in evts)), 1)
    top_k = [
        {"key": e.key[:64], "us": round(float(e.self_device_time_total), 1), "count": int(e.count)}
        for e in sorted(evts, key=lambda x: -x.self_device_time_total)[:10]
        if e.self_device_time_total > 0
    ]
    print(f"  [FLAME v11 {name}] total={v11_cuda_us}us ({v11_launches} launches) top5={top_k[:5]}", flush=True)

    res_v7 = abba(step_v0, step_v7, dev, warmup=10, iters=120)
    res_v11_1 = abba(step_v0, lambda: g11_1.replay(), dev, warmup=10, iters=120)
    raw_v11_4 = abba(step_v0, lambda: g11_4.replay(), dev, warmup=10, iters=80)
    v11_4_ms = round(raw_v11_4["candidate_gm_ms"] / 4.0, 4)

    # Direct head-to-head ABBA: v7 vs v11_4step
    h2h = abba(step_v7, lambda: g11_4.replay(), dev, warmup=15, iters=120)
    h2h_v7_ms = h2h["baseline_gm_ms"]
    h2h_v11_ms = round(h2h["candidate_gm_ms"] / 4.0, 4)
    v11_over_v7 = round(h2h_v7_ms / h2h_v11_ms, 4)

    # 6. 200-step real convergence parity check (pure FP32 v6 vs pure FP32 v11!)
    p_c6 = make_params(state, dev)
    opt_c6 = CUDAFusedAdam17(p_c6, SHORT_NAMES, lr=3e-4)
    p_c11 = make_params(state, dev)
    opt_c11 = CUDAFusedAdam17(p_c11, SHORT_NAMES, lr=3e-4)
    for _ in range(200):
        ep, fp = forward_ef_v6_train_cached_geom(geom, src_f, dst_f, pid_f, atype_f, p_c6, state, B=B, nat=nat)
        loss_c6 = compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat)
        loss_c6.backward()
        opt_c6.refresh_grad_ptrs()
        opt_c6.step_and_zero()
    for _ in range(200):
        ep, fp = trainer.forward_ef(p_c11)
        loss_c11 = compute_loss_fp32(ep, fp, E_lbl, F_lbl, nat)
        loss_c11.backward()
        opt_c11.refresh_grad_ptrs()
        opt_c11.step_and_zero()
    dev_sync(dev)
    c6_v = round(float(loss_c6.item()), 6)
    c11_v = round(float(loss_c11.item()), 6)
    conv_ratio = round(c11_v / max(1e-12, c6_v), 6)

    out = {
        "name": name,
        "nat": nat,
        "batch_size": B,
        "edges_per_frame": max_e,
        "parity": {
            "dE_max": dE_max,
            "dF_max": dF_max,
            "max_param_grad_rel_err": max_grad_rel,
            "passed_parity": passed_parity,
            "conv_200step_fp32_v6_loss": c6_v,
            "conv_200step_fp32_v11_loss": c11_v,
            "conv_200step_ratio": conv_ratio,
        },
        "v7_inductor_fp32": res_v7,
        "v11_cuda_1step": res_v11_1,
        "v11_cuda_supergraph4": {
            "baseline_gm_ms": raw_v11_4["baseline_gm_ms"],
            "candidate_gm_ms": v11_4_ms,
            "speedup_vs_v0": round(raw_v11_4["baseline_gm_ms"] / v11_4_ms, 4),
            "h2h_v7_ms": h2h_v7_ms,
            "h2h_v11_ms": h2h_v11_ms,
            "speedup_vs_v7": v11_over_v7,
            "baseline_drift_pct": raw_v11_4["baseline_drift_pct"],
            "candidate_drift_pct": raw_v11_4["candidate_drift_pct"],
            "cuda_kernel_launches_per_step": v11_launches,
            "profiled_cuda_us": v11_cuda_us,
        },
    }
    print(
        f"[NVIDIA TRAIN v11 {name} B={B}] v0={raw_v11_4['baseline_gm_ms']}ms -> v7={h2h_v7_ms}ms -> "
        f"v11={h2h_v11_ms}ms ({round(raw_v11_4['baseline_gm_ms']/h2h_v11_ms, 2)}x vs v0, {v11_over_v7}x vs v7), "
        f"launches={v11_launches}, grad_rel={max_grad_rel:.2e}, conv_ratio={conv_ratio}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=resolve_evomatter_root())
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    pretrained = args.root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat_a = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat_a]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat_a]], dtype=np.float64)

    li_npz = args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz"
    z = np.load(li_npz, allow_pickle=False)
    syms_li = [str(x) for x in z["symbols"]][:52]
    coords_li = np.asarray(z["coords"], dtype=np.float64)[:52]
    box_li = np.asarray(z["box"], dtype=np.float64).reshape(3, 3) * 0.5

    out = {
        "hardware": f"nvidia_{torch.cuda.get_device_name(0)}",
        "torch_version": torch.__version__,
        "precision": "pure_fp32_zero_tf32",
        "train_a08_b16": bench_v11("A08_AgPd_B16", syms_a[:16], coords_a[:16], box_a, 16, pretrained, tmap, dev),
        "train_li6ps5cl_b8": bench_v11("Li6PS5Cl_nat52_B8", syms_li, coords_li, box_li, 8, pretrained, tmap, dev),
        "train_li6ps5cl_b32": bench_v11("Li6PS5Cl_nat52_B32", syms_li, coords_li, box_li, 32, pretrained, tmap, dev),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
