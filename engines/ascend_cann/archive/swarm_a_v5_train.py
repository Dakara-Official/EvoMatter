"""Swarm A v5 Training Benchmark on Ascend 910 / CUDA:
Merged-Scatter Analytic Force + Branchless Bessel + Fused Foreach-Adam + Static NPUGraph.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from dataset import GPUStaticDataset
from model import DPA4CModelState, SHORT_NAMES, forward_ef_autograd, load_model_type_map
from swarm_a_bench import compute_loss_device_fp32, dev_sync, make_params, prep_batch
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


def abba(fn_a, fn_b, dev, warmup=6, iters=50):
    for _ in range(warmup):
        fn_a()
        fn_b()
    dev_sync(dev)

    def _run(fn):
        dev_sync(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        dev_sync(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    a1, b1, b2, a2 = _run(fn_a), _run(fn_b), _run(fn_b), _run(fn_a)
    a_gm, b_gm = math.sqrt(a1 * a2), math.sqrt(b1 * b2)
    return {
        "baseline_gm_ms": round(a_gm, 4),
        "candidate_gm_ms": round(b_gm, 4),
        "speedup": round(a_gm / b_gm, 4),
        "baseline_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "candidate_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def bench_trn_v5(name: str, sys_dir: Path, pretrained: Path, tmap, dev: torch.device, batch_size: int):
    ds = GPUStaticDataset([str(sys_dir)], [str(sys_dir)], batch_size_trn=batch_size, batch_size_val=1, device=dev, model_type_map=tmap)
    state = DPA4CModelState(str(pretrained), ds.unique_type_ids, dev)
    sys_obj = ds.train_systems[0]
    B = min(batch_size, sys_obj.nf)
    f_ids = torch.arange(B, dtype=torch.long, device=dev)
    b = prep_batch(sys_obj, f_ids, dev)

    # 1. Verify exact 17-parameter gradient parity of v5 vs v0 autograd oracle!
    p_ref = make_params(state, dev, requires_grad=True)
    ret_ref = forward_ef_autograd(sys_obj, f_ids, p_ref, state, create_graph=True)
    compute_loss_device_fp32(ret_ref[0], ret_ref[1], b[6], b[7], b[9]).backward()

    p_v5 = make_params(state, dev, requires_grad=True)
    E5, F5 = forward_ef_analytic_v5_fused_scatter(b[0], b[1], b[2], b[3], b[4], b[5], p_v5, state, B=b[8], nat=b[9], eflag=True)
    compute_loss_device_fp32(E5, F5, b[6], b[7], b[9]).backward()
    max_g_rel = max(
        float((p_v5[k].grad.float() - p_ref[k].grad.float()).abs().max().item() / max(1e-5, float(p_ref[k].grad.float().abs().max().item())))
        for k in SHORT_NAMES
    )
    assert max_g_rel < 5e-4, f"v5 train grad parity failed: {max_g_rel}"

    # 2. v0 baseline vs v5_NPUGraph (with foreach=True fused Adam!)
    p0 = make_params(state, dev, requires_grad=True)
    opt0 = torch.optim.Adam(list(p0.values()), lr=1e-4)

    def step_v0():
        opt0.zero_grad(set_to_none=True)
        ret = forward_ef_autograd(sys_obj, f_ids, p0, state, create_graph=True)
        compute_loss_device_fp32(ret[0], ret[1], b[6], b[7], b[9]).backward()
        opt0.step()

    p5 = make_params(state, dev, requires_grad=True)
    opt5 = torch.optim.Adam(list(p5.values()), lr=1e-4, capturable=True, foreach=True)
    stream = torch.npu.Stream(device=dev)
    g5 = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        for _ in range(3):
            opt5.zero_grad(set_to_none=False)
            E, Fp = forward_ef_analytic_v5_fused_scatter(b[0], b[1], b[2], b[3], b[4], b[5], p5, state, B=b[8], nat=b[9], eflag=True)
            compute_loss_device_fp32(E, Fp, b[6], b[7], b[9]).backward()
            opt5.step()
    dev_sync(dev)
    with torch.npu.graph(g5, stream=stream):
        opt5.zero_grad(set_to_none=False)
        E, Fp = forward_ef_analytic_v5_fused_scatter(b[0], b[1], b[2], b[3], b[4], b[5], p5, state, B=b[8], nat=b[9], eflag=True)
        compute_loss_device_fp32(E, Fp, b[6], b[7], b[9]).backward()
        opt5.step()
    dev_sync(dev)

    def step_v5():
        g5.replay()

    res = abba(step_v0, step_v5, dev, warmup=8, iters=60)
    res["max_param_grad_rel_err"] = max_g_rel
    res["nat"] = sys_obj.nat
    res["batch_size"] = B
    print(f"[v5 TRAIN {name} (B={B}) MergedScatter+ForeachAdam+NPUGraph]", json.dumps(res))
    return res


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    root = Path("/workspace/evomatter")
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))

    out = {
        "train_a08_v5": bench_trn_v5("A08_AgPd_nat6", root / "data" / "agpd" / "A08_raw" / "data" / "train" / "system_0004", pretrained, tmap, dev, 16),
        "train_li6ps5cl_v5": bench_trn_v5("Li6PS5Cl_nat52", root / "data" / "li6ps5cl" / "deepmd_pbesol" / "train" / "li6ps5cl_sys00_n52", pretrained, tmap, dev, 8),
    }
    # Merge into swarm_a_ascend_v5_fused_scatter.json
    p = root / "runs" / "swarm_a_ascend_v5_fused_scatter.json"
    prev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"[UPDATED] {p}")


if __name__ == "__main__":
    main()
