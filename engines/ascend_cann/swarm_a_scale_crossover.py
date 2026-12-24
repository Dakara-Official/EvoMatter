"""Swarm A Multi-Scale Crossover Study (OPT-INF-004 Verification on Huawei Ascend 910):
Tests v0_autograd vs v5_full_edge vs v6_half_edge across 4 system sizes:
  - Li6PS5Cl 1x1x1 (52 atoms)
  - Li6PS5Cl 2x2x2 (416 atoms)
  - Li6PS5Cl 3x3x3 (1,404 atoms)
  - Li6PS5Cl 4x4x4 (3,328 atoms, ~195,000 full edges / ~97,500 half edges!)
Verifies the exact S5000 KB OPT-INF-004 dispatch law on Ascend 910!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
try:
    from engines.common.paths import bootstrap_evomatter_paths, resolve_ascendc_so, resolve_evomatter_root
    bootstrap_evomatter_paths(_HERE)
except ImportError:
    def resolve_evomatter_root(explicit=None):
        return Path(explicit).resolve() if explicit else Path(os.environ.get("EVOMATTER_ROOT", str(_HERE.parent))).resolve()
    def resolve_ascendc_so(so_name, root=None):
        r = resolve_evomatter_root(root)
        for c in (r / "engines" / "ascend_cann" / "build" / so_name, r / "ascendc_lab" / so_name):
            if c.is_file():
                return c
        return r / "ascendc_lab" / so_name


from dpa4c_analytic_engine import build_periodic_verlet_neighbors_device
from dpa4c_v6_half_edge import build_periodic_half_edge_neighbors, forward_ef_analytic_v6_half_edge
from model import DPA4CModelState, forward_ef_autograd, load_model_type_map
from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter


def dev_sync(dev):
    torch.npu.synchronize(dev)


def abba(fn_a, fn_b, dev, warmup=5, iters=30):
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
    return round(math.sqrt(a1 * a2), 4), round(math.sqrt(b1 * b2), 4)


def tile_supercell(syms0, c0, b0, rep: int):
    sc_c, sc_s = [], []
    for ix in range(rep):
        for iy in range(rep):
            for iz in range(rep):
                shift = ix * b0[0] + iy * b0[1] + iz * b0[2]
                sc_c.append(c0 + shift[None, :])
                sc_s.extend(syms0)
    return sc_s, np.concatenate(sc_c, axis=0), b0 * float(rep)


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    root = resolve_evomatter_root()
    pretrained = root / "models" / "pretrained-dev.pt"
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}

    z1 = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_1x1x1.npz", allow_pickle=False)
    syms1 = [str(x) for x in z1["symbols"]]
    c1, b1 = z1["coords"], z1["box"]

    uniq = tuple(sorted(set(tmap_idx[s] for s in syms1)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    p_grad = {k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}

    rows = []
    for rep in (1, 2, 3, 4):
        syms, c_np, b_np = tile_supercell(syms1, c1, b1, rep)
        nat = len(syms)
        atype = torch.tensor([act_map[tmap_idx[s]] for s in syms], dtype=torch.long, device=dev)
        c_t = torch.tensor(c_np, dtype=torch.float32, device=dev)
        b_t = torch.tensor(b_np, dtype=torch.float32, device=dev)

        src, dst, sh = build_periodic_verlet_neighbors_device(c_t, b_t, r_skin=6.35)
        pid = atype[dst] * state.t_act + atype[src]
        mask = torch.ones((src.shape[0],), dtype=torch.float32, device=dev)

        na, nb, sh_h = build_periodic_half_edge_neighbors(c_t, b_t, r_skin=6.35)
        pid_ab = atype[na] * state.t_act + atype[nb]
        pid_ba = atype[nb] * state.t_act + atype[na]
        mask_h = torch.ones((na.shape[0],), dtype=torch.float32, device=dev)

        # Capture v5 and v6 in NPUGraph
        s5, sc5, g5 = torch.npu.Stream(device=dev), c_t.clone(), torch.npu.NPUGraph()
        with torch.no_grad():
            with torch.npu.stream(s5):
                for _ in range(2):
                    vv = torch.index_select(sc5, 0, src) + sh - torch.index_select(sc5, 0, dst)
                    forward_ef_analytic_v5_fused_scatter(vv, src, dst, pid, mask, atype, p, state, B=1, nat=nat, eflag=False)
            dev_sync(dev)
            with torch.npu.graph(g5, stream=s5):
                vv = torch.index_select(sc5, 0, src) + sh - torch.index_select(sc5, 0, dst)
                forward_ef_analytic_v5_fused_scatter(vv, src, dst, pid, mask, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)

        s6, sc6, g6 = torch.npu.Stream(device=dev), c_t.clone(), torch.npu.NPUGraph()
        with torch.no_grad():
            with torch.npu.stream(s6):
                for _ in range(2):
                    vv = torch.index_select(sc6, 0, nb) + sh_h - torch.index_select(sc6, 0, na)
                    forward_ef_analytic_v6_half_edge(vv, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=False)
            dev_sync(dev)
            with torch.npu.graph(g6, stream=s6):
                vv = torch.index_select(sc6, 0, nb) + sh_h - torch.index_select(sc6, 0, na)
                forward_ef_analytic_v6_half_edge(vv, na, nb, pid_ab, pid_ba, mask_h, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)

        class _SF:
            pass
        sf = _SF()
        sf.nat, sf.src, sf.dst, sf.pid, sf.env, sf.atype_act = nat, src[None, :], dst[None, :], pid[None, :], mask[None, :], atype
        sf.vec = (torch.index_select(c_t, 0, src) + sh - torch.index_select(c_t, 0, dst))[None, :, :]
        f0 = torch.tensor([0], dtype=torch.long, device=dev)

        def r0():
            forward_ef_autograd(sf, f0, p_grad, state, create_graph=False)
        def r5():
            sc5.copy_(c_t); g5.replay()
        def r6():
            sc6.copy_(c_t); g6.replay()

        iters = 60 if rep <= 2 else 25
        v0_ms, v5_ms = abba(r0, r5, dev, warmup=4, iters=iters)
        v5_cmp, v6_ms = abba(r5, r6, dev, warmup=4, iters=iters)
        rec = {
            "supercell": f"{rep}x{rep}x{rep}",
            "natoms": nat,
            "edges_full": int(src.shape[0]),
            "edges_half": int(na.shape[0]),
            "v0_autograd_ms": v0_ms,
            "v5_full_edge_ms": v5_ms,
            "v6_half_edge_ms": v6_ms,
            "speedup_v5_vs_v0": round(v0_ms / v5_ms, 3),
            "speedup_v6_vs_v0": round(v0_ms / v6_ms, 3),
            "v6_vs_v5_ratio": round(v5_cmp / v6_ms, 3),
            "winner": "v6_half_edge" if v6_ms < v5_cmp else "v5_full_edge",
        }
        rows.append(rec)
        print(f"[SCALE {rep}x{rep}x{rep} N={nat}]", json.dumps(rec))

    out = {"hardware": f"ascend_{torch.npu.get_device_name(0)}", "material": "Li6PS5Cl", "scaling_crossover": rows}
    out_p = root / "runs" / "swarm_a_scale_crossover_ascend.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
