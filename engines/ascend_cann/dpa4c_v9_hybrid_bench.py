"""Python Driver & Large-Scale Benchmark for EvoMatter Swarm-A v9_HybridCubeAIV
(48 AI Vector Cores Ascend C Edge Kernels + 24 AI Cube Cores FittingNet inside 1 NPUGraph!).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch_npu

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from dpa4c_analytic_engine import (
    _pair_film_active,
    _readout_fitting_fwd_bwd_analytic,
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from dpa4c_v7_ascendc import build_padded8_csr_from_edges
from dpa4c_v8_bench import DPA4CAscendCV8Engine

W_EDGE_TOT = 2000


def pack_edge_weights_v9(params: Dict[str, torch.Tensor], state, dev: torch.device) -> torch.Tensor:
    buf = np.zeros((W_EDGE_TOT,), dtype=np.float32)

    def _np(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().to(torch.float32).contiguous().numpy().reshape(-1)

    with torch.no_grad():
        type_emb_act = torch.index_select(params["type_emb"], 0, state.type_ids_gpu)
        gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])

    buf[0:16] = _np(params["freqs"])
    buf[16:784] = _np(params["rad_w0"])
    buf[784:976] = _np(params["rad_w1"])
    t_act = int(state.t_act)
    buf[976 : 976 + t_act * t_act * 8] = _np(gamma)
    buf[1488 : 1488 + t_act * t_act * 8] = _np(beta)
    return torch.from_numpy(buf).to(device=dev, dtype=torch.float32)


class DPA4CHybridV9Engine:
    """Heterogeneous 48-AIV Ascend C + 24-AI-Cube FittingNet DPA4C Engine."""

    def __init__(self, so_path: Path, params: Dict[str, torch.Tensor], state, atype_act: torch.Tensor, dev: torch.device, blocks: int = 48):
        self.dev = dev
        self.blocks = int(blocks)
        self.nat = int(atype_act.shape[0])
        self.t_act = int(state.t_act)
        self.params = params
        self.state = state
        self.atype_long = atype_act.to(device=dev, dtype=torch.long)
        self.atype_i32 = atype_act.to(device=dev, dtype=torch.int32).contiguous()
        self.w_edge = pack_edge_weights_v9(params, state, dev)
        self.type_emb_act = torch.index_select(params["type_emb"], 0, state.type_ids_gpu).detach().contiguous()
        self.bias_dev = state.out_bias_act.to(device=dev, dtype=torch.float32)

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.launch_v9_edge_fwd.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int32] * 3
        self.lib.launch_v9_edge_bwd_and_fin.argtypes = [ctypes.c_void_p] * 17 + [ctypes.c_int32] * 3

        self.nat_pad8 = ((self.nat + 7) // 8) * 8
        self.acc48 = torch.zeros((self.nat, 48), dtype=torch.float32, device=dev)
        self.adj48 = torch.zeros((self.nat, 48), dtype=torch.float32, device=dev)
        self.pad6 = torch.zeros((self.nat, 6), dtype=torch.float32, device=dev)
        self.atom_out = torch.zeros((self.nat, 8), dtype=torch.float32, device=dev)
        self.F_out_pad = torch.zeros((self.nat_pad8, 3), dtype=torch.float32, device=dev)

        self.row_ptr = torch.zeros((self.nat,), dtype=torch.int32, device=dev)
        self.row_len = torch.zeros((self.nat,), dtype=torch.int32, device=dev)
        self._cap_epad = 0

    def update_neighbors_from_edges(self, src_t: torch.Tensor, dst_t: torch.Tensor, sh_t: torch.Tensor) -> None:
        csr = build_padded8_csr_from_edges(self.nat, src_t, dst_t, sh_t, self.atype_i32, self.t_act, self.dev)
        E_pad = csr["E_pad"]
        self._cap_epad = E_pad
        self.row_ptr.copy_(csr["row_ptr"])
        self.row_len.copy_(csr["row_len"])
        self.nbr_src = csr["nbr_src"]
        self.nbr_pid = csr["nbr_pid"]
        self.shx = csr["shx"]
        self.shy = csr["shy"]
        self.shz = csr["shz"]
        self.rev_edge = csr["rev_edge"]
        self.gx = torch.zeros((E_pad,), dtype=torch.float32, device=self.dev)
        self.gy = torch.zeros((E_pad,), dtype=torch.float32, device=self.dev)
        self.gz = torch.zeros((E_pad,), dtype=torch.float32, device=self.dev)

    def launch(self, coords: torch.Tensor, eflag: bool = False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        stream = torch.npu.current_stream(self.dev).npu_stream
        # Stage 1: 48 AIV cores Ascend C Edge Forward -> acc48 [N, 48]
        self.lib.launch_v9_edge_fwd(
            stream, coords.data_ptr(), self.row_ptr.data_ptr(), self.row_len.data_ptr(),
            self.nbr_src.data_ptr(), self.nbr_pid.data_ptr(),
            self.shx.data_ptr(), self.shy.data_ptr(), self.shz.data_ptr(),
            self.w_edge.data_ptr(), self.acc48.data_ptr(),
            self.nat, self._cap_epad, self.blocks,
        )
        # Stage 2: 24 AI Cube Cores Readout + 4-Layer 96-Wide FittingNet Fwd & Analytic Bwd!
        div0 = torch.sqrt(self.acc48[:, 0] + 0.25)
        divp = torch.sqrt(self.acc48[:, 1] + 0.25)
        R0 = self.acc48[:, 2:10]
        Rang = self.acc48[:, 10:42].reshape(self.nat, 8, 4)
        y, g_R0, g_Rang, g_div0, g_divp = _readout_fitting_fwd_bwd_analytic(
            R0, Rang, div0, divp, self.atype_long, self.type_emb_act, self.params, self.state
        )
        adj_cat = torch.cat(
            [(g_div0 / div0)[:, None], (2.0 * g_divp / divp)[:, None], g_R0, g_Rang.reshape(self.nat, 32), self.pad6],
            dim=-1,
        )
        self.adj48.copy_(adj_cat)

        # Stage 3: 48 AIV cores Ascend C Edge Backward + Zero-Atomic Force Finalize!
        self.lib.launch_v9_edge_bwd_and_fin(
            stream, coords.data_ptr(), self.row_ptr.data_ptr(), self.row_len.data_ptr(),
            self.nbr_src.data_ptr(), self.nbr_pid.data_ptr(),
            self.shx.data_ptr(), self.shy.data_ptr(), self.shz.data_ptr(), self.rev_edge.data_ptr(),
            self.w_edge.data_ptr(), self.adj48.data_ptr(), self.atom_out.data_ptr(),
            self.gx.data_ptr(), self.gy.data_ptr(), self.gz.data_ptr(), self.F_out_pad.data_ptr(),
            self.nat, self._cap_epad, self.blocks,
        )
        E_out = (y + torch.index_select(self.bias_dev, 0, self.atype_long)).sum() if eflag else None
        return E_out, self.F_out_pad[: self.nat]


def abba(fn_a, fn_b, dev, warmup=10, iters=60):
    for _ in range(warmup):
        fn_a(); fn_b()
    torch.npu.synchronize(dev)

    def _r(fn):
        torch.npu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0 / iters

    a1, b1, b2, a2 = _r(fn_a), _r(fn_b), _r(fn_b), _r(fn_a)
    a_gm, b_gm = math.sqrt(a1 * a2), math.sqrt(b1 * b2)
    return {
        "v8_gm_ms": round(a_gm, 4),
        "v9_gm_ms": round(b_gm, 4),
        "v9_vs_v8_speedup": round(a_gm / b_gm, 4),
        "v8_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "v9_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def main():
    dev = torch.device("npu:0"); torch.npu.set_device(dev)
    root = Path("/workspace/evomatter")
    pretrained = root / "models" / "pretrained-dev.pt"
    so_v8 = root / "ascendc_lab" / "libdpa4c_v8_ascendc.so"
    so_v9 = root / "ascendc_lab" / "libdpa4c_v9_hybrid.so"

    from model import DPA4CModelState, load_model_type_map
    tmap = load_model_type_map(str(pretrained))
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    z1 = np.load(root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_1x1x1.npz", allow_pickle=False)
    syms1, coords1, box1 = [str(x) for x in z1["symbols"]], z1["coords"], z1["box"]

    out = {}
    for rep in (2, 3, 4):
        s_list, c_list = [], []
        for ix in range(rep):
            for iy in range(rep):
                for iz in range(rep):
                    sh = ix * box1[0] + iy * box1[1] + iz * box1[2]
                    s_list.extend(syms1)
                    c_list.append(coords1 + sh[None, :])
        nat = len(s_list)
        coords_np = np.concatenate(c_list, axis=0)
        box_np = box1 * float(rep)
        g_tids = [tmap_idx[s] for s in s_list]
        uniq = tuple(sorted(set(g_tids)))
        state = DPA4CModelState(str(pretrained), uniq, dev)
        p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
        act_map = {g: i for i, g in enumerate(uniq)}
        atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
        coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()
        box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)
        src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
        pid63 = atype[dst63] * state.t_act + atype[src63]
        mask63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)

        with torch.no_grad():
            vv = torch.index_select(coords0, 0, src63) + sh63 - torch.index_select(coords0, 0, dst63)
            E_ref, F_ref = forward_ef_analytic_edges(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=True)
            F_ref = F_ref.reshape(nat, 3)

        e8 = DPA4CAscendCV8Engine(so_v8, p, state, atype, dev, blocks=48)
        e8.update_neighbors_from_edges(src63, dst63, sh63)
        e9 = DPA4CHybridV9Engine(so_v9, p, state, atype, dev, blocks=48)
        e9.update_neighbors_from_edges(src63, dst63, sh63)

        with torch.no_grad():
            E9, F9 = e9.launch(coords0, eflag=True)
            torch.npu.synchronize(dev)
            e_err = abs(float(E9.item()) - float(E_ref.item())) / float(nat)
            f_err = float((F9 - F_ref).abs().max().item())
        print(f"[v9_Hybrid {rep}x{rep}x{rep} N={nat} PARITY] dE/atom={e_err:.3e}, max|dF|={f_err:.3e}")
        assert e_err < 5e-5 and f_err < 1e-4

        # Capture both v8 and v9 in NPUGraph
        st8, c8, g8 = torch.npu.Stream(device=dev), coords0.clone(), torch.npu.NPUGraph()
        with torch.npu.stream(st8):
            for _ in range(3): e8.launch(c8, eflag=False)
        torch.npu.synchronize(dev)
        with torch.npu.graph(g8, stream=st8): e8.launch(c8, eflag=False)

        st9, c9, g9 = torch.npu.Stream(device=dev), coords0.clone(), torch.npu.NPUGraph()
        with torch.no_grad():
            with torch.npu.stream(st9):
                for _ in range(3): e9.launch(c9, eflag=False)
            torch.npu.synchronize(dev)
            with torch.npu.graph(g9, stream=st9): _, F_g9 = e9.launch(c9, eflag=False)
        torch.npu.synchronize(dev)

        # Gate 3 fresh-tensor check
        pert = torch.randn_like(coords0) * 0.03
        c9.copy_(coords0 + pert); g9.replay(); torch.npu.synchronize(dev)
        with torch.no_grad():
            vp = torch.index_select(coords0 + pert, 0, src63) + sh63 - torch.index_select(coords0 + pert, 0, dst63)
            _, F_ref_p = forward_ef_analytic_edges(vp, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
        g3_err = float((F_g9 - F_ref_p.reshape(nat, 3)).abs().max().item())
        assert g3_err < 1e-4

        res = abba(lambda: (c8.copy_(coords0), g8.replay()), lambda: (c9.copy_(coords0), g9.replay()), dev, warmup=10, iters=60 if rep < 4 else 40)
        res["nat"] = nat
        res["max_energy_abs_err_per_atom"] = e_err
        res["max_force_abs_err"] = f_err
        res["gate3_fresh_tensor_max_err"] = g3_err
        out[f"li6ps5cl_{nat}"] = res
        print(f"[v9_Hybrid {rep}x{rep}x{rep} N={nat} ABBA]", json.dumps(res))

    out_p = root / "runs" / "swarm_a_ascend_v9_hybrid.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
