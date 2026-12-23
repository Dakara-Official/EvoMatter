"""Python Driver, KDA^2 6-Gate Certifier, ABBA Benchmark & Native MD Engine Wrapper for
EvoMatter Swarm-A v8_AscendC (TILE=96, L2 W^T Axpy Bwd, Batched ReduceSum, 8-ch Vectorized SwiGLU).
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

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from dpa4c_analytic_engine import (
    _pair_film_active,
    build_periodic_verlet_neighbors_device,
    forward_ef_analytic_edges,
)
from dpa4c_v7_ascendc import build_padded8_csr_from_edges

W_UB_TOTAL = 27992
FIT_W_REGION = 25344
W_GM_TOTAL = W_UB_TOTAL + FIT_W_REGION  # 53,336 floats


def pack_dpa4c_weights_v8(
    params: Dict[str, torch.Tensor],
    state,
    dev: torch.device,
) -> torch.Tensor:
    """Pack DPA4C Nano weights + transposed W0^T/W1^T/W2^T into 32B-aligned 53,336-float FP32 buffer."""
    assert state.t_act <= 8, f"v8_AscendC supports T_act <= 8 (got {state.t_act})"
    buf = np.zeros((W_GM_TOTAL,), dtype=np.float32)

    def _np(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().to(torch.float32).contiguous().numpy()

    with torch.no_grad():
        type_emb_act = torch.index_select(params["type_emb"], 0, state.type_ids_gpu)
        gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])
        A1 = params["wa1"] + state.eye4
        A2 = params["wa2"] + state.eye4

    buf[0:16] = _np(params["freqs"]).reshape(-1)
    buf[16:784] = _np(params["rad_w0"]).reshape(-1)
    buf[784:976] = _np(params["rad_w1"]).reshape(-1)
    buf[976:992] = _np(A1).reshape(-1)
    buf[992:1008] = _np(A2).reshape(-1)
    buf[1008:1016] = _np(params["wp2"]).reshape(-1)
    buf[1016:1086] = _np(state.mean).reshape(-1)
    buf[1088:1158] = _np(state.inv_std).reshape(-1)
    buf[1160:1256] = _np(params["fit_b0"]).reshape(-1)
    buf[1256:1352] = _np(params["fit_b1"]).reshape(-1)
    buf[1352:1448] = _np(params["fit_b2"]).reshape(-1)
    buf[1448:1544] = _np(params["fit_w3"]).reshape(-1)
    buf[1544] = float(params["fit_b3"].detach().cpu().reshape(()).item())

    # Forward FittingNet weights (slots: +0 [6912], +6912 [9216], +16128 [9216])
    w0 = _np(params["fit_w0"])  # [70, 96]
    w1 = _np(params["fit_w1"])  # [96, 96]
    w2 = _np(params["fit_w2"])  # [96, 96]
    buf[1552 : 1552 + 6720] = w0.reshape(-1)
    buf[1552 + 6912 : 1552 + 6912 + 9216] = w1.reshape(-1)
    buf[1552 + 16128 : 1552 + 16128 + 9216] = w2.reshape(-1)

    t_act = int(state.t_act)
    buf[26896 : 26896 + t_act * 8] = _np(type_emb_act).reshape(-1)
    buf[26960 : 26960 + t_act] = _np(state.out_bias_act).reshape(-1)
    buf[26968 : 26968 + t_act * t_act * 8] = _np(gamma).reshape(-1)
    buf[27480 : 27480 + t_act * t_act * 8] = _np(beta).reshape(-1)

    # Transposed FittingNet weights at OFF_GM_FIT_WT = 27992
    w0T_pad = np.zeros((96, 72), dtype=np.float32)
    w0T_pad[:, :70] = w0.T  # [96, 70] -> [96, 72]
    buf[27992 : 27992 + 6912] = w0T_pad.reshape(-1)
    buf[27992 + 6912 : 27992 + 6912 + 9216] = np.ascontiguousarray(w1.T).reshape(-1)
    buf[27992 + 16128 : 27992 + 16128 + 9216] = np.ascontiguousarray(w2.T).reshape(-1)

    return torch.from_numpy(buf).to(device=dev, dtype=torch.float32)


class DPA4CAscendCV8Engine:
    """Production Native Ascend C v8 Engine (TILE=96, 100% single-tile, L2 W^T Axpy Bwd, NPUGraph-safe)."""

    def __init__(
        self,
        so_path: str | Path,
        params: Dict[str, torch.Tensor],
        state,
        atype_act: torch.Tensor,
        dev: torch.device,
        blocks: int = 48,
    ) -> None:
        self.dev = dev
        self.blocks = int(blocks)
        self.nat = int(atype_act.shape[0])
        self.t_act = int(state.t_act)
        self.atype_i32 = atype_act.to(device=dev, dtype=torch.int32).contiguous()
        self.w_packed = pack_dpa4c_weights_v8(params, state, dev)

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.launch_dpa4c_v8_ascendc.argtypes = [ctypes.c_void_p] * 18 + [ctypes.c_int32] * 4
        self.lib.launch_dpa4c_v8_ascendc.restype = None

        self.nat_pad8 = ((self.nat + 7) // 8) * 8
        self.atom_out = torch.zeros((self.nat, 8), dtype=torch.float32, device=dev)
        self.F_out_pad = torch.zeros((self.nat_pad8, 3), dtype=torch.float32, device=dev)
        self.E_tot = torch.zeros((8,), dtype=torch.float32, device=dev)

        self._cap_epad = 0
        self.row_ptr = torch.zeros((self.nat,), dtype=torch.int32, device=dev)
        self.row_len = torch.zeros((self.nat,), dtype=torch.int32, device=dev)
        self.nbr_src: Optional[torch.Tensor] = None
        self.nbr_pid: Optional[torch.Tensor] = None
        self.shx: Optional[torch.Tensor] = None
        self.shy: Optional[torch.Tensor] = None
        self.shz: Optional[torch.Tensor] = None
        self.rev_edge: Optional[torch.Tensor] = None
        self.gx: Optional[torch.Tensor] = None
        self.gy: Optional[torch.Tensor] = None
        self.gz: Optional[torch.Tensor] = None
        self.last_csr_meta: Dict[str, float] = {}

    def update_neighbors_from_edges(self, src_t: torch.Tensor, dst_t: torch.Tensor, sh_t: torch.Tensor) -> bool:
        csr = build_padded8_csr_from_edges(self.nat, src_t, dst_t, sh_t, self.atype_i32, self.t_act, self.dev)
        E_pad = csr["E_pad"]
        row_len_np = csr["row_len"].cpu().numpy()
        self.last_csr_meta = {
            "E_real": csr["E_real"],
            "E_pad": E_pad,
            "max_deg": csr["max_deg"],
            "pct_single_tile_96": round(float(np.mean(row_len_np <= 96) * 100.0), 1) if self.nat > 0 else 100.0,
        }
        grew = E_pad > self._cap_epad
        if grew:
            cap = int(max(E_pad * 1.25, E_pad + 2048))
            cap = ((cap + 7) // 8) * 8
            self._cap_epad = cap
            self.nbr_src = torch.zeros((cap,), dtype=torch.int32, device=self.dev)
            self.nbr_pid = torch.zeros((cap,), dtype=torch.int32, device=self.dev)
            self.shx = torch.zeros((cap,), dtype=torch.float32, device=self.dev)
            self.shy = torch.zeros((cap,), dtype=torch.float32, device=self.dev)
            self.shz = torch.zeros((cap,), dtype=torch.float32, device=self.dev)
            self.rev_edge = torch.zeros((cap,), dtype=torch.int32, device=self.dev)
            self.gx = torch.zeros((cap,), dtype=torch.float32, device=self.dev)
            self.gy = torch.zeros((cap,), dtype=torch.float32, device=self.dev)
            self.gz = torch.zeros((cap,), dtype=torch.float32, device=self.dev)

        self.row_ptr.copy_(csr["row_ptr"])
        self.row_len.copy_(csr["row_len"])
        self.nbr_src[:E_pad].copy_(csr["nbr_src"])
        self.nbr_pid[:E_pad].copy_(csr["nbr_pid"])
        self.shx[:E_pad].copy_(csr["shx"])
        self.shy[:E_pad].copy_(csr["shy"])
        self.shz[:E_pad].copy_(csr["shz"])
        self.rev_edge[:E_pad].copy_(csr["rev_edge"])
        return grew

    def launch(self, coords: torch.Tensor, eflag: bool = False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        stream = torch.npu.current_stream(self.dev).npu_stream
        self.lib.launch_dpa4c_v8_ascendc(
            stream,
            coords.data_ptr(),
            self.atype_i32.data_ptr(),
            self.row_ptr.data_ptr(),
            self.row_len.data_ptr(),
            self.nbr_src.data_ptr(),
            self.nbr_pid.data_ptr(),
            self.shx.data_ptr(),
            self.shy.data_ptr(),
            self.shz.data_ptr(),
            self.rev_edge.data_ptr(),
            self.w_packed.data_ptr(),
            self.atom_out.data_ptr(),
            self.gx.data_ptr(),
            self.gy.data_ptr(),
            self.gz.data_ptr(),
            self.F_out_pad.data_ptr(),
            self.E_tot.data_ptr(),
            self.nat,
            self._cap_epad,
            1 if eflag else 0,
            self.blocks,
        )
        return (self.E_tot[0] if eflag else None), self.F_out_pad[: self.nat]


def dev_sync(dev: torch.device) -> None:
    torch.npu.synchronize(dev)


def abba(fn_a, fn_b, dev: torch.device, warmup: int = 12, iters: int = 180):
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
        "speedup_vs_nexus001_lammps_72p7ms": round(72.7 / b_gm, 2),
        "baseline_drift_pct": round(abs(a2 - a1) / min(a1, a2) * 100.0, 2),
        "candidate_drift_pct": round(abs(b2 - b1) / min(b1, b2) * 100.0, 2),
    }


def verify_and_bench_v8(
    name: str,
    syms: Sequence[str],
    coords_np: np.ndarray,
    box_np: np.ndarray,
    pretrained: Path,
    tmap,
    so_v8: Path,
    dev: torch.device,
    iters: int = 180,
):
    from model import DPA4CModelState, forward_ef_autograd
    from swarm_a_v5_fused_scatter import forward_ef_analytic_v5_fused_scatter

    nat = len(syms)
    tmap_idx = {s: i for i, s in enumerate(tmap)}
    g_tids = [tmap_idx[s] for s in syms]
    uniq = tuple(sorted(set(g_tids)))
    state = DPA4CModelState(str(pretrained), uniq, dev)
    p = {k: t.detach().clone().to(device=dev, dtype=torch.float32) for k, t in state.init_param_specs}
    p_grad = {k: t.detach().clone().to(device=dev, dtype=torch.float32).requires_grad_(True) for k, t in state.init_param_specs}
    act_map = {g: i for i, g in enumerate(uniq)}
    atype = torch.tensor([act_map[g] for g in g_tids], dtype=torch.long, device=dev)
    coords0 = torch.tensor(coords_np, dtype=torch.float32, device=dev).contiguous()
    box_t = torch.tensor(box_np, dtype=torch.float32, device=dev)

    src68, dst68, sh68 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.8)
    pid68 = atype[dst68] * state.t_act + atype[src68]
    mask68 = torch.ones((src68.shape[0],), dtype=torch.float32, device=dev)

    src63, dst63, sh63 = build_periodic_verlet_neighbors_device(coords0, box_t, r_skin=6.35)
    pid63 = atype[dst63] * state.t_act + atype[src63]
    mask63 = torch.ones((src63.shape[0],), dtype=torch.float32, device=dev)

    with torch.no_grad():
        v68 = torch.index_select(coords0, 0, src68) + sh68 - torch.index_select(coords0, 0, dst68)
        E_ref, F_ref = forward_ef_analytic_edges(v68, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=True)
        F_ref = F_ref.reshape(nat, 3)

    eng = DPA4CAscendCV8Engine(so_v8, p, state, atype, dev, blocks=48)
    eng.update_neighbors_from_edges(src63, dst63, sh63)

    # Gate 5 + dw_e0e1 == 0.0
    E_v8_t, F_v8_e1 = eng.launch(coords0, eflag=True)
    dev_sync(dev)
    F_v8_e1_c = F_v8_e1.clone()
    E_v8_val = float(E_v8_t.item())
    _, F_v8_e0 = eng.launch(coords0, eflag=False)
    dev_sync(dev)
    dw_e0e1 = float((F_v8_e1_c - F_v8_e0).abs().max().item())

    e_err = abs(E_v8_val - float(E_ref.item())) / float(nat)
    f_err = float((F_v8_e1_c - F_ref).abs().max().item())
    f_rmse = float(torch.sqrt(torch.mean((F_v8_e1_c - F_ref) ** 2)).item())
    net_f = float(F_v8_e1_c.sum(dim=0).abs().max().item())
    print(f"[v8_AscendC {name} PARITY] dE/atom={e_err:.3e}, max|dF|={f_err:.3e}, F_rmse={f_rmse:.3e}, dw_e0e1={dw_e0e1:.3e}, |sumF|={net_f:.3e}, csr={eng.last_csr_meta}")
    assert e_err < 5e-5 and f_err < 1e-4 and dw_e0e1 == 0.0

    # NPUGraph capture + Gate 3 Fresh-Tensor
    stream8 = torch.npu.Stream(device=dev)
    static_c8 = coords0.clone()
    g8 = torch.npu.NPUGraph()
    with torch.npu.stream(stream8):
        for _ in range(3):
            eng.launch(static_c8, eflag=False)
    dev_sync(dev)
    with torch.npu.graph(g8, stream=stream8):
        _, F_g8 = eng.launch(static_c8, eflag=False)
    dev_sync(dev)

    torch.manual_seed(2027)
    pert = torch.randn_like(coords0) * 0.03
    c_pert = (coords0 + pert).contiguous()
    static_c8.copy_(c_pert)
    g8.replay()
    dev_sync(dev)
    with torch.no_grad():
        vp = torch.index_select(c_pert, 0, src68) + sh68 - torch.index_select(c_pert, 0, dst68)
        _, F_ref_p = forward_ef_analytic_edges(vp, src68, dst68, pid68, mask68, atype, p, state, B=1, nat=nat, eflag=False)
    g3_err = float((F_g8 - F_ref_p.reshape(nat, 3)).abs().max().item())
    print(f"[v8_AscendC {name} GATE-3] max|dF|={g3_err:.3e}")
    assert g3_err < 1e-4

    # v5 NPUGraph baseline
    stream5 = torch.npu.Stream(device=dev)
    static_c5 = coords0.clone()
    g5 = torch.npu.NPUGraph()
    with torch.no_grad():
        with torch.npu.stream(stream5):
            for _ in range(3):
                vv = torch.index_select(static_c5, 0, src63) + sh63 - torch.index_select(static_c5, 0, dst63)
                forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
        dev_sync(dev)
        with torch.npu.graph(g5, stream=stream5):
            vv = torch.index_select(static_c5, 0, src63) + sh63 - torch.index_select(static_c5, 0, dst63)
            _, _ = forward_ef_analytic_v5_fused_scatter(vv, src63, dst63, pid63, mask63, atype, p, state, B=1, nat=nat, eflag=False)
    dev_sync(dev)

    def run_v5():
        static_c5.copy_(coords0)
        g5.replay()

    def run_v8_graph():
        static_c8.copy_(coords0)
        g8.replay()

    res_v5_v8 = abba(run_v5, run_v8_graph, dev, warmup=15, iters=iters)

    class _SF:
        pass
    sf = _SF()
    sf.nat = nat
    sf.src = src68[None, :]
    sf.dst = dst68[None, :]
    sf.pid = pid68[None, :]
    sf.vec = v68[None, :, :]
    sf.env = mask68[None, :]
    sf.atype_act = atype
    f0 = torch.tensor([0], dtype=torch.long, device=dev)

    def fn_v0():
        forward_ef_autograd(sf, f0, p_grad, state, create_graph=False)

    # Pre-warm eager ACLNN autograd JIT before 4-leg ABBA measurement
    for _ in range(12):
        fn_v0()
    dev_sync(dev)
    res_v0_v8 = abba(fn_v0, run_v8_graph, dev, warmup=12, iters=min(iters, 60))

    out = {
        "name": name,
        "nat": nat,
        "csr_meta": eng.last_csr_meta,
        "max_energy_abs_err_per_atom": e_err,
        "max_force_abs_err": f_err,
        "force_rmse": f_rmse,
        "dw_e0e1": dw_e0e1,
        "net_force_conservation": net_f,
        "gate3_fresh_tensor_max_err": g3_err,
        "v8_npugraph_ms": res_v5_v8["candidate_gm_ms"],
        "v5_vs_v8_npugraph": res_v5_v8,
        "v0_vs_v8_npugraph": res_v0_v8,
    }
    print(f"[v8_AscendC {name} ABBA]", json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="npu:0")
    ap.add_argument("--root", type=Path, default=Path("/workspace/evomatter"))
    ap.add_argument("--so", type=Path, default=Path("/workspace/evomatter/ascendc_lab/libdpa4c_v8_ascendc.so"))
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.npu.set_device(dev)
    pretrained = args.root / "models" / "pretrained-dev.pt"
    from model import load_model_type_map
    tmap = load_model_type_map(str(pretrained))

    import re
    lines = (args.root / "models" / "A08-S.extxyz").read_text(encoding="utf-8").splitlines()
    nat = int(lines[0].strip())
    box_a = np.fromstring(re.search(r'Lattice="([^"]+)"', lines[1]).group(1), sep=" ").reshape(3, 3)
    syms_a = [ln.split()[0] for ln in lines[2 : 2 + nat]]
    coords_a = np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2 : 2 + nat]], dtype=np.float64)

    out = {}
    out["a08s_256"] = verify_and_bench_v8("A08-S_256", syms_a, coords_a, box_a, pretrained, tmap, args.so, dev)

    z = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_2x2x2.npz", allow_pickle=False)
    out["li6ps5cl_416"] = verify_and_bench_v8(
        "Li6PS5Cl_416", [str(x) for x in z["symbols"]], z["coords"], z["box"], pretrained, tmap, args.so, dev
    )

    z1 = np.load(args.root / "data" / "li6ps5cl" / "deepmd_pbesol" / "li6ps5cl_sys00_n52_seed_1x1x1.npz", allow_pickle=False)
    out["li6ps5cl_52"] = verify_and_bench_v8(
        "Li6PS5Cl_52", [str(x) for x in z1["symbols"]], z1["coords"], z1["box"], pretrained, tmap, args.so, dev
    )
    out["odd_n13_gate4"] = verify_and_bench_v8(
        "OddN_13", [str(x) for x in z1["symbols"][:13]], z1["coords"][:13], z1["box"], pretrained, tmap, args.so, dev, iters=80
    )

    # 3x3x3 (1,404) & 4x4x4 (3,328)
    syms1 = [str(x) for x in z1["symbols"]]
    coords1, box1 = z1["coords"], z1["box"]
    for rep, key in ((3, "li6ps5cl_1404"), (4, "li6ps5cl_3328")):
        s_list, c_list = [], []
        for ix in range(rep):
            for iy in range(rep):
                for iz in range(rep):
                    sh = ix * box1[0] + iy * box1[1] + iz * box1[2]
                    s_list.extend(syms1)
                    c_list.append(coords1 + sh[None, :])
        out[key] = verify_and_bench_v8(
            f"Li6PS5Cl_{len(s_list)}", s_list, np.concatenate(c_list, axis=0), box1 * float(rep), pretrained, tmap, args.so, dev, iters=50
        )

    out_p = args.root / "runs" / "swarm_a_ascend_v8_ascendc.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
