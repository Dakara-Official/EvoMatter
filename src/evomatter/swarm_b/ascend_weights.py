"""Pure-NumPy Cross-Chip Portable DPA4C Checkpoint & Ascend v8 Weight Packer.

Enables ZERO-`torch_npu`, ZERO-recompile weight transfer between NVIDIA CUDA (`v22_train` /
`pretrained-dev.pt`) and Huawei Ascend 910B4/910C (`libdpa4c_v8_ascendc.so` pure-ACL):
  - `extract_pretrained_pt_to_portable_npz`: converts `pretrained-dev.pt` (PyTorch) once into a
    compact ~260 KB `.npz` readable anywhere with pure NumPy (even Python 3.13 without PyTorch).
  - `export_portable_dpa4c_npz`: exports live CUDA fine-tuned `params` + `state` into the exact
    same portable `.npz` format after any Swarm B calibration iteration.
  - `pack_portable_npz_to_ascend_v8`: packs ANY portable `.npz` + active species order (`T_act <= 8`)
    into the exact 32B-aligned 53,336-float FP32 buffer expected by `dpa4c_v8_ascendc.asc`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

W_UB_TOTAL = 27992
FIT_W_REGION = 25344
W_GM_TOTAL = W_UB_TOTAL + FIT_W_REGION  # 53,336 float32 values (213,344 bytes)

SHORT_NAMES: Tuple[str, ...] = (
    "type_emb",
    "freqs",
    "rad_w0",
    "rad_w1",
    "pf_w0",
    "pf_w1",
    "wa1",
    "wa2",
    "wp2",
    "fit_w0",
    "fit_b0",
    "fit_w1",
    "fit_b1",
    "fit_w2",
    "fit_b2",
    "fit_w3",
    "fit_b3",
)


def _silu_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64, copy=False), -80.0, 80.0)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def pair_film_active_np(
    type_emb_act: np.ndarray,
    pf_w0: np.ndarray,
    pf_w1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact match to `dpa4c_analytic_engine._pair_film_active`."""
    te = np.asarray(type_emb_act, dtype=np.float32)
    t_act = int(te.shape[0])
    ti = np.broadcast_to(te[:, None, :], (t_act, t_act, 8))
    tj = np.broadcast_to(te[None, :, :], (t_act, t_act, 8))
    z = np.concatenate([ti, tj], axis=-1).reshape(t_act * t_act, 16)
    pre = z @ np.asarray(pf_w0, dtype=np.float32)
    h = _silu_np(pre[:, :48]) * pre[:, 48:]
    logits = (h @ np.asarray(pf_w1, dtype=np.float32)) * np.float32(0.1)
    base_shift = (ti + tj).reshape(t_act * t_act, 8)
    gamma = np.float32(1.0) + np.tanh(logits[:, :8]).astype(np.float32)
    beta = base_shift + np.tanh(logits[:, 8:16]).astype(np.float32)
    return np.ascontiguousarray(gamma, dtype=np.float32), np.ascontiguousarray(beta, dtype=np.float32)


def export_portable_dpa4c_npz(
    out_path: Path | str,
    params: Dict[str, Any],
    state: Any,
    extra_meta: Dict[str, Any] | None = None,
) -> Path:
    """Export live PyTorch `params` + `DPA4CModelState` to a portable pure-NumPy `.npz` checkpoint."""
    def _to_np(t: Any, dtype=np.float32) -> np.ndarray:
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().astype(dtype, copy=False)
        return np.asarray(t, dtype=dtype)

    out_bias_full = _to_np(state.out_bias_full, dtype=np.float64).copy().reshape(-1)
    # Write calibrated active-species bias back into the full 118-element vector
    u_ids = [int(i) for i in state.unique_type_ids]
    act_bias = _to_np(state.out_bias_act, dtype=np.float64).reshape(-1)
    for idx_local, gid in enumerate(u_ids):
        if idx_local < len(act_bias):
            out_bias_full[gid] = act_bias[idx_local]

    payload: Dict[str, Any] = {
        "mean": _to_np(state.mean, np.float32),
        "inv_std": _to_np(state.inv_std, np.float32),
        "out_bias_full": out_bias_full,
        "type_map_json": np.array(json.dumps(list(state.type_map), ensure_ascii=False)),
        "meta_json": np.array(json.dumps(extra_meta or {}, ensure_ascii=False)),
    }
    for k in SHORT_NAMES:
        payload[k] = _to_np(params[k], np.float32)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out), **payload)
    return out


def extract_pretrained_pt_to_portable_npz(pretrained_pt: Path | str, out_npz: Path | str) -> Path:
    """Extract all 118-element weights from a DeepMD/DPA4C `.pt` file to portable `.npz`."""
    import torch
    from model import DPA4CModelState

    pt_path = Path(pretrained_pt).resolve()
    state = DPA4CModelState(str(pt_path), (0,), torch.device("cpu"))
    params = {k: t.detach().clone().to(dtype=torch.float32) for k, t in state.init_param_specs}
    return export_portable_dpa4c_npz(
        out_npz,
        params,
        state,
        extra_meta={"source": pt_path.name, "kind": "pretrained_universal_118elem"},
    )


def pack_portable_npz_to_ascend_v8(
    npz_path: Path | str,
    species_order: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pack a portable `.npz` checkpoint into the exact 53,336-float FP32 Ascend v8 weight buffer.

    Matches `engines/ascend_cann/dpa4c_v8_bench.py::pack_dpa4c_weights_v8` layout bit-for-bit,
    requiring ONLY NumPy (zero PyTorch, zero `torch_npu`, zero kernel recompilations).
    """
    t_act = len(species_order)
    if t_act < 1 or t_act > 8:
        raise ValueError(f"v8_AscendC supports 1 <= T_act <= 8, got {t_act} ({list(species_order)})")

    z = np.load(str(npz_path), allow_pickle=False)
    type_map = json.loads(str(z["type_map_json"].item()))
    tmap_idx = {str(sym): i for i, sym in enumerate(type_map)}
    type_ids = []
    for sym in species_order:
        if sym not in tmap_idx:
            raise ValueError(f"Element '{sym}' not found in portable checkpoint type_map")
        type_ids.append(tmap_idx[sym])

    type_emb_full = np.asarray(z["type_emb"], dtype=np.float32)
    type_emb_act = np.ascontiguousarray(type_emb_full[type_ids], dtype=np.float32)
    out_bias_full = np.asarray(z["out_bias_full"], dtype=np.float64).reshape(-1)
    out_bias_act = np.ascontiguousarray(out_bias_full[type_ids], dtype=np.float32)

    gamma, beta = pair_film_active_np(type_emb_act, z["pf_w0"], z["pf_w1"])
    eye4 = np.eye(4, dtype=np.float32)
    A1 = np.asarray(z["wa1"], dtype=np.float32) + eye4
    A2 = np.asarray(z["wa2"], dtype=np.float32) + eye4

    buf = np.zeros((W_GM_TOTAL,), dtype=np.float32)
    buf[0:16] = np.asarray(z["freqs"], dtype=np.float32).reshape(-1)
    buf[16:784] = np.asarray(z["rad_w0"], dtype=np.float32).reshape(-1)
    buf[784:976] = np.asarray(z["rad_w1"], dtype=np.float32).reshape(-1)
    buf[976:992] = A1.reshape(-1)
    buf[992:1008] = A2.reshape(-1)
    buf[1008:1016] = np.asarray(z["wp2"], dtype=np.float32).reshape(-1)
    buf[1016:1086] = np.asarray(z["mean"], dtype=np.float32).reshape(-1)
    buf[1088:1158] = np.asarray(z["inv_std"], dtype=np.float32).reshape(-1)
    buf[1160:1256] = np.asarray(z["fit_b0"], dtype=np.float32).reshape(-1)
    buf[1256:1352] = np.asarray(z["fit_b1"], dtype=np.float32).reshape(-1)
    buf[1352:1448] = np.asarray(z["fit_b2"], dtype=np.float32).reshape(-1)
    buf[1448:1544] = np.asarray(z["fit_w3"], dtype=np.float32).reshape(-1)
    buf[1544] = float(np.asarray(z["fit_b3"], dtype=np.float32).reshape(()).item())

    w0 = np.asarray(z["fit_w0"], dtype=np.float32)  # [70, 96]
    w1 = np.asarray(z["fit_w1"], dtype=np.float32)  # [96, 96]
    w2 = np.asarray(z["fit_w2"], dtype=np.float32)  # [96, 96]
    buf[1552 : 1552 + 6720] = w0.reshape(-1)
    buf[1552 + 6912 : 1552 + 6912 + 9216] = w1.reshape(-1)
    buf[1552 + 16128 : 1552 + 16128 + 9216] = w2.reshape(-1)

    buf[26896 : 26896 + t_act * 8] = type_emb_act.reshape(-1)
    buf[26960 : 26960 + t_act] = out_bias_act.reshape(-1)
    buf[26968 : 26968 + t_act * t_act * 8] = gamma.reshape(-1)
    buf[27480 : 27480 + t_act * t_act * 8] = beta.reshape(-1)

    w0T_pad = np.zeros((96, 72), dtype=np.float32)
    w0T_pad[:, :70] = w0.T
    buf[27992 : 27992 + 6912] = w0T_pad.reshape(-1)
    buf[27992 + 6912 : 27992 + 6912 + 9216] = np.ascontiguousarray(w1.T).reshape(-1)
    buf[27992 + 16128 : 27992 + 16128 + 9216] = np.ascontiguousarray(w2.T).reshape(-1)

    meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z else {}
    meta.update({"species_order": list(species_order), "t_act": t_act, "w_gm_total": W_GM_TOTAL})
    return buf, meta
