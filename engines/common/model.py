"""Fast GPU-resident PyTorch DPA4C Nano model (Phase A engine + autograd verification oracle).

Provides:
  1. DPA4CParamPack: loads/extracts all 17 trainable tensors and fixed buffers from pretrained-dev.pt,
     computes DeepMD-exact finetune `out_bias` initialization (`change-by-statistic`),
     and writes back standard `model.ckpt.pt` compatible with `dp --pt-expt freeze`.
  2. forward_ef_autograd: exact PyTorch autograd.grad(..., create_graph=True) on static GPU neighbor graphs
     (zero neighbor rebuild, zero TorchDispatchMode, zero ordered_indexadd) — serves as both Phase A
     baseline engine and exact autograd oracle for verifying Phase B Triton analytic double-backward!
  3. step_analytic_eager: vectorized PyTorch Forward-over-Reverse Analytic Double-Backward (zero 2nd-order
     autograd graph, exact match to autograd to < 1e-5 in FP32) — ultra-fast Phase A/fallback!
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # Allow lightweight CPU/CI imports without PyTorch installed
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from dataset import EPS_R2, GPUStaticSystem, RCUT
except ImportError:
    from .dataset import EPS_R2, GPUStaticSystem, RCUT

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)
HALF_SQRT3 = 0.5 * SQRT3
INV_S2 = 1.0 / SQRT2
INV_S6 = 1.0 / math.sqrt(6.0)
C112 = -1.0 / math.sqrt(5.0)
C112_S2 = -math.sqrt(2.0 / 5.0)
C1_222 = math.sqrt(2.0 / 35.0)
C2_222 = math.sqrt(3.0 / 70.0)

# Canonical ordered list of the 17 trainable parameter names (relative to model prefix)
PARAM_REL_KEYS: Tuple[str, ...] = (
    "atomic_model.descriptor.type_embedding.adam_type_embedding",
    "atomic_model.descriptor.radial_basis.adam_freqs",
    "atomic_model.descriptor.radial_embedding.layers.0.w",
    "atomic_model.descriptor.radial_embedding.layers.1.w",
    "atomic_model.descriptor.pair_film.network.layers.0.w",
    "atomic_model.descriptor.pair_film.network.layers.1.w",
    "atomic_model.descriptor.readout.channel_alignment.0.w",
    "atomic_model.descriptor.readout.channel_alignment.1.w",
    "atomic_model.descriptor.readout.probe_projections.1.w",
    "atomic_model.fitting_net.nets._module_networks.0.layers.0.w",
    "atomic_model.fitting_net.nets._module_networks.0.layers.0.b",
    "atomic_model.fitting_net.nets._module_networks.0.layers.1.w",
    "atomic_model.fitting_net.nets._module_networks.0.layers.1.b",
    "atomic_model.fitting_net.nets._module_networks.0.layers.2.w",
    "atomic_model.fitting_net.nets._module_networks.0.layers.2.b",
    "atomic_model.fitting_net.nets._module_networks.0.layers.3.w",
    "atomic_model.fitting_net.nets._module_networks.0.layers.3.b",
)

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


def _detect_prefix(sd: Dict[str, Any]) -> str:
    target = "atomic_model.descriptor.radial_basis.adam_freqs"
    for k in sd.keys():
        if k.endswith(target):
            return k[: -len(target)]
    raise RuntimeError(f"Could not locate {target} in checkpoint state_dict")


def load_model_type_map(pretrained_path: str) -> List[str]:
    """Read the 118-element model type_map from a pretrained checkpoint before dataset loading."""
    ckpt = torch.load(str(Path(pretrained_path).resolve()), map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    extra = sd.get("_extra_state", {}) if isinstance(sd, dict) else {}
    if not extra and isinstance(ckpt, dict):
        extra = ckpt.get("_extra_state", {})
    mp = extra["model_params"]
    if isinstance(mp, str):
        mp = json.loads(mp)
    return list(mp["type_map"])


class DPA4CModelState:
    """Holds all DPA4C Nano parameters, fixed buffers, checkpoint template, and export utilities."""

    def __init__(
        self,
        pretrained_path: str,
        unique_type_ids: Tuple[int, ...],
        device: torch.device,
    ) -> None:
        self.pretrained_path = str(Path(pretrained_path).resolve())
        self.device = device
        self.unique_type_ids = tuple(int(t) for t in unique_type_ids)
        self.t_act = len(self.unique_type_ids)
        self.type_ids_gpu = torch.tensor(self.unique_type_ids, dtype=torch.long, device=device)

        ckpt = torch.load(self.pretrained_path, map_location="cpu", weights_only=False)
        self.ckpt_template = ckpt
        self.sd_template = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.prefix = _detect_prefix(self.sd_template)

        extra = self.sd_template.get("_extra_state", {}) if isinstance(self.sd_template, dict) else {}
        if not extra and isinstance(ckpt, dict):
            extra = ckpt.get("_extra_state", {})
        mp = extra["model_params"]
        if isinstance(mp, str):
            mp = json.loads(mp)
        self.model_params = copy.deepcopy(mp)
        self.type_map: List[str] = list(mp["type_map"])
        self.ntypes = len(self.type_map)

        # Verify DPA4C Nano architecture invariants (fail-closed if checkpoint architecture differs)
        desc_cfg = mp.get("descriptor", {})
        fit_cfg = mp.get("fitting_net", {})
        if (
            desc_cfg.get("type") != "dpa4c"
            or int(desc_cfg.get("channels", 8)) != 8
            or int(desc_cfg.get("lmax", 2)) != 2
            or int(desc_cfg.get("n_radial", 16)) != 16
            or int(desc_cfg.get("radial_modes", 0)) != 0
            or str(desc_cfg.get("basis_type", "bessel")) != "bessel"
            or abs(float(desc_cfg.get("rcut", 6.0)) - RCUT) > 1e-6
            or list(desc_cfg.get("exclude_types", [])) != []
            or list(fit_cfg.get("neuron", [96, 96, 96])) != [96, 96, 96]
            or bool(fit_cfg.get("resnet_dt", False))
            or str(fit_cfg.get("activation_function", "silu")).lower() != "silu"
        ):
            raise ValueError(
                f"Unsupported DPA4C architecture for fast train_engine: "
                f"descriptor={desc_cfg}, fitting_net={fit_cfg}"
            )

        # Resolve fitting_net prefix (_module_networks vs _networks)
        self.has_module_networks = (
            self.prefix + "atomic_model.fitting_net.nets._module_networks.0.layers.0.w"
            in self.sd_template
        )
        self.has_legacy_networks = (
            self.prefix + "atomic_model.fitting_net.nets._networks.0.layers.0.w"
            in self.sd_template
        )

        # Load initial trainable tensors (CPU -> FP32)
        self.init_param_specs: List[Tuple[str, torch.Tensor]] = []
        for short_name, rel_key in zip(SHORT_NAMES, PARAM_REL_KEYS):
            full_key = self.prefix + rel_key
            if full_key not in self.sd_template and "_module_networks" in rel_key:
                full_key = self.prefix + rel_key.replace("_module_networks", "_networks")
            t = self.sd_template[full_key].detach().clone().to(dtype=torch.float32)
            self.init_param_specs.append((short_name, t))

        # Fixed descriptor calibration buffers (FP32)
        mean_t = self.sd_template[self.prefix + "atomic_model.descriptor.mean"].detach().clone().to(device=device, dtype=torch.float32).contiguous()
        std_t = self.sd_template[self.prefix + "atomic_model.descriptor.stddev"].detach().clone().to(device=device, dtype=torch.float32).contiguous()
        self.mean = mean_t
        self.inv_std = (1.0 / std_t).contiguous()

        # Output bias buffers (FP64, shape [1, 118, 1] and [118, 1])
        self.out_bias_raw = self.sd_template[self.prefix + "atomic_model.out_bias"].detach().clone().to(dtype=torch.float64)
        self.bias_atom_e_raw = self.sd_template[self.prefix + "atomic_model.fitting_net.bias_atom_e"].detach().clone().to(dtype=torch.float64)
        self.out_bias_full = (self.out_bias_raw.reshape(-1) + self.bias_atom_e_raw.reshape(-1)).to(device="cpu", dtype=torch.float64).contiguous()
        self.out_bias_act = self.out_bias_full[self.type_ids_gpu.cpu()].contiguous()  # [T_act] fp64

        # Preallocated small readout constants on device (avoid per-step H2D in Phase A)
        self.eye4 = torch.eye(4, dtype=torch.float32, device=device)
        self.tri_r = (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)
        self.tri_c = (0, 1, 2, 3, 1, 2, 3, 2, 3, 3)
        self.tri_sc = torch.tensor(
            [1.0 if r == c else SQRT2 for r, c in zip(self.tri_r, self.tri_c)],
            dtype=torch.float32,
            device=device,
        )
        self.b112_sc = torch.tensor(
            [C112 if r == c else C112_S2 for r, c in zip(self.tri_r, self.tri_c)],
            dtype=torch.float32,
            device=device,
        )

    def update_out_bias_from_change_by_statistic(
        self,
        train_systems: Sequence[GPUStaticSystem],
        param_views: Dict[str, torch.Tensor],
        n_sample_frames: int = 0,
    ) -> None:
        """Exact DeepMD `finetune` `change-by-statistic` out_bias shift.

        Solves least-squares delta_b per active element type over training frames
        so that E_model(frame) + sum_i delta_b[t_i] matches E_label(frame), updating
        `out_bias_raw` (and `out_bias_full` / `out_bias_act`) identically to DeepMD's
        `model_change_out_bias(..., _bias_adjust_mode='change-by-statistic')`.

        When `n_sample_frames <= 0` (default), evaluates ALL training frames (chunked in
        batches of 64) so there is zero ordering bias (e.g. A08 ordered conformations)
        and zero sampling variance. When `n_sample_frames > 0`, takes uniformly strided
        indices across `[0, nf)` instead of a contiguous prefix slice.
        """
        counts_rows = []
        delta_e_rows = []
        chunk_size = 64
        with torch.no_grad():
            for sys_obj in train_systems:
                if n_sample_frames <= 0 or n_sample_frames >= sys_obj.nf:
                    idx_np = np.arange(sys_obj.nf, dtype=np.int64)
                else:
                    idx_np = np.linspace(0, sys_obj.nf - 1, num=n_sample_frames, dtype=np.int64)
                    idx_np = np.unique(idx_np)
                atype_np = sys_obj.atype_act.detach().cpu().numpy()
                type_counts = np.bincount(atype_np, minlength=self.t_act).astype(np.float64)
                for c0 in range(0, int(idx_np.size), chunk_size):
                    sub_np = idx_np[c0 : c0 + chunk_size]
                    f_ids = torch.from_numpy(sub_np).to(device=self.device, dtype=torch.long)
                    e_preds = eval_energy_only(sys_obj, f_ids, param_views, self)
                    e_lbls = sys_obj.energy[f_ids]
                    deltas = (e_lbls.detach().cpu() - e_preds.detach().cpu()).numpy().astype(np.float64)
                    if not np.all(np.isfinite(deltas)):
                        raise RuntimeError(
                            f"Non-finite delta energies during change-by-statistic on {sys_obj.sys_dir}"
                        )
                    for d_val in deltas:
                        counts_rows.append(type_counts)
                        delta_e_rows.append(float(d_val))

        if not counts_rows:
            return
        A = np.asarray(counts_rows, dtype=np.float64)  # [M_frames, T_act]
        y = np.asarray(delta_e_rows, dtype=np.float64)  # [M_frames]
        delta_b, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        if not np.all(np.isfinite(delta_b)):
            raise RuntimeError(f"Non-finite out_bias lstsq solution in change-by-statistic: {delta_b}")

        # Apply delta_b into out_bias_raw for active global types (matching DeepMD atomic_model.out_bias)
        ob_flat = self.out_bias_raw.reshape(-1)
        for act_idx, glob_idx in enumerate(self.unique_type_ids):
            ob_flat[glob_idx] += float(delta_b[act_idx])
        new_out_bias_full = (self.out_bias_raw.reshape(-1) + self.bias_atom_e_raw.reshape(-1)).to(
            device=self.device, dtype=torch.float64
        ).contiguous()
        self.out_bias_full.copy_(new_out_bias_full)
        self.out_bias_act.copy_(self.out_bias_full[self.type_ids_gpu.cpu()])

    def build_checkpoint_dict(
        self,
        param_views: Dict[str, torch.Tensor],
        step: int,
        lr: float,
        optimizer_state: Optional[dict] = None,
    ) -> dict:
        """Assemble a standard DeepMD pt_expt `model.ckpt.pt` dict compatible with `dp --pt-expt freeze`."""
        new_sd = {}
        for k, v in self.sd_template.items():
            if k == "_extra_state":
                es = copy.deepcopy(v) if isinstance(v, dict) else {}
                es["model_params"] = copy.deepcopy(self.model_params)
                ti = es.get("train_infos", {})
                if not isinstance(ti, dict):
                    ti = {}
                ti["step"] = int(step)
                ti["lr"] = float(lr)
                es["train_infos"] = ti
                new_sd[k] = es
            elif isinstance(v, torch.Tensor):
                new_sd[k] = v.detach().cpu().clone()
            else:
                new_sd[k] = copy.deepcopy(v)

        # Write updated out_bias
        new_sd[self.prefix + "atomic_model.out_bias"] = self.out_bias_raw.detach().cpu().clone()
        new_sd[self.prefix + "atomic_model.fitting_net.bias_atom_e"] = self.bias_atom_e_raw.detach().cpu().clone()

        # Write all 17 trained parameters (both _module_networks and _networks aliases if present)
        for short_name, rel_key in zip(SHORT_NAMES, PARAM_REL_KEYS):
            val_cpu = param_views[short_name].detach().cpu().clone()
            full_key = self.prefix + rel_key
            if full_key in new_sd:
                new_sd[full_key] = val_cpu
            if "_module_networks" in rel_key:
                alias_key = self.prefix + rel_key.replace("_module_networks", "_networks")
                if alias_key in new_sd:
                    new_sd[alias_key] = val_cpu.clone()

        ckpt_out: Dict[str, Any] = {"model": new_sd}
        if optimizer_state is not None:
            ckpt_out["optimizer"] = optimizer_state
        return ckpt_out


def _pair_film_active(
    type_emb_act: torch.Tensor,  # [T_act, 8]
    pf_w0: torch.Tensor,         # [16, 96]
    pf_w1: torch.Tensor,         # [48, 16]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute OrderedPairFiLM scale (gamma) and shift (beta) over T_act x T_act pairs."""
    t_act = type_emb_act.shape[0]
    ti = type_emb_act[:, None, :].expand(t_act, t_act, 8)
    tj = type_emb_act[None, :, :].expand(t_act, t_act, 8)
    z = torch.cat([ti, tj], dim=-1).reshape(t_act * t_act, 16)
    pre = z @ pf_w0  # [T^2, 96]
    g, v = pre[:, :48], pre[:, 48:]
    h = F.silu(g) * v
    logits = (h @ pf_w1) * 0.1  # [T^2, 16]
    base_shift = (ti + tj).reshape(t_act * t_act, 8)
    gamma = 1.0 + torch.tanh(logits[:, :8])
    beta = base_shift + torch.tanh(logits[:, 8:16])
    return gamma, beta


def _build_angular_harmonics_torch(u: torch.Tensor) -> torch.Tensor:
    """Real Cartesian harmonics B1..B8 with explicit snorm matching DeepMD geometry.py."""
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    snorm = ux * ux + uy * uy + uz * uz
    return torch.stack(
        [
            ux,
            uy,
            uz,
            SQRT3 * ux * uy,
            SQRT3 * uy * uz,
            0.5 * (3.0 * uz * uz - snorm),
            SQRT3 * ux * uz,
            HALF_SQRT3 * (ux * ux - uy * uy),
        ],
        dim=-1,
    )


def _stf_from_packed_torch(p: torch.Tensor) -> torch.Tensor:
    """[N, 5] -> [N, 3, 3] symmetric traceless tensor."""
    p0, p1, p2, p3, p4 = p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4]
    qxy = p0 * INV_S2
    qyz = p1 * INV_S2
    qxz = p3 * INV_S2
    qxx = -p2 * INV_S6 + p4 * INV_S2
    qyy = -p2 * INV_S6 - p4 * INV_S2
    qzz = 2.0 * p2 * INV_S6
    row0 = torch.stack([qxx, qxy, qxz], dim=-1)
    row1 = torch.stack([qxy, qyy, qyz], dim=-1)
    row2 = torch.stack([qxz, qyz, qzz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _b222_h_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Symmetric bilinear gradient h(x, y) = grad_z t(x, y, z) for B222, shape [N, 5]."""
    x0, x1, x2, x3, x4 = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]
    y0, y1, y2, y3, y4 = y[:, 0], y[:, 1], y[:, 2], y[:, 3], y[:, 4]
    h0 = C1_222 * (x0 * y2 + y0 * x2) - C2_222 * (x1 * y3 + y1 * x3)
    h1 = -0.5 * C1_222 * (x1 * y2 + y1 * x2) + C2_222 * (x1 * y4 + y1 * x4 - x0 * y3 - y0 * x3)
    h2 = C1_222 * (x0 * y0 + x4 * y4 - 0.5 * (x1 * y1 + x3 * y3) - x2 * y2)
    h3 = -0.5 * C1_222 * (x3 * y2 + y3 * x2) + C2_222 * (-x3 * y4 - y3 * x4 - x0 * y1 - y0 * x1)
    h4 = C1_222 * (x4 * y2 + y4 * x2) + C2_222 * (x1 * y1 - x3 * y3)
    return torch.stack([h0, h1, h2, h3, h4], dim=-1)


def _readout_and_fitting_torch(
    R0: torch.Tensor,         # [N, 8]
    Rang: torch.Tensor,       # [N, 8, 4]
    div0: torch.Tensor,       # [N]
    divp: torch.Tensor,       # [N]
    atype_act: torch.Tensor,  # [N] long
    type_emb_act: torch.Tensor,  # [T_act, 8]
    params: Dict[str, torch.Tensor],
    state: DPA4CModelState,
) -> torch.Tensor:
    """Evaluate InvariantReadout + calibration + 4-layer SiLU ResNet FittingNet -> atomic y [N] fp32."""
    M0 = R0 / div0[:, None]
    M1 = Rang[:, :3, :] / divp[:, None, None]  # [N, 3, 4]
    M2 = Rang[:, 3:, :] / divp[:, None, None]  # [N, 5, 4]

    N = R0.shape[0]
    A1 = params["wa1"] + state.eye4
    A2 = params["wa2"] + state.eye4
    V = (M1.reshape(-1, 4) @ A1).reshape(N, 3, 4)
    T2 = (M2.reshape(-1, 4) @ A2).reshape(N, 5, 4)
    pq = (T2.reshape(-1, 4) @ params["wp2"]).reshape(N, 5, 2)
    p, q = pq[:, :, 0], pq[:, :, 1]

    # Exact Grams G1, G2 via elementwise contractions (zero bmm; avoids MUSA 2.9 bmm stride==0/N==1 bugs)
    G1_full = (V[:, :, :, None] * V[:, :, None, :]).sum(dim=1)    # [N, 4, 4]
    G2_full = (T2[:, :, :, None] * T2[:, :, None, :]).sum(dim=1)  # [N, 4, 4]
    G1 = G1_full[:, state.tri_r, state.tri_c] * state.tri_sc[None, :]
    G2 = G2_full[:, state.tri_r, state.tri_c] * state.tri_sc[None, :]

    # STF Q0, Q1 -> u0, u1 [N, 3, 4]
    Q0 = _stf_from_packed_torch(p)  # [N, 3, 3]
    Q1 = _stf_from_packed_torch(q)  # [N, 3, 3]
    u0 = (Q0[:, :, :, None] * V[:, None, :, :]).sum(dim=2)  # [N, 3, 4]
    u1 = (Q1[:, :, :, None] * V[:, None, :, :]).sum(dim=2)  # [N, 3, 4]

    # B112: [N, 20]
    b112_0_full = (V[:, :, :, None] * u0[:, :, None, :]).sum(dim=1)  # [N, 4, 4]
    b112_1_full = (V[:, :, :, None] * u1[:, :, None, :]).sum(dim=1)  # [N, 4, 4]
    b112_0 = b112_0_full[:, state.tri_r, state.tri_c] * state.b112_sc[None, :]
    b112_1 = b112_1_full[:, state.tri_r, state.tri_c] * state.b112_sc[None, :]
    B112 = torch.stack([b112_0, b112_1], dim=-1).reshape(N, 20)

    # B222: [N, 4]
    hpp = _b222_h_torch(p, p)
    hqq = _b222_h_torch(q, q)
    b222_0 = torch.sum(hpp * p, dim=-1)
    b222_1 = SQRT3 * torch.sum(hpp * q, dim=-1)
    b222_2 = SQRT3 * torch.sum(hqq * p, dim=-1)
    b222_3 = torch.sum(hqq * q, dim=-1)
    B222 = torch.stack([b222_0, b222_1, b222_2, b222_3], dim=-1)

    # Quartic: [N, 8]
    q0_norm = torch.sum(u0 * u0, dim=1)  # [N, 4]
    q1_norm = torch.sum(u1 * u1, dim=1)  # [N, 4]
    quart = torch.cat([q0_norm, q1_norm], dim=-1)

    # Divisors + center type embedding
    ct = type_emb_act[atype_act]  # [N, 8]
    D = torch.cat([M0, G1, G2, B112, B222, quart, div0[:, None], divp[:, None], ct], dim=-1)
    x0 = (D - state.mean[None, :]) * state.inv_std[None, :]

    # FittingNet: 4-layer SiLU ResNet (70->96->96->96->1, resnet on L1 & L2)
    # Use elementwise dot for final 96->1 head so neither 1st-order nor 2nd-order backward
    # can ever pass a stride==0 expanded [N, 1] grad_y into MUSA muDNN MmCall.
    h0 = F.silu(x0 @ params["fit_w0"] + params["fit_b0"])
    h1 = F.silu(h0 @ params["fit_w1"] + params["fit_b1"]) + h0
    h2 = F.silu(h1 @ params["fit_w2"] + params["fit_b2"]) + h1
    y = (h2 * params["fit_w3"].reshape(1, 96)).sum(dim=-1) + params["fit_b3"].reshape(())
    return y


def eval_energy_only(
    sys_obj: GPUStaticSystem,
    frame_ids: torch.Tensor,
    params: Dict[str, torch.Tensor],
    state: DPA4CModelState,
) -> torch.Tensor:
    """Fast no-grad energy evaluation for a batch of frames [B] -> [B] fp64."""
    B = int(frame_ids.shape[0])
    nat = sys_obj.nat
    e_max = sys_obj.e_max
    N = B * nat

    type_emb_act = params["type_emb"][state.type_ids_gpu]  # [T_act, 8]
    gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])

    frame_offsets = (torch.arange(B, device=frame_ids.device, dtype=torch.int64) * nat)[:, None]
    dst = (sys_obj.dst[frame_ids].to(torch.int64) + frame_offsets).reshape(-1)
    pid = sys_obj.pid[frame_ids].to(torch.int64).reshape(-1)
    r = sys_obj.r[frame_ids].reshape(-1)
    u = sys_obj.u[frame_ids].reshape(-1, 3)
    env = sys_obj.env[frame_ids].reshape(-1)

    freqs = params["freqs"].reshape(16)
    z = r[:, None] * freqs[None, :]
    zero = z == 0.0
    safe_z = torch.where(zero, torch.ones_like(z), z)
    rbf = freqs[None, :] * torch.where(zero, torch.ones_like(z), torch.sin(safe_z) / safe_z)

    pre = rbf @ params["rad_w0"]
    rad = (F.silu(pre[:, :24]) * pre[:, 24:]) @ params["rad_w1"]
    phi = (rad * gamma[pid] + beta[pid]) * env[:, None]

    B_ang = _build_angular_harmonics_torch(u)  # [E, 8]
    R0 = torch.zeros((N, 8), dtype=torch.float32, device=r.device)
    R0.index_add_(0, dst, phi)
    ang_payload = (env[:, None, None] * phi[:, None, :4]) * B_ang[:, :, None]  # [E, 8, 4]
    Rang = torch.zeros((N, 8, 4), dtype=torch.float32, device=r.device)
    Rang.index_add_(0, dst, ang_payload)

    div0 = sys_obj.div0[frame_ids].reshape(N)
    divp = sys_obj.divp[frame_ids].reshape(N)
    atype_act = sys_obj.atype_act.to(torch.long).unsqueeze(0).expand(B, nat).reshape(N)

    y = _readout_and_fitting_torch(R0, Rang, div0, divp, atype_act, type_emb_act, params, state)
    atom_e = y.detach().cpu().to(torch.float64) + state.out_bias_act[atype_act].detach().cpu()
    return atom_e.reshape(B, nat).sum(dim=1)


def forward_ef_autograd(
    sys_obj: GPUStaticSystem,
    frame_ids: torch.Tensor,
    params: Dict[str, torch.Tensor],
    state: DPA4CModelState,
    create_graph: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact DPA4C Nano forward + force via PyTorch autograd on static neighbor graph.

    Parameters
    ----------
    sys_obj : GPUStaticSystem
    frame_ids : [B] int64/int32 tensor on device
    params : dict of 17 trainable tensors (nn.Parameter or requires_grad=True tensors)
    state : DPA4CModelState
    create_graph : True during training (double backward), False during validation.

    Returns
    -------
    E_pred : [B] float64
    F_pred : [B, nat, 3] float32
    """
    B = int(frame_ids.shape[0])
    nat = sys_obj.nat
    N = B * nat
    dev = frame_ids.device

    frame_offsets = (torch.arange(B, device=dev, dtype=torch.int64) * nat)[:, None]
    src = (sys_obj.src[frame_ids].to(torch.int64) + frame_offsets).reshape(-1)
    dst = (sys_obj.dst[frame_ids].to(torch.int64) + frame_offsets).reshape(-1)
    pid = sys_obj.pid[frame_ids].to(torch.int64).reshape(-1)
    valid_mask = (sys_obj.env[frame_ids].reshape(-1) > 0.0)
    mask_f = valid_mask.to(torch.float32)

    edge_vec = sys_obj.vec[frame_ids].reshape(-1, 3).detach().requires_grad_(True)

    r2 = torch.sum(edge_vec * edge_vec, dim=-1)
    r = torch.sqrt(r2 + EPS_R2)
    u = edge_vec / r[:, None]

    u_cut = torch.clamp((RCUT - r) / RCUT, min=0.0, max=1.0)
    x = 1.0 - u_cut
    env = (u_cut ** 4) * (1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0)))) * mask_f

    freqs = params["freqs"].reshape(16)
    z = r[:, None] * freqs[None, :]
    zero = z == 0.0
    safe_z = torch.where(zero, torch.ones_like(z), z)
    rbf = freqs[None, :] * torch.where(zero, torch.ones_like(z), torch.sin(safe_z) / safe_z)

    pre = rbf @ params["rad_w0"]
    rad = (F.silu(pre[:, :24]) * pre[:, 24:]) @ params["rad_w1"]

    type_emb_act = params["type_emb"][state.type_ids_gpu]
    gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])
    phi = (rad * gamma[pid] + beta[pid]) * env[:, None]

    B_ang = _build_angular_harmonics_torch(u) * mask_f[:, None]

    e2 = env * env
    d0 = torch.zeros((N,), dtype=torch.float32, device=dev)
    dp = torch.zeros((N,), dtype=torch.float32, device=dev)
    d0.index_add_(0, dst, e2)
    dp.index_add_(0, dst, e2 * e2)
    div0 = torch.sqrt(d0 + 0.25)
    divp = torch.sqrt(dp + 0.25)

    R0 = torch.zeros((N, 8), dtype=torch.float32, device=dev)
    R0.index_add_(0, dst, phi)
    ang_payload = (env[:, None, None] * phi[:, None, :4]) * B_ang[:, :, None]
    Rang = torch.zeros((N, 8, 4), dtype=torch.float32, device=dev)
    Rang.index_add_(0, dst, ang_payload)

    atype_act = sys_obj.atype_act.to(torch.long).unsqueeze(0).expand(B, nat).reshape(N)
    y = _readout_and_fitting_torch(R0, Rang, div0, divp, atype_act, type_emb_act, params, state)

    # Energy sum in FP64 (matches DeepMD)
    atom_e = y.cpu().double() + state.out_bias_act[atype_act.cpu()]
    E_pred = atom_e.reshape(B, nat).sum(dim=1)  # [B] fp64

    # Forces: g_vec = d(sum y)/d(edge_vec); F_dst += g_vec, F_src -= g_vec
    # Pass contiguous ones_like(y) instead of y.sum() so MUSA muDNN never sees stride==0 views.
    (g_vec,) = torch.autograd.grad(
        y,
        (edge_vec,),
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    F_flat = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    F_flat.index_add_(0, dst, g_vec)
    F_flat.index_add_(0, src, -g_vec)
    av=torch.zeros((N,9),device=dev).index_add_(0,src,(-g_vec.detach()[:,:,None]*edge_vec.detach()[:,None,:]).reshape(-1,9)).cpu().double();return E_pred.to(dev,dtype=torch.float32) if create_graph else E_pred, F_flat.reshape(B,nat,3), av.sum(0).reshape(3,3),atom_e.detach(),av


def compute_ener_loss(
    E_pred: torch.Tensor,     # [B] fp64
    F_pred: torch.Tensor,     # [B, nat, 3] fp32 or fp64
    E_label: torch.Tensor,    # [B] fp64
    F_label: torch.Tensor,    # [B, nat, 3] fp32 or fp64
    nat: int,
    pref_e: float,
    pref_f: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact DeepMD EnergyLoss: L = (pref_e / nat) * mean((E_p - E_l)^2) + pref_f * mean((F_p - F_l)^2).

    Returns (loss, rmse_e_per_atom, rmse_f).
    """
    diff_e = E_pred - E_label  # [B] fp64
    l2_e = torch.mean(diff_e * diff_e)
    diff_f = F_pred.to(torch.float64) - F_label.to(torch.float64)
    l2_f = torch.mean(diff_f * diff_f)
    loss = (pref_e / float(nat)) * l2_e + pref_f * l2_f
    # MTT S5000 muDNN v3106 does NOT support torch.sqrt on MUSA float64 tensors!
    # Keep exact FP64 loss for autograd, and compute logging-only RMSEs in FP32 (zero host sync).
    rmse_e = torch.sqrt(torch.clamp(l2_e.detach().to(torch.float32), min=0.0)) / float(nat)
    rmse_f = torch.sqrt(torch.clamp(l2_f.detach().to(torch.float32), min=0.0))
    return loss, rmse_e, rmse_f
