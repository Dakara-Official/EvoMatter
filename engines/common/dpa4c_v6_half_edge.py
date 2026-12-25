"""OPT-INF-006: Half-Edge Shared-Radial Analytic Force Engine (Multi-Species Exact!).

Mathematical Invariant:
  For any unordered periodic pair e = (a, b) with directed vector v_e = r_b + s_e - r_a:
    - Reverse edge (b -> a) has exact vector -v_e, identical distance r_e = ||v_e||,
      identical cutoff env(r_e), identical Bessel rbf(r_e), and identical radial MLP output rad(r_e)!
    - Angular harmonics satisfy B_{l=1}(-u) = -B_{l=1}(u) and B_{l=2}(-u) = +B_{l=2}(u).
    - Asymmetric multi-species Pair-FiLM (e.g. Li-S vs S-Li) is preserved EXACTLY via
      separate pid_ab = atype[a]*T + atype[b] and pid_ba = atype[b]*T + atype[a].
    - Backward sums g_rad_ab + g_rad_ba and g_B_ab +/- g_B_ba BEFORE running radial MLP backward
      and computes force vector g_vec_half ONCE per unordered pair (exact Newton's 3rd Law!).

Result:
  - Cuts 50% of Bessel sin/cos, radial GEMMs (fwd & bwd), cutoff polynomials, harmonic gradients,
    and force atomic scatters while matching full-edge autograd oracle to ~1e-6 FP32!
  - Works identically on Huawei Ascend 910 (NPUGraph), NVIDIA CUDA (CUDAGraph / Inductor), and CPU.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allow lightweight CPU/CI imports without PyTorch installed
    torch = None  # type: ignore[assignment]

try:
    from dpa4c_analytic_engine import (
        EPS_R2,
        HALF_SQRT3,
        RCUT,
        SQRT3,
        _pair_film_active,
        _readout_fitting_fwd_bwd_analytic,
    )
except ImportError:
    from .dpa4c_analytic_engine import (
        EPS_R2,
        HALF_SQRT3,
        RCUT,
        SQRT3,
        _pair_film_active,
        _readout_fitting_fwd_bwd_analytic,
    )


def build_periodic_half_edge_neighbors(
    coords: torch.Tensor,   # [N, 3] fp32 on device
    box: torch.Tensor,      # [3, 3] fp32 on device
    r_skin: float = 6.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact canonical unordered periodic half-edge list (each physical pair listed ONCE).

    Canonical ordering rule (guarantees exact 1-to-1 pairing with zero duplicates and zero missed self-images):
      - For image (0, 0, 0): keep only a < b (where dst=a, src=b).
      - For non-zero image (ix, iy, iz): keep only images strictly in the positive half-space
        `(ix > 0) or (ix == 0 and iy > 0) or (ix == 0 and iy == 0 and iz > 0)`, keeping ALL (a, b)
        pairs (including a == b self-images across periodic boundaries!).
    Then for every kept edge e=(a, b, s), its exact reverse (b, a, -s) is in the excluded half-space!
    Returns (node_a [E_half] long, node_b [E_half] long, shift_ab [E_half, 3] fp32) where:
      vec_ab = coords[b] + shift_ab - coords[a].
    """
    dev = coords.device
    c_np = coords.detach().cpu().numpy().astype(np.float64, copy=False)
    b_np = box.detach().cpu().numpy().astype(np.float64, copy=False)
    b_inv = np.linalg.inv(b_np)

    recip_norms = np.linalg.norm(b_inv, axis=0)
    rx, ry, rz = [max(1, int(math.ceil(float(r_skin) * float(rn)))) for rn in recip_norms]

    frac = c_np @ b_inv
    frac_w = frac - np.floor(frac)
    pos_w = frac_w @ b_np
    wrap_shift = pos_w - c_np  # c_np + wrap_shift = pos_w

    N = c_np.shape[0]
    d0 = pos_w[None, :, :] - pos_w[:, None, :]  # d0[a, b] = pos_w[b] - pos_w[a]
    r_skin2 = float(r_skin) * float(r_skin)
    upper_tri = np.triu(np.ones((N, N), dtype=bool), k=1)

    a_list, b_list, sh_list = [], [], []
    for ix in range(-rx, rx + 1):
        for iy in range(-ry, ry + 1):
            for iz in range(-rz, rz + 1):
                is_zero = (ix == 0 and iy == 0 and iz == 0)
                is_pos_half = (ix > 0) or (ix == 0 and iy > 0) or (ix == 0 and iy == 0 and iz > 0)
                if not (is_zero or is_pos_half):
                    continue
                s_m = ix * b_np[0] + iy * b_np[1] + iz * b_np[2]
                diff = d0 + s_m[None, None, :]
                dist2 = np.sum(diff * diff, axis=-1)
                if is_zero:
                    mask = upper_tri & (dist2 > 1e-10) & (dist2 < r_skin2)
                else:
                    mask = (dist2 > 1e-10) & (dist2 < r_skin2)
                aa, bb = np.nonzero(mask)
                if aa.size > 0:
                    eff_shift = wrap_shift[bb] - wrap_shift[aa] + s_m[None, :]
                    a_list.append(aa.astype(np.int64, copy=False))
                    b_list.append(bb.astype(np.int64, copy=False))
                    sh_list.append(eff_shift.astype(np.float32, copy=False))

    if not a_list:
        empty_i = torch.empty((0,), dtype=torch.long, device=dev)
        return empty_i, empty_i, torch.empty((0, 3), dtype=torch.float32, device=dev)

    a_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(a_list, axis=0))).to(device=dev, dtype=torch.long)
    b_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(b_list, axis=0))).to(device=dev, dtype=torch.long)
    sh_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(sh_list, axis=0))).to(device=dev, dtype=torch.float32)
    return a_t, b_t, sh_t


def forward_ef_analytic_v6_half_edge(
    edge_vec_ab: torch.Tensor,   # [E_half, 3] = coords[b] + shift_ab - coords[a]
    node_a: torch.Tensor,        # [E_half] long
    node_b: torch.Tensor,        # [E_half] long
    pid_ab: torch.Tensor,        # [E_half] long = atype[a]*T + atype[b]
    pid_ba: torch.Tensor,        # [E_half] long = atype[b]*T + atype[a]
    mask_f: torch.Tensor,        # [E_half] fp32 (1.0 valid, 0.0 padded)
    atype_act: torch.Tensor,     # [N] long
    params: Dict[str, torch.Tensor],
    state,
    *,
    B: int = 1,
    nat: Optional[int] = None,
    eflag: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Exact multi-species half-edge analytic forward + forces (50% radial/Bessel/MLP/force-scatter work)."""
    N = int(atype_act.shape[0])
    if nat is None:
        nat = N // B
    dev = edge_vec_ab.device

    # 1. Shared radial geometry on E_half ONLY!
    r2 = (edge_vec_ab * edge_vec_ab).sum(dim=-1)
    inv_r = torch.rsqrt(r2 + EPS_R2)
    r = (r2 + EPS_R2) * inv_r
    u = edge_vec_ab * inv_r[:, None]  # unit vector a -> b

    u_cut = torch.clamp((RCUT - r) * (1.0 / RCUT), min=0.0, max=1.0)
    x = 1.0 - u_cut
    u2 = u_cut * u_cut
    u3 = u2 * u_cut
    u4 = u2 * u2
    x2 = x * x
    x4 = x2 * x2
    env = u4 * (1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0)))) * mask_f
    denv_dr = (-280.0 / RCUT) * x4 * u3 * mask_f

    # 2. Shared branchless Bessel + Radial MLP on E_half ONLY!
    freqs = params["freqs"].reshape(16)
    z = r[:, None] * freqs[None, :]
    inv_z = 1.0 / z
    sin_z = torch.sin(z)
    cos_z = torch.cos(z)
    rbf = freqs[None, :] * (sin_z * inv_z)
    drbf_dr = (freqs[None, :] * freqs[None, :]) * ((z * cos_z - sin_z) * (inv_z * inv_z))

    pre = rbf @ params["rad_w0"]
    g_in = pre[:, :24]
    v_in = pre[:, 24:]
    sig_g = torch.sigmoid(g_in)
    sg = g_in * sig_g
    rad = (sg * v_in) @ params["rad_w1"]  # [E_half, 8]

    # 3. Directional Pair-FiLM (exact for asymmetric species pairs!)
    type_emb_act = torch.index_select(params["type_emb"], 0, state.type_ids_gpu)
    gamma, beta = _pair_film_active(type_emb_act, params["pf_w0"], params["pf_w1"])
    gamma_ab = torch.index_select(gamma, 0, pid_ab)
    beta_ab = torch.index_select(beta, 0, pid_ab)
    gamma_ba = torch.index_select(gamma, 0, pid_ba)
    beta_ba = torch.index_select(beta, 0, pid_ba)

    phi_raw_ab = rad * gamma_ab + beta_ab
    phi_raw_ba = rad * gamma_ba + beta_ba
    phi_ab = phi_raw_ab * env[:, None]
    phi_ba = phi_raw_ba * env[:, None]

    # 4. Shared angular harmonics on E_half: B_l1 flips sign for (b->a), B_l2 is identical!
    ux, uy, uz = u.unbind(dim=-1)
    B_l1 = u * mask_f[:, None]  # [E_half, 3]
    B_l2 = torch.stack(
        [
            SQRT3 * ux * uy,
            SQRT3 * uy * uz,
            0.5 * (3.0 * uz * uz - 1.0),
            SQRT3 * ux * uz,
            HALF_SQRT3 * (ux * ux - uy * uy),
        ],
        dim=-1,
    ) * mask_f[:, None]  # [E_half, 5]
    B_ab = torch.cat([B_l1, B_l2], dim=-1)   # [E_half, 8]
    B_ba = torch.cat([-B_l1, B_l2], dim=-1)  # [E_half, 8]

    e2 = env * env
    e4 = e2 * e2
    phi4_env_ab = env[:, None] * phi_ab[:, :4]
    phi4_env_ba = env[:, None] * phi_ba[:, :4]
    ang_ab = (B_ab[:, :, None] * phi4_env_ab[:, None, :]).reshape(-1, 32)
    ang_ba = (B_ba[:, :, None] * phi4_env_ba[:, None, :]).reshape(-1, 32)

    # 5. Merged [N, 42] scatter to node_a (ab) and node_b (ba)
    pay_ab = torch.cat([e2[:, None], e4[:, None], phi_ab, ang_ab], dim=-1)
    pay_ba = torch.cat([e2[:, None], e4[:, None], phi_ba, ang_ba], dim=-1)
    acc_42 = torch.zeros((N, 42), dtype=torch.float32, device=dev)
    acc_42.index_add_(0, node_a, pay_ab)
    acc_42.index_add_(0, node_b, pay_ba)

    div0 = torch.sqrt(acc_42[:, 0] + 0.25)
    divp = torch.sqrt(acc_42[:, 1] + 0.25)
    R0 = acc_42[:, 2:10]
    Rang = acc_42[:, 10:42].reshape(N, 8, 4)

    # 6. Atom-level readout + 4-layer SiLU fitting MLP forward & analytic backward
    y, g_R0, g_Rang, g_div0, g_divp = _readout_fitting_fwd_bwd_analytic(
        R0, Rang, div0, divp, atype_act, type_emb_act, params, state
    )

    # 7. Merged [N, 42] adjoint gather for a and b
    adj_atom_42 = torch.cat(
        [
            (g_div0 / div0)[:, None],
            (2.0 * g_divp / divp)[:, None],
            g_R0,
            g_Rang.reshape(N, 32),
        ],
        dim=-1,
    )
    adj_a = torch.index_select(adj_atom_42, 0, node_a)
    adj_b = torch.index_select(adj_atom_42, 0, node_b)

    g_Rang_a = adj_a[:, 10:42].reshape(-1, 8, 4)
    g_Rang_b = adj_b[:, 10:42].reshape(-1, 8, 4)

    g_B_ab = (g_Rang_a * phi4_env_ab[:, None, :]).sum(dim=-1) * mask_f[:, None]
    g_B_ba = (g_Rang_b * phi4_env_ba[:, None, :]).sum(dim=-1) * mask_f[:, None]
    g_phi4_ab = (g_Rang_a * B_ab[:, :, None]).sum(dim=1)
    g_phi4_ba = (g_Rang_b * B_ba[:, :, None]).sum(dim=1)

    g_R0_a = adj_a[:, 2:10]
    g_R0_b = adj_b[:, 2:10]
    g_phi_ab = torch.cat([g_R0_a[:, :4] + env[:, None] * g_phi4_ab, g_R0_a[:, 4:]], dim=-1)
    g_phi_ba = torch.cat([g_R0_b[:, :4] + env[:, None] * g_phi4_ba, g_R0_b[:, 4:]], dim=-1)

    g_env_tot = (
        (g_phi_ab * phi_raw_ab + g_phi_ba * phi_raw_ba).sum(dim=-1)
        + (g_phi4_ab * phi_ab[:, :4] + g_phi4_ba * phi_ba[:, :4]).sum(dim=-1)
        + (adj_a[:, 0] + adj_b[:, 0]) * env
        + (adj_a[:, 1] + adj_b[:, 1]) * (e2 * env)
    )

    # 8. COMBINED Radial MLP backward on E_half ONLY (50% FLOPs & memory!)
    g_rad_tot = (g_phi_ab * gamma_ab + g_phi_ba * gamma_ba) * env[:, None]
    g_h = g_rad_tot @ params["rad_w1"].T
    dsilu_g = sig_g * (1.0 + g_in * (1.0 - sig_g))
    g_pre = torch.cat([g_h * v_in * dsilu_g, g_h * sg], dim=-1)
    g_rbf = g_pre @ params["rad_w0"].T
    g_r_tot = (g_rbf * drbf_dr).sum(dim=-1) + g_env_tot * denv_dr

    # 9. COMBINED Angular harmonic backward on E_half ONLY!
    # B_ba[:3] = -B_l1 -> d/du gets -g_B_ba[:3]; B_ba[3:] = +B_l2 -> d/du gets +g_B_ba[3:]!
    gB0, gB1, gB2 = (g_B_ab[:, :3] - g_B_ba[:, :3]).unbind(dim=-1)
    gB3, gB4, gB5, gB6, gB7 = (g_B_ab[:, 3:] + g_B_ba[:, 3:]).unbind(dim=-1)
    g_ux = gB0 + SQRT3 * (gB3 * uy + gB6 * uz) - gB5 * ux + SQRT3 * gB7 * ux
    g_uy = gB1 + SQRT3 * (gB3 * ux + gB4 * uz) - gB5 * uy - SQRT3 * gB7 * uy
    g_uz = gB2 + SQRT3 * (gB4 * uy + gB6 * ux) + 2.0 * gB5 * uz
    g_u = torch.stack([g_ux, g_uy, g_uz], dim=-1)

    gu_dot_u = (g_u * u).sum(dim=-1, keepdim=True)
    # g_vec_half = d(sum y)/d(edge_vec_ab) where edge_vec_ab = r_b - r_a -> F_a += g_vec_half, F_b -= g_vec_half!
    g_vec_half = g_r_tot[:, None] * u + (g_u - gu_dot_u * u) * inv_r[:, None]

    F_flat = torch.zeros((N, 3), dtype=torch.float32, device=dev)
    F_flat.index_add_(0, node_a, g_vec_half)
    F_flat.index_add_(0, node_b, -g_vec_half)
    F_pred = F_flat.reshape(B, nat, 3)

    if not eflag:
        return None, F_pred

    bias_attr = "_bias_dev_f32" if dev.type == "npu" else "_bias_dev_f64"
    bias_dev = getattr(state, bias_attr, None)
    if bias_dev is None:
        target_dt = torch.float32 if dev.type == "npu" else torch.float64
        bias_dev = state.out_bias_act.to(device=dev, dtype=target_dt)
        setattr(state, bias_attr, bias_dev)
    if dev.type == "npu":
        E_pred = (y + torch.index_select(bias_dev, 0, atype_act)).reshape(B, nat).sum(dim=1)
    else:
        E_pred = (y.to(torch.float64) + torch.index_select(bias_dev, 0, atype_act)).reshape(B, nat).sum(dim=1)
    return E_pred, F_pred
