"""Statistical Molecular Dynamics analysis & Swarm-B autonomous follow-up decision logic.

Computes:
  - Unwrapped Mean Squared Displacement (MSD) per atomic species
  - Einstein self-diffusion coefficient D = slope(MSD) / 6
  - Multi-seed / block-average 95% confidence interval and log-log diffusive slope beta
  - Arrhenius activation energy E_a from D(T) across temperatures
  - Quantitative Swarm-B decision: accept conclusion vs autonomously extend trajectory / add seeds
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KB_EV_PER_K = 8.617333262e-5


@dataclass
class DiffusionEstimate:
    species: str
    temperature_k: float
    d_cm2_per_s: float
    ci95_low_cm2_per_s: float
    ci95_high_cm2_per_s: float
    rel_ci_pct: float
    log_log_slope_beta: float
    max_msd_a2: float
    n_seeds: int
    total_ps_per_seed: float


@dataclass
class FollowUpDecision:
    converged: bool
    recommended_action: str  # "accept", "extend_horizon", "add_seeds", "report_uncertainty"
    reasons: List[str] = field(default_factory=list)
    target_ps: float = 0.0
    additional_seeds: int = 0


def compute_msd_single_seed(
    unwrapped_coords_a: np.ndarray,
    dt_ps: float,
    species_mask: np.ndarray,
    *,
    remove_com_drift: bool = False,
    com_ref_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute MSD(t) in A^2 from unwrapped trajectory [T, N, 3] for selected atoms.

    When `remove_com_drift=True`, subtracts the center-of-mass displacement of `com_ref_mask`
    (default: all atoms) at every frame to eliminate crystal COM Brownian drift over >100 ps runs.
    """
    full = np.asarray(unwrapped_coords_a, dtype=np.float64)
    pos = full[:, species_mask, :]
    n_frames = pos.shape[0]
    times_ps = np.arange(n_frames, dtype=np.float64) * float(dt_ps)
    disp = pos - pos[0:1, :, :]
    if remove_com_drift:
        ref = full[:, com_ref_mask, :] if com_ref_mask is not None else full
        com_disp = np.mean(ref - ref[0:1, :, :], axis=1, keepdims=True)
        disp = disp - com_disp
    msd = np.mean(np.sum(disp * disp, axis=-1), axis=-1)
    return times_ps, msd


def fit_einstein_diffusion(
    times_ps: np.ndarray,
    msd_a2: np.ndarray,
    fit_start_frac: float = 0.25,
    fit_end_frac: float = 0.85,
) -> Tuple[float, float]:
    """Fit Einstein diffusion D (cm^2/s) and diffusive exponent beta (d log MSD / d log t)."""
    n = len(times_ps)
    i0 = max(1, int(n * fit_start_frac))
    i1 = max(i0 + 2, int(n * fit_end_frac))
    t_seg = times_ps[i0:i1]
    m_seg = msd_a2[i0:i1]
    slope_a2_per_ps, _ = np.polyfit(t_seg, m_seg, 1)
    # 1 A^2 / ps = 1e-16 cm^2 / 1e-12 s = 1e-4 cm^2 / s
    d_cm2_s = max(0.0, float(slope_a2_per_ps) / 6.0 * 1e-4)

    valid = (t_seg > 0) & (m_seg > 1e-12)
    if np.count_nonzero(valid) >= 2:
        beta, _ = np.polyfit(np.log(t_seg[valid]), np.log(m_seg[valid]), 1)
        beta = float(beta)
    else:
        beta = 0.0
    return d_cm2_s, beta


def aggregate_seeds_diffusion(
    species: str,
    temperature_k: float,
    seed_trajectories_a: Sequence[np.ndarray],
    dt_ps: float,
    species_mask: np.ndarray,
    *,
    remove_com_drift: bool = False,
    com_ref_mask: Optional[np.ndarray] = None,
) -> DiffusionEstimate:
    """Aggregate diffusion across independent velocity seeds with 95% confidence bounds."""
    ds: List[float] = []
    betas: List[float] = []
    max_msds: List[float] = []
    total_ps = 0.0
    for traj in seed_trajectories_a:
        t_ps, msd = compute_msd_single_seed(
            traj,
            dt_ps=dt_ps,
            species_mask=species_mask,
            remove_com_drift=remove_com_drift,
            com_ref_mask=com_ref_mask,
        )
        total_ps = float(t_ps[-1]) if len(t_ps) > 0 else 0.0
        d_val, beta = fit_einstein_diffusion(t_ps, msd)
        ds.append(d_val)
        betas.append(beta)
        max_msds.append(float(np.max(msd)) if len(msd) > 0 else 0.0)

    arr = np.asarray(ds, dtype=np.float64)
    mean_d = float(np.mean(arr))
    if len(arr) >= 2:
        std_d = float(np.std(arr, ddof=1))
        half_w = 1.96 * std_d / math.sqrt(len(arr))
    else:
        # Single seed: conservative 100% epistemic uncertainty flag to trigger multi-seed verification
        half_w = mean_d
    ci_lo = max(0.0, mean_d - half_w)
    ci_hi = mean_d + half_w
    rel_ci = (2.0 * half_w / mean_d * 100.0) if mean_d > 0 else 999.0

    return DiffusionEstimate(
        species=species,
        temperature_k=float(temperature_k),
        d_cm2_per_s=mean_d,
        ci95_low_cm2_per_s=ci_lo,
        ci95_high_cm2_per_s=ci_hi,
        rel_ci_pct=rel_ci,
        log_log_slope_beta=float(np.mean(betas)),
        max_msd_a2=float(np.mean(max_msds)),
        n_seeds=len(arr),
        total_ps_per_seed=total_ps,
    )


def evaluate_diffusion_convergence(
    est: DiffusionEstimate,
    remaining_budget_s: float,
    min_seeds: int = 3,
    min_max_msd_a2: float = 4.0,
    max_rel_ci_pct: float = 25.0,
    min_diffusive_beta: float = 0.75,
) -> FollowUpDecision:
    """Swarm-B autonomous experimental policy: decide whether evidence is converged or needs more MD."""
    reasons: List[str] = []
    if est.max_msd_a2 < min_max_msd_a2:
        reasons.append(f"sub-hopping displacement (max MSD {est.max_msd_a2:.2f} A^2 < {min_max_msd_a2:.1f} A^2)")
    if est.log_log_slope_beta < min_diffusive_beta:
        reasons.append(f"non-diffusive regime (beta={est.log_log_slope_beta:.2f} < {min_diffusive_beta:.2f})")
    if est.n_seeds < min_seeds:
        reasons.append(f"insufficient independent replicates ({est.n_seeds} < {min_seeds})")
    if est.rel_ci_pct > max_rel_ci_pct:
        reasons.append(f"wide 95% CI ({est.rel_ci_pct:.1f}% > {max_rel_ci_pct:.1f}%)")

    if not reasons:
        return FollowUpDecision(converged=True, recommended_action="accept")

    if remaining_budget_s <= 30.0:
        return FollowUpDecision(
            converged=False,
            recommended_action="report_uncertainty",
            reasons=reasons + ["compute budget exhausted; report explicit uncertainty bounds"],
        )

    if est.max_msd_a2 < min_max_msd_a2 or est.log_log_slope_beta < min_diffusive_beta:
        return FollowUpDecision(
            converged=False,
            recommended_action="extend_horizon",
            reasons=reasons,
            target_ps=max(est.total_ps_per_seed * 2.5, 50.0),
            additional_seeds=max(0, min_seeds - est.n_seeds),
        )

    return FollowUpDecision(
        converged=False,
        recommended_action="add_seeds",
        reasons=reasons,
        target_ps=est.total_ps_per_seed,
        additional_seeds=max(2, min_seeds - est.n_seeds),
    )


def fit_arrhenius_ea_ev(estimates: Sequence[DiffusionEstimate]) -> Dict[str, float]:
    """Fit ln(D) = ln(D0) - E_a / (k_B * T) across positive diffusion estimates."""
    valid = [e for e in estimates if e.d_cm2_per_s > 0 and e.temperature_k > 0]
    if len(valid) < 2:
        return {"ea_ev": float("nan"), "d0_cm2_s": float("nan"), "r2": float("nan")}
    inv_t = np.array([1.0 / e.temperature_k for e in valid], dtype=np.float64)
    ln_d = np.array([math.log(e.d_cm2_per_s) for e in valid], dtype=np.float64)
    slope, intercept = np.polyfit(inv_t, ln_d, 1)
    pred = slope * inv_t + intercept
    ss_res = float(np.sum((ln_d - pred) ** 2))
    ss_tot = float(np.sum((ln_d - np.mean(ln_d)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    ea_ev = float(-slope * KB_EV_PER_K)
    return {"ea_ev": ea_ev, "d0_cm2_s": float(math.exp(intercept)), "r2": float(r2)}


def nernst_einstein_conductivity_ms_per_cm(
    d_cm2_per_s: float,
    temperature_k: float,
    n_mobile_ions: int,
    cell_volume_a3: float,
    charge_z: float = 1.0,
) -> float:
    """Compute Nernst-Einstein ionic conductivity sigma(T) in mS/cm.

    sigma = (n * (z * e)^2 / (k_B * T)) * D
    Units:
      - n [cm^-3] = n_mobile_ions / (cell_volume_a3 * 1e-24)
      - e = 1.602176634e-19 C
      - k_B = 1.380649e-23 J/K
      - D in cm^2/s -> sigma in S/cm -> * 1000 = mS/cm.
    """
    if d_cm2_per_s <= 0 or temperature_k <= 0 or cell_volume_a3 <= 0 or n_mobile_ions <= 0:
        return 0.0
    e_c = 1.602176634e-19
    kb_j_k = 1.380649e-23
    n_cm3 = float(n_mobile_ions) / (float(cell_volume_a3) * 1e-24)
    sigma_s_per_cm = n_cm3 * ((charge_z * e_c) ** 2) * float(d_cm2_per_s) / (kb_j_k * float(temperature_k))
    return float(sigma_s_per_cm * 1000.0)


def compute_van_hove_self_distribution(
    unwrapped_coords_a: np.ndarray,
    species_mask: np.ndarray,
    lag_frames: int,
    r_max_a: float = 6.0,
    n_bins: int = 60,
) -> Dict[str, List[float]]:
    """Compute radial Van Hove self-correlation 4*pi*r^2*G_s(r, dt) showing discrete ion hopping peaks."""
    pos = np.asarray(unwrapped_coords_a, dtype=np.float64)[:, species_mask, :]
    n_frames = pos.shape[0]
    lag = max(1, min(int(lag_frames), n_frames - 1))
    disp = pos[lag:] - pos[:-lag]
    dist = np.linalg.norm(disp, axis=-1).reshape(-1)
    edges = np.linspace(0.0, float(r_max_a), n_bins + 1)
    hist, _ = np.histogram(dist, bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "r_a": np.round(centers, 3).tolist(),
        "p_r": np.round(hist, 4).tolist(),
        "mean_disp_a": round(float(np.mean(dist)), 3) if dist.size else 0.0,
        "frac_gt_2p5a": round(float(np.mean(dist > 2.5)), 4) if dist.size else 0.0,
    }
