"""Immutable Scientific & Performance Verification Gates.

SAFETY INVARIANT:
  L3 Meta-Evolution Agents are STRICTLY FORBIDDEN from modifying thresholds
  in this module. Self-improvement must come from genuine algorithmic, kernel,
  strategy, or organizational gains — never from relaxing scientific rigor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..core.schemas import ABBAReceipt, AccuracyReceipt


@dataclass(frozen=True)
class GatePolicy:
    max_abba_drift_pct: float = 3.0
    min_speedup_to_accept: float = 1.015
    max_rmse_ratio_vs_baseline: float = 1.005
    max_eflag_parity_diff: float = 1e-6
    max_nve_drift_ev_per_atom_per_ps: float = 1e-3
    min_required_seeds: int = 1


IMMUTABLE_DEFAULT_POLICY = GatePolicy()


@dataclass
class GateDecision:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    speedup: float = 1.0


def evaluate_infra_candidate(
    abba: ABBAReceipt,
    acc: AccuracyReceipt,
    policy: GatePolicy = IMMUTABLE_DEFAULT_POLICY,
) -> GateDecision:
    """Enforce paired ABBA hygiene + numerical accuracy + physics parity."""
    reasons: List[str] = []

    if acc.non_finite_count > 0:
        reasons.append(f"non-finite values detected ({acc.non_finite_count})")

    if len(acc.seeds_verified) < policy.min_required_seeds:
        reasons.append(
            f"insufficient seeds verified ({len(acc.seeds_verified)} < {policy.min_required_seeds})"
        )

    if acc.baseline_energy_rmse is not None and acc.baseline_energy_rmse > 0:
        e_ratio = acc.energy_rmse_ev_per_atom / acc.baseline_energy_rmse
        if e_ratio > policy.max_rmse_ratio_vs_baseline:
            reasons.append(
                f"energy RMSE regression ({e_ratio:.4f}x > {policy.max_rmse_ratio_vs_baseline:.4f}x)"
            )

    if acc.baseline_force_rmse is not None and acc.baseline_force_rmse > 0:
        f_ratio = acc.force_rmse_ev_per_angstrom / acc.baseline_force_rmse
        if f_ratio > policy.max_rmse_ratio_vs_baseline:
            reasons.append(
                f"force RMSE regression ({f_ratio:.4f}x > {policy.max_rmse_ratio_vs_baseline:.4f}x)"
            )

    if acc.eflag_parity_max_diff is not None and acc.eflag_parity_max_diff > policy.max_eflag_parity_diff:
        reasons.append(
            f"eflag=0 vs eflag=1 force parity mismatch ({acc.eflag_parity_max_diff:.2e})"
        )

    if (
        acc.nve_energy_drift_ev_per_atom_per_ps is not None
        and acc.nve_energy_drift_ev_per_atom_per_ps > policy.max_nve_drift_ev_per_atom_per_ps
    ):
        reasons.append(
            f"NVE energy drift exceeded ({acc.nve_energy_drift_ev_per_atom_per_ps:.2e} eV/atom/ps)"
        )

    if abba.baseline_drift_pct > policy.max_abba_drift_pct:
        reasons.append(
            f"ABBA baseline leg drift too high ({abba.baseline_drift_pct:.2f}% > {policy.max_abba_drift_pct:.2f}%)"
        )

    if abba.candidate_drift_pct > policy.max_abba_drift_pct:
        reasons.append(
            f"ABBA candidate leg drift too high ({abba.candidate_drift_pct:.2f}% > {policy.max_abba_drift_pct:.2f}%)"
        )

    if abba.speedup < policy.min_speedup_to_accept:
        reasons.append(
            f"speedup below acceptance threshold ({abba.speedup:.4f}x < {policy.min_speedup_to_accept:.4f}x)"
        )

    return GateDecision(passed=len(reasons) == 0, reasons=reasons, speedup=abba.speedup)
