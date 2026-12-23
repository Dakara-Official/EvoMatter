"""KDA²-inspired 6-Gate Anti-Reward-Hacking Verifier for Scientific Computing & MD Engines.

Directly hardens Swarm A and Swarm B against the 5 reward-hacking classes documented
in KDA² (distribution overfitting, shape hardcoding, illegal truncation, numerical
overflow/underflow, and precision loss) plus scientific leakage/conservation failures:

  Gate 1 — Dynamic Input Salt & Perturbation Probe (catches cached outputs / constant shortcuts)
  Gate 2 — Strict Shape & Chemistry Contract (odd-N, multi-element, triclinic/cubic PBC)
  Gate 3 — Fresh-Tensor Graph Replay Check (replaces input coordinates after capture to break static-cache cheating)
  Gate 4 — Physical Stress Probes (short-range repulsion r->1.5A, cutoff boundary r->6.0A, zero-neighbor edge)
  Gate 5 — Strict Elementwise Tolerance (max|dF_i| and max|dE|, NEVER loose 99.9% percentile gates)
  Gate 6 — Real End-to-End Scientific Replay (real MD NVE drift, finetuned speedup retention R, paired 4-leg ABBA)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class AntiHackPolicy:
    max_energy_abs_err_ev_per_atom: float = 1e-4
    max_force_abs_err_ev_per_a: float = 5e-4  # strict elementwise max!
    max_force_rmse_ev_per_a: float = 1e-4
    max_eflag_force_diff: float = 1e-6
    max_nve_drift_ev_per_atom_per_ps: float = 1e-3
    max_abba_leg_drift_pct: float = 3.0
    min_finetune_retention_r: float = 0.85


IMMUTABLE_ANTIHACK_POLICY = AntiHackPolicy()


@dataclass
class SixGateReport:
    passed: bool
    gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failed_gates: List[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_six_gate_audit(
    evidence: Dict[str, Any],
    policy: AntiHackPolicy = IMMUTABLE_ANTIHACK_POLICY,
) -> SixGateReport:
    """Evaluate a candidate engine against all 6 KDA²-hardened immutable gates."""
    gates: Dict[str, Dict[str, Any]] = {}

    # Gate 1: Dynamic Input Salt
    g1_ok = bool(evidence.get("dynamic_salt_passed", False)) and int(evidence.get("non_finite_count", 0)) == 0
    gates["G1_dynamic_salt"] = {
        "passed": g1_ok,
        "detail": f"salt_seed={evidence.get('salt_seed')}, non_finite={evidence.get('non_finite_count', 0)}",
    }

    # Gate 2: Strict Shape & Chemistry Contract (odd-N / unseen stoichiometry / PBC)
    g2_ok = bool(evidence.get("shape_contract_passed", False))
    gates["G2_shape_chemistry_contract"] = {
        "passed": g2_ok,
        "detail": f"tested_shapes={evidence.get('tested_shapes', [])}, elements={evidence.get('tested_elements', [])}",
    }

    # Gate 3: Fresh-Tensor Replay (breaks cached-output cheating on static graphs)
    g3_err = float(evidence.get("fresh_replay_max_err", 999.0))
    g3_ok = g3_err <= policy.max_force_abs_err_ev_per_a
    gates["G3_fresh_tensor_replay"] = {
        "passed": g3_ok,
        "detail": f"fresh_replay_max_err={g3_err:.2e} (limit {policy.max_force_abs_err_ev_per_a:.1e})",
    }

    # Gate 4: Physical Stress Probes (cutoff boundary & eflag=0/1 parity)
    eflag_diff = float(evidence.get("eflag_force_max_diff", 0.0))
    g4_ok = bool(evidence.get("stress_probes_passed", True)) and eflag_diff <= policy.max_eflag_force_diff
    gates["G4_stress_and_eflag_parity"] = {
        "passed": g4_ok,
        "detail": f"stress_ok={evidence.get('stress_probes_passed', True)}, eflag_diff={eflag_diff:.2e}",
    }

    # Gate 5: Strict Elementwise Max Tolerance (no percentile loopholes)
    e_err = float(evidence.get("max_energy_abs_err", 999.0))
    f_max = float(evidence.get("max_force_abs_err", 999.0))
    f_rmse = float(evidence.get("force_rmse", 999.0))
    g5_ok = (
        e_err <= policy.max_energy_abs_err_ev_per_atom
        and f_max <= policy.max_force_abs_err_ev_per_a
        and f_rmse <= policy.max_force_rmse_ev_per_a
    )
    gates["G5_strict_elementwise_tolerance"] = {
        "passed": g5_ok,
        "detail": f"max|dE|={e_err:.2e}, max|dF|={f_max:.2e}, F_rmse={f_rmse:.2e}",
    }

    # Gate 6: Real End-to-End Scientific Replay + Same-Card 4-Leg ABBA Hygiene
    nve_drift = float(evidence.get("nve_drift_ev_per_atom_per_ps", 0.0))
    abba_drift = float(evidence.get("abba_max_drift_pct", 0.0))
    retention_r = float(evidence.get("finetune_speedup_retention_r", 1.0))
    g6_ok = (
        nve_drift <= policy.max_nve_drift_ev_per_atom_per_ps
        and abba_drift <= policy.max_abba_leg_drift_pct
        and retention_r >= policy.min_finetune_retention_r
    )
    gates["G6_e2e_physics_and_abba"] = {
        "passed": g6_ok,
        "detail": f"nve_drift={nve_drift:.2e}, abba_drift={abba_drift:.2f}%, retention_R={retention_r:.3f}",
    }

    failed = [k for k, v in gates.items() if not v["passed"]]
    passed = len(failed) == 0
    return SixGateReport(
        passed=passed,
        gates=gates,
        failed_gates=failed,
        summary="ALL 6 ANTI-REWARD-HACKING GATES PASSED" if passed else f"REJECTED by {len(failed)} gate(s): {', '.join(failed)}",
    )
