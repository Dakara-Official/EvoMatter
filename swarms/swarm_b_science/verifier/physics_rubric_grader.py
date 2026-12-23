"""Independent Read-Only Physics Rubric Grader for Swarm B (EvoScientist `rubric.py` + KDA Reviewer).

Grades any Swarm-B scientific report / experimental bundle against 6 non-negotiable physical
integrity criteria before findings can enter the permanent Observation Graph or trigger AutoSkills:
  P1_NVE_CONSERVATION         : Real NVE drift < 1e-3 eV/atom/ps
  P2_FRAMEWORK_INTEGRITY      : Solid-state electrolyte host lattice stays crystalline (FW_MSD < 2.5 A^2)
  P3_DIFFUSIVE_REGIME_HONESTY : Sub-diffusive caged states (beta < 0.75) explicitly flagged; never disguised
  P4_STATISTICAL_UNCERTAINTY  : Multi-seed (>=3) replicates + explicit 95% CI reported for every production point
  P5_DECOUPLED_RETENTION_R    : Weight-agnostic Swarm-A engine retains R >= 0.85 after Swarm-B finetuning
  P6_PROVENANCE_AND_TREND     : Valid Arrhenius R^2 / monotonic physical evidence + artifact provenance
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class RubricCheckItem:
    criterion_id: str
    passed: bool
    detail: str
    required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PhysicsRubricReport:
    study_id: str
    grader_model: str
    passed: bool
    failed_criteria: List[str]
    checks: List[RubricCheckItem] = field(default_factory=list)
    revision_instructions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "study_id": self.study_id,
            "grader_model": self.grader_model,
            "passed": self.passed,
            "failed_criteria": self.failed_criteria,
            "checks": [c.to_dict() for c in self.checks],
            "revision_instructions": self.revision_instructions,
        }


def grade_material_science_study(
    *,
    study_id: str,
    material_class: str,  # "solid_electrolyte" | "liquid_alloy"
    evidence: Dict[str, Any],
    grader_model: str = "independent-physics-rubric-grader",
) -> PhysicsRubricReport:
    """Evaluate a Swarm-B study against the 6-criterion immutable scientific rubric."""
    checks: List[RubricCheckItem] = []
    revisions: List[str] = []

    # P1: NVE Conservation
    nve_drift = float(evidence.get("nve_drift_ev_per_atom_per_ps", 999.0))
    p1 = nve_drift < 1e-3
    checks.append(RubricCheckItem("P1_NVE_CONSERVATION", p1, f"nve_drift={nve_drift:.2e} eV/atom/ps (limit < 1e-3)"))
    if not p1:
        revisions.append("Reduce timestep dt_fs or re-audit force parity before accepting NVT transport numbers.")

    # P2: Structural Phase Integrity
    if material_class == "solid_electrolyte":
        max_fw_msd = float(evidence.get("max_framework_msd_a2", 999.0))
        p2 = max_fw_msd < 2.5
        checks.append(RubricCheckItem("P2_FRAMEWORK_INTEGRITY", p2, f"max_FW_MSD={max_fw_msd:.2f} A^2 (crystalline < 2.5 A^2)"))
        if not p2:
            revisions.append("Host framework melted/decomposed; check potential training coverage and temperature.")
    else:
        min_liq_msd = float(evidence.get("min_liquid_msd_a2", 0.0))
        p2 = min_liq_msd >= 10.0
        checks.append(RubricCheckItem("P2_LIQUID_PHASE_VERIFIED", p2, f"min_liquid_MSD={min_liq_msd:.1f} A^2 (melt >= 10.0 A^2)"))
        if not p2:
            revisions.append("Alloy did not reach true liquid regime; apply 3500 K melt-quench equilibration.")

    # P3: Diffusive Regime Honesty (never hide caged beta < 0.75)
    subdiff_points = list(evidence.get("subdiffusive_temps_flagged", []))
    all_points = list(evidence.get("production_points", []))
    unflagged = [
        pt.get("label", pt.get("temperature_k"))
        for pt in all_points
        if float(pt.get("beta", 1.0)) < 0.75 and not bool(pt.get("flagged_subdiffusive", False))
    ]
    p3 = len(unflagged) == 0
    checks.append(
        RubricCheckItem(
            "P3_DIFFUSIVE_REGIME_HONESTY",
            p3,
            f"flagged_caged={subdiff_points}, unflagged_violations={unflagged}",
        )
    )
    if not p3:
        revisions.append(f"Explicitly flag sub-diffusive regimes (beta < 0.75) for points {unflagged}; do not report as converged conductivity.")

    # P4: Statistical Uncertainty & Multi-Seed Replicates
    min_seeds = min((int(pt.get("n_seeds", 0)) for pt in all_points), default=0)
    ci_present = all(pt.get("rel_ci_pct") is not None for pt in all_points) and len(all_points) > 0
    p4 = (min_seeds >= 3) and ci_present
    checks.append(RubricCheckItem("P4_STATISTICAL_UNCERTAINTY", p4, f"min_seeds={min_seeds} (>=3), ci_present={ci_present}"))
    if not p4:
        revisions.append("Run >= 3 independent Maxwell-Boltzmann seeds and report explicit 95% confidence intervals.")

    # P5: Weight-Agnostic Decoupling Proof (Speedup Retention R >= 0.85)
    ret_r = float(evidence.get("finetune_speedup_retention_r", 0.0))
    p5 = ret_r >= 0.85
    checks.append(RubricCheckItem("P5_DECOUPLED_RETENTION_R", p5, f"retention_R={ret_r:.4f} (limit >= 0.85)"))
    if not p5:
        revisions.append("Post-trained checkpoint degraded Swarm-A throughput below R=0.85; inspect shape/active-species dispatch.")

    # P6: Physical Trend Consistency & Artifact Provenance
    if material_class == "solid_electrolyte":
        r2 = float(evidence.get("arrhenius_r2_diffusive", 0.0))
        p6 = r2 >= 0.90 and bool(evidence.get("evidence_ref"))
        checks.append(RubricCheckItem("P6_PROVENANCE_AND_TREND", p6, f"Arrhenius R^2={r2:.4f} (>=0.90), ref={evidence.get('evidence_ref')}"))
    else:
        p6 = bool(evidence.get("rdf_computed", False)) and bool(evidence.get("evidence_ref"))
        checks.append(RubricCheckItem("P6_PROVENANCE_AND_TREND", p6, f"rdf_computed={evidence.get('rdf_computed')}, ref={evidence.get('evidence_ref')}"))
    if not p6:
        revisions.append("Provide verifiable evidence path and statistically consistent physical trend.")

    failed = [c.criterion_id for c in checks if c.required and not c.passed]
    return PhysicsRubricReport(
        study_id=study_id,
        grader_model=grader_model,
        passed=len(failed) == 0,
        failed_criteria=failed,
        checks=checks,
        revision_instructions=revisions,
    )
