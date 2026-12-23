"""Swarm B (Autonomous Material Science) Planner & Statistical Convergence Arbiter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from science.analysis.md_metrics import (
    DiffusionEstimate,
    FollowUpDecision,
    evaluate_diffusion_convergence,
)


@dataclass
class ExperimentPlan:
    scenario_id: str
    material: str
    question: str
    temperatures_k: List[float]
    compositions: List[str]
    round1_ps: float
    round1_seeds: int
    target_rel_ci_pct: float
    min_max_msd_a2: float
    min_seeds: int
    nve_drift_limit_ev_per_atom_per_ps: float = 1e-3
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def plan_material_study(prompt: str, *, preferred_material: str = "auto") -> ExperimentPlan:
    """Map a user scientific question into a structured 2-round autonomous MD protocol."""
    p = prompt.lower()
    is_agpd = preferred_material == "agpd" or ("agpd" in p or "alloy" in p or "合金" in p)
    if is_agpd:
        return ExperimentPlan(
            scenario_id="agpd_composition_response",
            material="Liquid AgPd Alloy (A08)",
            question=prompt,
            temperatures_k=[1500.0],
            compositions=["25% Ag / 75% Pd", "50% Ag / 50% Pd", "75% Ag / 25% Pd"],
            round1_ps=1.5,
            round1_seeds=1,
            target_rel_ci_pct=25.0,
            min_max_msd_a2=4.0,
            min_seeds=3,
            notes=[
                "Evaluate partial RDFs g_Ag-Ag(r), g_Ag-Pd(r), g_Pd-Pd(r) and species self-diffusion D_Ag, D_Pd.",
                "Verify NVE conservation < 1e-3 eV/atom/ps on 256-atom periodic cell before NVT production.",
            ],
        )

    return ExperimentPlan(
        scenario_id="li6ps5cl_winter_battery",
        material="Li6PS5Cl Solid-State Electrolyte (Argyrodite)",
        question=prompt,
        temperatures_k=[250.0, 300.0, 450.0, 600.0],
        compositions=["Li6PS5Cl (2x2x2, 416 atoms: 192 Li, 32 P, 160 S, 32 Cl)"],
        round1_ps=1.2,
        round1_seeds=1,
        target_rel_ci_pct=30.0,
        min_max_msd_a2=3.0,
        min_seeds=3,
        notes=[
            "Finetune unified 118-element DPA4C backbone on PBEsol DFT (Li6PS5Cl/Li5PS4Cl2/Li7PS6) first.",
            "Measure Finetuned Speedup Retention R >= 0.85 before production MD.",
            "Round 1 scouts 1 seed -> Swarm B automatically triggers extended horizon & 3 seeds when low-T hopping is unresolved.",
        ],
    )


def decide_followup(
    estimate: DiffusionEstimate,
    *,
    plan: ExperimentPlan,
    remaining_budget_s: float,
) -> FollowUpDecision:
    return evaluate_diffusion_convergence(
        estimate,
        remaining_budget_s=remaining_budget_s,
        min_seeds=plan.min_seeds,
        min_max_msd_a2=plan.min_max_msd_a2,
        max_rel_ci_pct=plan.target_rel_ci_pct,
    )
