"""Swarm B Base Foundation — Option-C Nested Dual-Loop Autonomous Materials Scientist.

Architecture (RSI-free solid base layer first):
  - Outer Loop (`swarm_b_science_discovery`): Autonomous hypothesis planning, MD/DFT execution,
    and deterministic 3-way physics triage (`CONVERGED_VERIFIED` | `CALIBRATE_POTENTIAL` |
    `REVISE_EXPERIMENT_OR_HYPOTHESIS`).
  - Inner Sub-Loop (`swarm_b_potential_calibration`): Triggered on demand when the MLIP fails
    accuracy, on-trajectory uncertainty, or bonding/structure gates — runs leak-free QBC frame
    retrieval + sub-second Swarm A fine-tuning + 0-recompile hot-swap until ALL gates turn GREEN.
"""

from evomatter.swarm_b.controller import (
    DualLoopOutcome,
    DualLoopScienceController,
    IterationRecord,
    RoundRecord,
)
from evomatter.swarm_b.spec import (
    CampaignSpec,
    HypothesisSpec,
    PhysicsGate,
    SetupCheckResult,
    preset_battery_electrolyte,
    preset_custom,
    preset_liquid_alloy,
    preset_liquid_water,
    validate_physical_setup,
)
from evomatter.swarm_b.tools import (
    ROLE_SKILL_MAP,
    tool_check_physics,
    tool_export_report,
    tool_init_campaign,
    tool_load_role_skill,
    tool_plan_qbc_action,
    tool_resolve_engines,
    tool_verify_artifacts,
)
from evomatter.swarm_b.triage import (
    CalibrationAction,
    ExperimentRevisionAction,
    GateResult,
    TriageDecision,
    TriageVerdict,
    evaluate_gates,
    triage_round,
)

__all__ = [
    "CalibrationAction",
    "CampaignSpec",
    "DualLoopOutcome",
    "DualLoopScienceController",
    "ExperimentRevisionAction",
    "GateResult",
    "HypothesisSpec",
    "IterationRecord",
    "PhysicsGate",
    "ROLE_SKILL_MAP",
    "RoundRecord",
    "SetupCheckResult",
    "TriageDecision",
    "TriageVerdict",
    "evaluate_gates",
    "preset_battery_electrolyte",
    "preset_custom",
    "preset_liquid_alloy",
    "preset_liquid_water",
    "tool_check_physics",
    "tool_export_report",
    "tool_init_campaign",
    "tool_load_role_skill",
    "tool_plan_qbc_action",
    "tool_resolve_engines",
    "tool_verify_artifacts",
    "triage_round",
    "validate_physical_setup",
]
