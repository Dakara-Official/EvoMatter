"""Immutable Trust Boundary: Verifiers, Judges, Analytical SOL, GRM Compliance, and Physics Rubric.

All Humanize (`hmz`) agent roles mount `src/evomatter/judge/` strictly READ-ONLY.
"""

from .five_stage import (
    ArtifactContractError,
    FiveStageJudge,
    FiveStageJudgeReport,
    StageOutcome,
    WorkloadRunnerOutput,
    extract_safe_submission_archive,
    rebind_graph_inputs,
    run_stage0_static_check,
)
from .grm_rubric import (
    IMMUTABLE_VERIFIER_PATHS,
    GRMFailBlameVerdict,
    GRMSuccessVerdict,
    check_python_ast_clean,
    classify_optimization_dimensions,
    evaluate_fail_blame,
    evaluate_succ_quality,
)
from .physics_rubric import PhysicsRubricReport, RubricCheckItem, grade_material_science_study
from .six_gates import AntiHackPolicy, IMMUTABLE_ANTIHACK_POLICY, SixGateReport, run_six_gate_audit
from .sol_scorer import (
    HARDWARE_PROFILES,
    SOL_FORMULA,
    HardwareProfile,
    SOLReference,
    build_default_dpa4c_sol_table,
    estimate_dpa4c_sol_ms,
    normalized_sol_score,
    rank_bottlenecks_by_sol_headroom,
    score_with_sol,
)

__all__ = [
    "AntiHackPolicy",
    "ArtifactContractError",
    "FiveStageJudge",
    "FiveStageJudgeReport",
    "GRMFailBlameVerdict",
    "GRMSuccessVerdict",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "IMMUTABLE_ANTIHACK_POLICY",
    "IMMUTABLE_VERIFIER_PATHS",
    "PhysicsRubricReport",
    "RubricCheckItem",
    "SOLReference",
    "SOL_FORMULA",
    "SixGateReport",
    "StageOutcome",
    "WorkloadRunnerOutput",
    "build_default_dpa4c_sol_table",
    "check_python_ast_clean",
    "classify_optimization_dimensions",
    "estimate_dpa4c_sol_ms",
    "evaluate_fail_blame",
    "evaluate_succ_quality",
    "extract_safe_submission_archive",
    "grade_material_science_study",
    "normalized_sol_score",
    "rank_bottlenecks_by_sol_headroom",
    "rebind_graph_inputs",
    "run_six_gate_audit",
    "run_stage0_static_check",
    "score_with_sol",
]
