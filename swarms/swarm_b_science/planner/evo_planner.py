"""EvoScientist-Inspired Dual-Mode Scientific Planner (`MODE: PLAN` & `MODE: REFLECTION`).

Directly adapts `EvoScientist/subagents/planner.yaml` into a decoupled Materials Science RSI Planner:
  - `MODE: PLAN`: queries `ObservationGraphStore` (past findings + Science Kill Ledger) and
    resolves the fastest weight-agnostic Swarm-A engine via `DecoupledEngineRegistry` to create
    a staged experimental plan with quantitative `success_signals` and iteration triggers.
  - `MODE: REFLECTION`: evaluates stage outputs against `success_signals`, outputs structured
    JSON (`completed`, `unmet_success_signals`, `stage_modifications`, `new_stages`,
    `skill_suggestions`), AND emits an async `ComputeDemandSignal` ONLY when scientific progress
    is genuinely compute-limited on a workload envelope outside Swarm A's high-SOL coverage!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from swarms.swarm_b_science.engine_contract import (
    ComputeDemandSignal,
    DecoupledEngineRegistry,
    EngineReleaseSpec,
)
from swarms.swarm_b_science.memory.observation_graph import ObservationGraphStore


@dataclass
class ResearchStage:
    stage_id: str
    title: str
    goal: str
    success_signals: List[str]
    workload_envelope: Dict[str, Any]
    assigned_engine_id: str
    expected_artifacts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScientificCampaignPlan:
    campaign_id: str
    question: str
    material_family: str
    target_chip: str
    retrieved_observation_ids: List[str]
    active_science_kills: List[str]
    stages: List[ResearchStage]
    iteration_triggers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "question": self.question,
            "material_family": self.material_family,
            "target_chip": self.target_chip,
            "retrieved_observation_ids": self.retrieved_observation_ids,
            "active_science_kills": self.active_science_kills,
            "stages": [s.to_dict() for s in self.stages],
            "iteration_triggers": self.iteration_triggers,
        }


@dataclass
class ReflectionDecision:
    completed: List[str] = field(default_factory=list)
    unmet_success_signals: List[str] = field(default_factory=list)
    skill_suggestions: List[str] = field(default_factory=list)
    stage_modifications: List[Dict[str, str]] = field(default_factory=list)
    new_stages: List[Dict[str, Any]] = field(default_factory=list)
    compute_demand_signals: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def plan_scientific_campaign(
    *,
    campaign_id: str,
    question: str,
    target_chip: str,
    obs_store: ObservationGraphStore,
    engine_registry: DecoupledEngineRegistry,
) -> ScientificCampaignPlan:
    """MODE: PLAN — synthesize staged experimental plan using Observation Graph + Decoupled Engine Registry."""
    q_low = question.lower()
    is_alloy = any(k in q_low for k in ("agpd", "alloy", "melt", "liquid metal", "合金"))
    mat_family = "liquid_agpd_alloy" if is_alloy else "argyrodite_solid_electrolyte"

    mem = obs_store.retrieve(question, material_system=mat_family, include_negative_lessons=True, top_k=5)
    obs_ids = [o["obs_id"] for o in mem["relevant_observations"]]
    kill_ids = [k["obs_id"] for k in mem["science_kill_lessons"]]

    def _pick(domain: str, natoms: int, t_act: int) -> str:
        rel: Optional[EngineReleaseSpec] = engine_registry.resolve(chip=target_chip, domain=domain, natoms=natoms, t_act=t_act)
        return rel.engine_id if rel else f"UNCOVERED_ENVELOPE({target_chip}/{domain}/N={natoms}/T={t_act})"

    if is_alloy:
        stages = [
            ResearchStage(
                stage_id="S1_melt_quench_equil",
                title="3500 K Melt & 2000 K Liquid Equilibration",
                goal="Erase crystalline FCC memory before liquid AgPd sampling (guarding SCI-KILL-002).",
                success_signals=["Liquid MSD > 15 A^2 at 2000 K", "Smooth damped partial RDF g(r)"],
                workload_envelope={"natoms": 256, "t_act": 2, "horizon_ps": 5.0},
                assigned_engine_id=_pick("infer", 256, 2),
                expected_artifacts=["traj_agpd_{25,50,75}pct.json"],
            ),
            ResearchStage(
                stage_id="S2_comp_sweep_prod",
                title="25% / 50% / 75% Ag Composition Diffusion Sweep (16 ps x 3 Seeds)",
                goal="Quantify D_Ag, D_Pd, 95% CIs, and short-range ordering across compositions.",
                success_signals=["min_seeds >= 3", "95% CI reported", "Partial RDFs converged"],
                workload_envelope={"natoms": 256, "t_act": 2, "horizon_ps": 144.0},
                assigned_engine_id=_pick("infer", 256, 2),
                expected_artifacts=["swarm_b_science_results.json"],
            ),
        ]
    else:
        stages = [
            ResearchStage(
                stage_id="S1_pbesol_deep_ft",
                title="5,000-Step PBEsol Deep Finetuning & Retention-R Decoupling Audit",
                goal="Adapt 118-element DPA4C to argyrodite PBEsol DFT while proving weight-agnostic speedup retention R >= 0.85.",
                success_signals=["Test F-RMSE < 75 meV/A", "Test E-RMSE < 5 meV/atom", "Speedup Retention R >= 0.85"],
                workload_envelope={"natoms": 52, "t_act": 4, "batch_size": 8},
                assigned_engine_id=_pick("train", 52, 4),
                expected_artifacts=["li6ps5cl_finetuned_5k.pt"],
            ),
            ResearchStage(
                stage_id="S2_nve_and_6t_arrhenius",
                title="1,000-Step NVE Audit + 6-Temperature (250-700 K) 540 ps Arrhenius Sweep",
                goal="Resolve Li+ Arrhenius activation E_a (300-700 K) and winter caged transition (< 300 K) with Van Hove jump statistics.",
                success_signals=["NVE drift < 1e-3 eV/atom/ps", "Arrhenius R^2 >= 0.95 (300-700 K)", "FW_MSD < 2.5 A^2"],
                workload_envelope={"natoms": 416, "t_act": 4, "horizon_ps": 540.0},
                assigned_engine_id=_pick("infer", 416, 4),
                expected_artifacts=["swarm_b_science_results.json", "traj_li6ps5cl_{250..700}K.json"],
            ),
            ResearchStage(
                stage_id="S3_halide_doping_mechanism",
                title="3-Phase Halide-Doping Mechanism (Li7PS6 -> Li6PS5Cl -> Li5PS4Cl2 @ 500/600 K)",
                goal="Test hypothesis that Cl-doping lowers inter-cage barrier and monotonically boosts D_Li and hops > 2.5 A.",
                success_signals=["Monotonic D_Li trend across 0/1/2 Cl", "FW_MSD < 1.5 A^2", "15 ps x 3 seeds / temp"],
                workload_envelope={"natoms": 448, "t_act": 4, "horizon_ps": 297.0},
                assigned_engine_id=_pick("infer", 448, 4),
                expected_artifacts=["argyrodite_halide_doping_v8_long.json"],
            ),
        ]

    return ScientificCampaignPlan(
        campaign_id=campaign_id,
        question=question,
        material_family=mat_family,
        target_chip=target_chip,
        retrieved_observation_ids=obs_ids,
        active_science_kills=kill_ids,
        stages=stages,
        iteration_triggers=[
            "If low-T beta < 0.75 or 95% CI > 30% -> trigger REFLECTION: flag caged regime + propose extended horizon or Br/I co-doping.",
            "If target supercell N > 2,000 or T_act > 8 or training SOL < 0.80 -> emit async ComputeDemandSignal to Swarm A.",
        ],
    )


def reflect_on_stage_results(
    *,
    plan: ScientificCampaignPlan,
    stage_metrics: Dict[str, Any],
    engine_registry: DecoupledEngineRegistry,
) -> ReflectionDecision:
    """MODE: REFLECTION — EvoScientist structured JSON reflection + async ComputeDemandSignal emission."""
    dec = ReflectionDecision()

    # Check finetune stage
    ft_f = float(stage_metrics.get("ft_test_f_rmse_mev_per_a", 999.0))
    ret_r = float(stage_metrics.get("finetune_speedup_retention_r", 0.0))
    if ft_f < 75.0 and ret_r >= 0.85:
        dec.completed.append("S1_pbesol_deep_ft")
    else:
        dec.unmet_success_signals.append(f"DeepFT or Retention-R unmet (F-RMSE={ft_f}, R={ret_r})")

    # Check Arrhenius & low-T caged physics
    r2 = float(stage_metrics.get("arrhenius_r2_300_700K", 0.0))
    low_t_beta = float(stage_metrics.get("beta_300K", 0.0))
    low_t_ci = float(stage_metrics.get("rel_ci_300K_pct", 999.0))
    if r2 >= 0.95:
        dec.completed.append("S2_nve_and_6t_arrhenius")
        dec.skill_suggestions.append("science-argyrodite-ion-transport")
    if low_t_beta < 0.75 or low_t_ci > 30.0:
        dec.unmet_success_signals.append(
            f"300 K still sub-diffusive/high-CI after 30 ps (beta={low_t_beta:.2f}, CI={low_t_ci:.1f}%)"
        )
        dec.stage_modifications.append(
            {
                "stage": "S2_nve_and_6t_arrhenius",
                "change": "Flag 250-300 K explicitly as caged sub-diffusive regime (SCI-KILL-001) and anchor Arrhenius fit on 300-700 K.",
            }
        )
        dec.new_stages.append(
            {
                "title": "S4_large_supercell_100ps_and_br_cl_codoping",
                "goal": "Test 100 ps room-temperature Li+ diffusion & Br/Cl mixed-halide argyrodite (Li5.5PS4.5Cl0.75Br0.75) in 4x4x4 (3,328-atom) supercell.",
                "success_signals": ["300 K beta >= 0.75", "300 K 95% CI < 25%", "N=3,328 throughput < 3.0 ms/step"],
                "what_to_run": ["science/run_halide_doping_v8.py --horizon-ps 100 --supercell 4x4x4"],
                "expected_artifacts": ["argyrodite_100ps_br_cl_codoping.json"],
            }
        )

    # Check halide doping stage
    cl_gain_500 = float(stage_metrics.get("halide_d_gain_500k_pct", 0.0))
    if cl_gain_500 > 20.0:
        dec.completed.append("S3_halide_doping_mechanism")

    # Emit ASYNC, DECOUPLED ComputeDemandSignals ONLY for envelopes with high SOL headroom!
    # Signal 1: Training SOL headroom (ascend_train_li6ps5cl_b8 SOL=0.725 -> needs faster native training for active learning!)
    trn_eng = engine_registry.resolve(chip=plan.target_chip, domain="train", natoms=52, t_act=4)
    if trn_eng is None or trn_eng.verified_sol_score < 0.85:
        dec.compute_demand_signals.append(
            ComputeDemandSignal(
                signal_id=f"CDS-{plan.campaign_id}-TRAIN-AL",
                source_study=plan.campaign_id,
                target_chip=plan.target_chip,
                domain="train",
                workload_envelope={"natoms": 52, "t_act": 4, "batch_size": 8, "target_steps": 10000},
                scientific_bottleneck="Active-learning multi-chemistry finetuning (Cl/Br/I argyrodites) is bottlenecked by train SOL=0.725 (18.99 ms/step).",
                requested_speedup_factor=2.5,
                priority_dimension="D4_KERNEL_SRAM_ISA",
            ).to_dict()
        )

    # Signal 2: Large-supercell (N=3,328, T_act=5 for Br/Cl co-doping) 100 ps demand
    big_eng = engine_registry.resolve(chip=plan.target_chip, domain="infer", natoms=3328, t_act=5)
    if big_eng is None or big_eng.verified_sol_score < 0.90:
        dec.compute_demand_signals.append(
            ComputeDemandSignal(
                signal_id=f"CDS-{plan.campaign_id}-SCALE3328",
                source_study=plan.campaign_id,
                target_chip=plan.target_chip,
                domain="infer",
                workload_envelope={"natoms": 3328, "t_act": 5, "horizon_ps": 100.0},
                scientific_bottleneck="100 ps room-T Br/Cl co-doped supercell (N=3,328) currently runs at 7.44 ms/step (SOL=0.846); <3.0 ms/step unlocks 3x seed convergence.",
                requested_speedup_factor=2.5,
                priority_dimension="D1_MATH_ALGO_SYMMETRY",
            ).to_dict()
        )

    return dec
