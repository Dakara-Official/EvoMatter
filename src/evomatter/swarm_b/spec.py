"""Domain-agnostic CampaignSpec, frozen physical gates, and pre-flight physics setup guards."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

GateOp = Literal["<", "<=", ">", ">=", "between", "eq"]
GateCategory = Literal[
    "chemical_accuracy",
    "uncertainty",
    "conservation",
    "structure",
    "transport",
    "retention",
]

# Conservative max Velocity-Verlet / BAOAB timestep (fs) by lightest element present.
MAX_SAFE_DT_BY_ELEMENT_FS: Dict[str, float] = {
    "H": 0.5,
    "D": 0.75,
    "He": 1.0,
    "Li": 1.0,
    "Be": 1.0,
    "B": 1.0,
    "C": 1.5,
    "N": 1.5,
    "O": 1.5,
    "F": 1.5,
    "Na": 1.5,
    "Mg": 1.5,
}


@dataclass
class PhysicsGate:
    """Single quantitative acceptance gate evaluated deterministically on metrics JSON."""

    gate_id: str
    metric_key: str
    op: GateOp
    threshold: float
    category: GateCategory
    description: str
    threshold_hi: Optional[float] = None
    required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhysicsGate":
        return cls(**data)


@dataclass
class HypothesisSpec:
    """Falsifiable scientific hypothesis with concrete simulation parameters."""

    hypothesis_id: str
    statement: str
    candidate_systems: List[str]
    temperatures_k: List[float]
    md_duration_ps: float = 100.0
    dt_fs: float = 1.0
    n_seeds: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisSpec":
        return cls(**data)


@dataclass
class CampaignSpec:
    """Frozen scientific campaign contract locking hypotheses, setup invariants, and gates."""

    campaign_id: str
    scientific_goal: str
    domain: str
    target_chip: str
    natoms: int
    t_act: int
    lightest_element: str
    min_box_length_a: float
    r_skin_a: float = 6.35
    hypotheses: List[HypothesisSpec] = field(default_factory=list)
    gates: List[PhysicsGate] = field(default_factory=list)
    max_science_rounds: int = 4
    max_calibration_iters: int = 5
    dataset_ref: str = ""
    dataset_split_sha256: str = ""
    frozen_sha256: str = ""

    def compute_contract_sha256(self) -> str:
        """Hash immutable gates, domain, and dataset split to prevent mid-run gate tampering."""
        payload = {
            "campaign_id": self.campaign_id,
            "domain": self.domain,
            "dataset_ref": self.dataset_ref,
            "dataset_split_sha256": self.dataset_split_sha256,
            "gates": [g.to_dict() for g in self.gates],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def freeze(self) -> "CampaignSpec":
        self.frozen_sha256 = self.compute_contract_sha256()
        return self

    def verify_integrity(self) -> bool:
        if not self.frozen_sha256:
            return False
        return self.frozen_sha256 == self.compute_contract_sha256()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "scientific_goal": self.scientific_goal,
            "domain": self.domain,
            "target_chip": self.target_chip,
            "natoms": self.natoms,
            "t_act": self.t_act,
            "lightest_element": self.lightest_element,
            "min_box_length_a": self.min_box_length_a,
            "r_skin_a": self.r_skin_a,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "gates": [g.to_dict() for g in self.gates],
            "max_science_rounds": self.max_science_rounds,
            "max_calibration_iters": self.max_calibration_iters,
            "dataset_ref": self.dataset_ref,
            "dataset_split_sha256": self.dataset_split_sha256,
            "frozen_sha256": self.frozen_sha256,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CampaignSpec":
        return cls(
            campaign_id=str(data["campaign_id"]),
            scientific_goal=str(data["scientific_goal"]),
            domain=str(data["domain"]),
            target_chip=str(data["target_chip"]),
            natoms=int(data["natoms"]),
            t_act=int(data["t_act"]),
            lightest_element=str(data["lightest_element"]),
            min_box_length_a=float(data["min_box_length_a"]),
            r_skin_a=float(data.get("r_skin_a", 6.35)),
            hypotheses=[HypothesisSpec.from_dict(h) for h in data.get("hypotheses", [])],
            gates=[PhysicsGate.from_dict(g) for g in data.get("gates", [])],
            max_science_rounds=int(data.get("max_science_rounds", 4)),
            max_calibration_iters=int(data.get("max_calibration_iters", 5)),
            dataset_ref=str(data.get("dataset_ref", "")),
            dataset_split_sha256=str(data.get("dataset_split_sha256", "")),
            frozen_sha256=str(data.get("frozen_sha256", "")),
        )


@dataclass
class SetupCheckResult:
    ok: bool
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_physical_setup(spec: CampaignSpec) -> SetupCheckResult:
    """Pre-flight hard physics guardrails before running any GPU simulation."""
    violations: List[str] = []
    warnings: List[str] = []

    min_required_box = 2.0 * spec.r_skin_a
    if spec.min_box_length_a < min_required_box:
        violations.append(
            f"Minimum-image violation: min_box_length_a={spec.min_box_length_a:.2f} A "
            f"< 2*r_skin={min_required_box:.2f} A. Tile supercell before running MD."
        )

    max_dt = MAX_SAFE_DT_BY_ELEMENT_FS.get(spec.lightest_element, 2.0)
    for hyp in spec.hypotheses:
        if hyp.dt_fs > max_dt + 1e-9:
            violations.append(
                f"Timestep violation in {hyp.hypothesis_id}: dt_fs={hyp.dt_fs} fs exceeds safe limit "
                f"{max_dt} fs for lightest element '{spec.lightest_element}'."
            )
        if hyp.n_seeds < 3:
            warnings.append(
                f"Hypothesis {hyp.hypothesis_id} uses n_seeds={hyp.n_seeds} (<3); 95% CI may be noisy."
            )
        if not hyp.candidate_systems:
            violations.append(f"Hypothesis {hyp.hypothesis_id} has no candidate_systems.")
        if not hyp.temperatures_k:
            violations.append(f"Hypothesis {hyp.hypothesis_id} has no temperatures_k.")

    if not spec.hypotheses:
        violations.append("CampaignSpec must declare at least one falsifiable hypothesis.")
    if not spec.gates:
        violations.append("CampaignSpec must declare at least one quantitative physics gate.")
    if spec.natoms < 1:
        violations.append(f"Invalid natoms={spec.natoms}.")

    return SetupCheckResult(ok=len(violations) == 0, violations=violations, warnings=warnings)


def preset_battery_electrolyte(
    *,
    campaign_id: str = "battery_argyrodite_halide_transport",
    target_chip: str = "nvidia_cuda",
) -> CampaignSpec:
    """Reference preset: Solid-state battery cross-stoichiometry transport & calibration."""
    return CampaignSpec(
        campaign_id=campaign_id,
        scientific_goal=(
            "Verify halide-doping conductivity enhancement (Li5PS4Cl2 > Li6PS5Cl > Li7PS6) "
            "and converged 300 K diffusive Li+ transport across argyrodite stoichiometries."
        ),
        domain="solid_electrolyte",
        target_chip=target_chip,
        natoms=416,
        t_act=4,
        lightest_element="Li",
        min_box_length_a=19.7,
        r_skin_a=6.35,
        dataset_ref="zenodo:18902499:pbesol_argyrodite",
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_halide_enhancement",
                statement="Higher Cl substitution lowers Li+ migration barrier and increases D(Li5PS4Cl2)/D(Li7PS6) >= 1.20 at 600 K.",
                candidate_systems=["Li7PS6", "Li6PS5Cl", "Li5PS4Cl2"],
                temperatures_k=[300.0, 500.0, 600.0, 700.0],
                md_duration_ps=400.0,
                dt_fs=1.0,
                n_seeds=3,
            )
        ],
        gates=[
            PhysicsGate("G1_F_RMSE", "f_rmse_mev_a", "<", 75.0, "chemical_accuracy", "Held-out F-RMSE < 75 meV/A"),
            PhysicsGate("G1_E_RMSE", "e_rmse_shifted_mev_atom", "<", 3.5, "chemical_accuracy", "Shifted E-RMSE < 3.5 meV/atom"),
            PhysicsGate("G2_SIGMA_F_MD", "sigma_f_md_mev_a", "<", 18.0, "uncertainty", "On-trajectory committee sigma_F < 18 meV/A"),
            PhysicsGate("G3_NVE_DRIFT", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "1,000-step NVE drift < 1e-4 eV/at/ps"),
            PhysicsGate("G3_FW_MSD", "max_framework_msd_a2", "<", 0.8, "structure", "Host framework MSD < 0.8 A^2 (no melting)"),
            PhysicsGate("G4_HALIDE_RATIO", "halide_d_ratio_li5_over_li7", ">=", 1.20, "transport", "Halide enhancement D(Li5)/D(Li7) >= 1.20"),
            PhysicsGate("G4_ARRHENIUS_R2", "arrhenius_r2", ">=", 0.96, "transport", "Arrhenius fit R^2 >= 0.96"),
            PhysicsGate("G4_BETA_300K", "diffusive_beta_300k", ">=", 0.75, "transport", "300 K diffusive exponent beta >= 0.75"),
            PhysicsGate("G5_RETENTION_R", "speedup_retention_r", ">=", 0.85, "retention", "Weight-agnostic retention R >= 0.85"),
        ],
    ).freeze()


def preset_liquid_water(
    *,
    campaign_id: str = "liquid_water_hbond_300k",
    target_chip: str = "nvidia_cuda",
) -> CampaignSpec:
    """Reference preset: Cross-domain covalent liquid water H-bond MD (unseen element H)."""
    return CampaignSpec(
        campaign_id=campaign_id,
        scientific_goal=(
            "Achieve intact covalent O-H bonding, physical tetrahedral g_OO(r) structure, "
            "and conserved 300 K liquid water self-diffusion on 512 H2O (1,536 atoms)."
        ),
        domain="molecular_liquid",
        target_chip=target_chip,
        natoms=1536,
        t_act=2,
        lightest_element="H",
        min_box_length_a=24.89,
        r_skin_a=6.35,
        dataset_ref="deepmodeling:h2o_pbe0ts_md",
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_intact_hbond_water",
                statement="Calibrated DPA4C reproduces 100% intact H2O molecules and PRL-2018 g_OO(r) first peak in [2.62, 2.92] A at 300 K.",
                candidate_systems=["H2O_512_2x2x2"],
                temperatures_k=[300.0],
                md_duration_ps=25.0,
                dt_fs=0.5,
                n_seeds=3,
            )
        ],
        gates=[
            PhysicsGate("W1_F_RMSE", "f_rmse_mev_a", "<", 48.0, "chemical_accuracy", "Held-out F-RMSE < 48 meV/A"),
            PhysicsGate("W1_E_RMSE", "e_rmse_shifted_mev_atom", "<", 2.0, "chemical_accuracy", "Shifted E-RMSE < 2.0 meV/atom"),
            PhysicsGate("W2_INTACT_H2O", "intact_h2o_pct", ">=", 99.9, "structure", "Intact H2O >= 99.9% (0 broken O-H bonds)"),
            PhysicsGate("W3_GOO_R1", "goo_r1_a", "between", 2.62, "structure", "g_OO(r) first peak r1 in [2.62, 2.92] A", threshold_hi=2.92),
            PhysicsGate("W3_GOO_G1", "goo_g1", "between", 2.1, "structure", "g_OO(r) peak height g1 in [2.1, 3.9]", threshold_hi=3.9),
            PhysicsGate("W4_NVE_DRIFT", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "NVE drift < 1e-4 eV/at/ps at dt=0.5 fs"),
            PhysicsGate("W4_SIGMA_F_MD", "sigma_f_md_mev_a", "<", 32.0, "uncertainty", "On-trajectory sigma_F < 32 meV/A"),
            PhysicsGate("W5_RETENTION_R", "speedup_retention_r", ">=", 0.85, "retention", "Weight-agnostic retention R >= 0.85"),
        ],
    ).freeze()


def preset_liquid_alloy(
    *,
    campaign_id: str = "agpd_melt_quench_2000k",
    target_chip: str = "nvidia_cuda",
) -> CampaignSpec:
    """Reference preset: High-temperature metallic alloy liquid melt-quench & partial RDF."""
    return CampaignSpec(
        campaign_id=campaign_id,
        scientific_goal="Quantify Ag-Pd liquid self-diffusion and partial RDF short-range ordering at 2000 K.",
        domain="liquid_alloy",
        target_chip=target_chip,
        natoms=256,
        t_act=2,
        lightest_element="Pd",
        min_box_length_a=16.0,
        r_skin_a=6.35,
        dataset_ref="local:A08_agpd_dft",
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_agpd_liquid_diffusion",
                statement="3500 K melt-quench to 2000 K reaches true liquid regime (MSD >= 10 A^2) with conserved NVE dynamics.",
                candidate_systems=["Ag25Pd75", "Ag50Pd50", "Ag75Pd25"],
                temperatures_k=[2000.0],
                md_duration_ps=50.0,
                dt_fs=1.0,
                n_seeds=3,
            )
        ],
        gates=[
            PhysicsGate("M1_F_RMSE", "f_rmse_mev_a", "<", 80.0, "chemical_accuracy", "Held-out F-RMSE < 80 meV/A"),
            PhysicsGate("M2_SIGMA_F_MD", "sigma_f_md_mev_a", "<", 25.0, "uncertainty", "On-trajectory sigma_F < 25 meV/A"),
            PhysicsGate("M3_NVE_DRIFT", "nve_drift_ev_per_atom_per_ps", "<", 1e-3, "conservation", "NVE drift < 1e-3 eV/at/ps"),
            PhysicsGate("M4_LIQUID_MSD", "min_liquid_msd_a2", ">=", 10.0, "transport", "True liquid MSD >= 10 A^2"),
            PhysicsGate("M5_RETENTION_R", "speedup_retention_r", ">=", 0.85, "retention", "Weight-agnostic retention R >= 0.85"),
        ],
    ).freeze()


def preset_custom(
    *,
    campaign_id: str,
    scientific_goal: str,
    domain: str,
    target_chip: str,
    natoms: int,
    t_act: int,
    lightest_element: str,
    min_box_length_a: float,
    hypotheses: List[HypothesisSpec],
    gates: List[PhysicsGate],
    r_skin_a: float = 6.35,
    dataset_ref: str = "",
) -> CampaignSpec:
    """Build and freeze a custom open-ended scientific campaign spec."""
    return CampaignSpec(
        campaign_id=campaign_id,
        scientific_goal=scientific_goal,
        domain=domain,
        target_chip=target_chip,
        natoms=natoms,
        t_act=t_act,
        lightest_element=lightest_element,
        min_box_length_a=min_box_length_a,
        r_skin_a=r_skin_a,
        hypotheses=hypotheses,
        gates=gates,
        dataset_ref=dataset_ref,
    ).freeze()


PRESETS: Dict[str, Tuple[str, Any]] = {
    "battery_electrolyte": ("Solid-state battery argyrodite cross-stoichiometry transport", preset_battery_electrolyte),
    "liquid_water": ("Cross-domain covalent liquid water H-bond MD (512 H2O)", preset_liquid_water),
    "liquid_alloy": ("High-temperature AgPd liquid alloy melt-quench", preset_liquid_alloy),
}
