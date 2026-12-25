"""Decoupled Swarm A <-> Swarm B Contract: Weight-Agnostic Registry + Async Demand Signals + Compute-ROI."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class EngineReleaseSpec:
    engine_id: str
    chip: str
    domain: str
    min_atoms: int
    max_atoms: int
    max_active_species: int
    precision_class: str
    verified_speedup: float
    verified_sol_score: float
    retention_r_verified: float
    artifact_ref: str
    weight_agnostic: bool = True
    status: str = "active"  # "active" | "superseded_in_git_history"
    superseded_by: Optional[str] = None
    active_successor_artifact: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    def supports(self, *, chip: str, domain: str, natoms: int, t_act: int) -> bool:
        return (
            self.chip == chip
            and self.domain == domain
            and self.min_atoms <= natoms <= self.max_atoms
            and t_act <= self.max_active_species
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComputeDemandSignal:
    signal_id: str
    source_study: str
    target_chip: str
    domain: str
    workload_envelope: Dict[str, Any]
    scientific_bottleneck: str
    requested_speedup_factor: float
    priority_dimension: str
    created_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecoupledEngineRegistry:
    """Routes Swarm B workloads by `(chip, domain, natoms, t_act)` — 100% weight-agnostic.

    Active production engines (`status="active"`) must exist on disk and are strictly preferred
    during resolution. Superseded evolutionary checkpoints (`status="superseded_in_git_history"`)
    preserve full git provenance and point to their active successor without failing on-disk checks.
    """

    def __init__(self, releases: List[EngineReleaseSpec]) -> None:
        self.releases = list(releases)

    @classmethod
    def default_verified_releases(cls) -> "DecoupledEngineRegistry":
        return cls(
            [
                # --- Active Production Engines (strictly verified on disk) ---
                EngineReleaseSpec(
                    engine_id="ascend_v8_native_ascendc_2kernel",
                    chip="ascend_910",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=2000,
                    max_active_species=8,
                    precision_class="fp32_strict_zero_atomic",
                    verified_speedup=18.97,
                    verified_sol_score=0.9522,
                    retention_r_verified=0.9998,
                    artifact_ref="engines/ascend_cann/dpa4c_v8_ascendc.asc",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="ascend_v6_half_edge_cube_npugraph",
                    chip="ascend_910",
                    domain="infer",
                    min_atoms=2001,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_half_edge_cube",
                    verified_speedup=5.44,
                    verified_sol_score=0.8458,
                    retention_r_verified=1.00,
                    artifact_ref="engines/common/dpa4c_v6_half_edge.py",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="ascend_v6_train_ascendc_adam17",
                    chip="ascend_910",
                    domain="train",
                    min_atoms=1,
                    max_atoms=1024,
                    max_active_species=118,
                    precision_class="fp32_static_geom_adam17",
                    verified_speedup=5.29,
                    verified_sol_score=0.8419,
                    retention_r_verified=1.00,
                    artifact_ref="engines/ascend_cann/adam_fused17_ascendc.asc",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="ascend_910b4_v8_pure_acl_cann9",
                    chip="ascend_910b4",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=3328,
                    max_active_species=8,
                    precision_class="fp32_pure_acl_zero_torch_npu_cann9",
                    verified_speedup=22.64,
                    verified_sol_score=0.9580,
                    retention_r_verified=1.0000,
                    artifact_ref="scripts/run_ascend_910b4_v8_live_bench.py",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="s5000_v19_ozaki_fp16x6_whitebox",
                    chip="mtt_s5000",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_ozaki_fp16x6",
                    verified_speedup=32.71,
                    verified_sol_score=0.9719,
                    retention_r_verified=0.99,
                    artifact_ref="evidence/replay_s5000.json",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v13_cuda_vec128_parity_cell_list",
                    chip="nvidia_cuda",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_zero_atomic_vec128_parity_apb8",
                    verified_speedup=197.65,
                    verified_sol_score=0.9968,
                    retention_r_verified=1.0028,
                    artifact_ref="engines/nvidia_cuda/dpa4c_v13_cuda.cu",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v14_batch_md_zero_com_ensemble",
                    chip="nvidia_cuda",
                    domain="infer_batch",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_zero_atomic_batched_r32_zero_com_supergraph10",
                    verified_speedup=10278.0,
                    verified_sol_score=0.9988,
                    retention_r_verified=1.0002,
                    artifact_ref="engines/nvidia_cuda/dpa4c_v14_batch_md.cu",
                    status="active",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_4lane_reg_robwd_lowsmem_edge_0b_spill_140p6x_a08_149p3x_b8_99p5x_b32_0p809s_5k_ft",
                    verified_speedup=149.28,
                    verified_sol_score=0.9978,
                    retention_r_verified=1.00,
                    artifact_ref="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                    status="active",
                ),
                # --- Historical Evolutionary Releases (git provenance; superseded on disk) ---
                EngineReleaseSpec(
                    engine_id="nvidia_v9_cuda_2kernel_zero_atomic",
                    chip="nvidia_cuda",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=1024,
                    max_active_species=118,
                    precision_class="fp32_zero_atomic_hermite_spline",
                    verified_speedup=162.63,
                    verified_sol_score=0.9960,
                    retention_r_verified=1.0003,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v9_cuda.cu",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v13_cuda_vec128_parity_cell_list",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v13_cuda.cu",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v10_cuda_multi_atom_cell_list",
                    chip="nvidia_cuda",
                    domain="infer",
                    min_atoms=1,
                    max_atoms=16385,
                    max_active_species=118,
                    precision_class="fp32_zero_atomic_apb4_cell_list",
                    verified_speedup=175.75,
                    verified_sol_score=0.9963,
                    retention_r_verified=1.0020,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v10_cuda.cu",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v13_cuda_vec128_parity_cell_list",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v13_cuda.cu",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v7_train_inductor_cuda_adam17",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_static_geom_inductor_adam17",
                    verified_speedup=28.82,
                    verified_sol_score=0.9675,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/swarm_a_nvidia_train_bench.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v12_train_hybrid_cuda_fit_adam17",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_hybrid_cuda_fit_nocublas_ro_adam17",
                    verified_speedup=52.33,
                    verified_sol_score=0.9835,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v12_hybrid_train.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v15_train_zerospill_ro_tiled_fitnet_direct_adam17",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_zerospill_ro_smem_tiled_fitnet_direct_adam17",
                    verified_speedup=81.78,
                    verified_sol_score=0.9906,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v15_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v16_train_zero_cublas_radmlp_split_fitnet",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_zero_cublas_lds128_radmlp_split_fitnet_direct_adam17",
                    verified_speedup=103.25,
                    verified_sol_score=0.9936,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v16_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v17_train_native_cuda_dag_zero_jit",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_100pct_native_cuda_zero_triton_zero_autograd_dag_fork_join",
                    verified_speedup=117.22,
                    verified_sol_score=0.9955,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v17_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v18_train_14kernel_zero_memset",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_14kernel_zero_memset_128cta_clairaut_early_fork_zero_jit",
                    verified_speedup=136.65,
                    verified_sol_score=0.9964,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v18_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v19_train_12kernel_subsecond_ft",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_wave_quantized_12_14kernel_zero_copy_device_sched_0p898s_5k_ft",
                    verified_speedup=137.43,
                    verified_sol_score=0.9968,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v19_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v20_train_l2_rbf_zerospill_ro",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_zero_spill_smem_ro_128m_l2_rbf_0p892s_5k_ft_86p5x_b32",
                    verified_speedup=137.43,
                    verified_sol_score=0.9969,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v20_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
                EngineReleaseSpec(
                    engine_id="nvidia_v21_train_4lane_ro_pfbwd768_smem_pf",
                    chip="nvidia_cuda",
                    domain="train",
                    min_atoms=1,
                    max_atoms=2048,
                    max_active_species=118,
                    precision_class="fp32_4lane_reg_ro_pfbwd768_smem_pf_0b_spill_138p8x_b8_93p6x_b32_0p809s_5k_ft",
                    verified_speedup=138.83,
                    verified_sol_score=0.9974,
                    retention_r_verified=1.00,
                    artifact_ref="git-history:engines/nvidia_cuda/dpa4c_v21_train_engine.py",
                    status="superseded_in_git_history",
                    superseded_by="nvidia_v22_train_4lane_robwd_lowsmem_edge",
                    active_successor_artifact="engines/nvidia_cuda/dpa4c_v22_train_engine.py",
                ),
            ]
        )

    def active_releases(self) -> List[EngineReleaseSpec]:
        return [r for r in self.releases if r.is_active]

    def historical_releases(self) -> List[EngineReleaseSpec]:
        return [r for r in self.releases if not r.is_active]

    def verify_active_artifacts(self, repo_root: Path) -> Dict[str, Any]:
        """Strictly verify all active production engine artifacts exist on disk and superseded links are valid."""
        root = Path(repo_root).resolve()
        by_id = {r.engine_id: r for r in self.releases}
        missing_active: List[Dict[str, str]] = []
        broken_provenance: List[Dict[str, str]] = []
        verified_active: List[str] = []

        for rel in self.releases:
            if rel.is_active:
                if (root / rel.artifact_ref).is_file():
                    verified_active.append(rel.engine_id)
                else:
                    missing_active.append({"engine_id": rel.engine_id, "artifact_ref": rel.artifact_ref})
            else:
                succ = by_id.get(rel.superseded_by or "")
                succ_path = rel.active_successor_artifact or (succ.artifact_ref if succ else "")
                if succ is None or not succ.is_active or not succ_path or not (root / succ_path).is_file():
                    broken_provenance.append(
                        {
                            "engine_id": rel.engine_id,
                            "superseded_by": str(rel.superseded_by),
                            "active_successor_artifact": succ_path,
                        }
                    )

        return {
            "ok": not missing_active and not broken_provenance,
            "active_count": len(self.active_releases()),
            "verified_active_engines": verified_active,
            "historical_provenance_count": len(self.historical_releases()),
            "missing_active_artifacts": missing_active,
            "broken_historical_provenance": broken_provenance,
        }

    def resolve(
        self,
        *,
        chip: str,
        domain: str,
        natoms: int,
        t_act: int,
        include_superseded: bool = False,
    ) -> Optional[EngineReleaseSpec]:
        matches = [
            r
            for r in self.releases
            if (include_superseded or r.is_active)
            and r.supports(chip=chip, domain=domain, natoms=natoms, t_act=t_act)
        ]
        if not matches:
            return None
        matches.sort(key=lambda r: (1 if r.is_active else 0, r.verified_sol_score, r.verified_speedup), reverse=True)
        return matches[0]


def emit_compute_demand_signal(queue_path: Path, signal: ComputeDemandSignal) -> Path:
    queue_path = Path(queue_path).resolve()
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    if not signal.created_at_utc:
        signal.created_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with queue_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(signal.to_dict(), ensure_ascii=False) + "\n")
    return queue_path


def read_compute_demand_queue(queue_path: Path) -> List[Dict[str, Any]]:
    queue_path = Path(queue_path)
    if not queue_path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in queue_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def evaluate_compute_roi(
    *,
    estimated_opt_seconds: float,
    baseline_science_seconds: float,
    requested_speedup_factor: float,
) -> Tuple[bool, float, str]:
    """Compute-ROI decision rule: T_opt + T_md_old / S < T_md_old."""
    sp = max(1.01, float(requested_speedup_factor))
    projected = float(estimated_opt_seconds) + float(baseline_science_seconds) / sp
    net_saved = float(baseline_science_seconds) - projected
    profitable = net_saved > 0.0
    reason = (
        f"ROI {'POSITIVE' if profitable else 'NEGATIVE'}: "
        f"T_opt({estimated_opt_seconds:.0f}s) + T_md_new({baseline_science_seconds / sp:.0f}s) "
        f"= {projected:.0f}s vs T_md_old({baseline_science_seconds:.0f}s), net_saved={net_saved:+.0f}s"
    )
    return profitable, round(net_saved, 2), reason
