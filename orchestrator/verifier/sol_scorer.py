"""Analytical Speed-of-Light (SOL) Roofline Scorer for EvoMatter Swarm A.

Directly adapts RSIBench-Infra's paper SOL normalization (`verify/inference/sol_score.py`):
    sol_score = 1 / (1 + (1 / p - 1 / r) / (1 - 1 / r))
where:
    p = gated reward (verified speedup after 5-stage judge + KDA^2 6-gate + GRM compliance)
    r = analytical_sol_throughput / baseline_throughput  (must be > 1.0)

Properties:
    - Failed correctness/GRM gate (p = 0)  -> sol_score = 0.0
    - Unmodified baseline (p = 1.0)        -> sol_score = 0.5
    - Analytical hardware SOL (p = r)      -> sol_score = 1.0
    - Headroom = max(0.0, 1.0 - sol_score) guides Swarm A's bottleneck allocation across
      heterogeneous chips (MTT S5000, Huawei Ascend 910, NVIDIA CUDA) and tasks (Train & Infer).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

SOL_FORMULA = "1 / (1 + (1 / speedup - 1 / sol_ratio) / (1 - 1 / sol_ratio))"


@dataclass(frozen=True)
class HardwareProfile:
    chip: str
    arch: str
    peak_fp32_tflops: float
    peak_matrix_fp16_bf16_tflops: float
    hbm_bw_gb_s: float
    onchip_sram_kib_per_core: float
    num_cores: int
    launch_floor_us: float


HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "mtt_s5000": HardwareProfile(
        chip="mtt_s5000",
        arch="mp_31",
        peak_fp32_tflops=22.84,
        peak_matrix_fp16_bf16_tflops=182.7,
        hbm_bw_gb_s=1600.0,
        onchip_sram_kib_per_core=128.0,
        num_cores=128,
        launch_floor_us=12.0,
    ),
    "ascend_910": HardwareProfile(
        chip="ascend_910",
        arch="dav-2201 (Ascend910_9382)",
        peak_fp32_tflops=20.0,
        peak_matrix_fp16_bf16_tflops=320.0,
        hbm_bw_gb_s=1600.0,
        onchip_sram_kib_per_core=192.0,
        num_cores=48,
        launch_floor_us=25.0,
    ),
    "nvidia_a100": HardwareProfile(
        chip="nvidia_a100",
        arch="sm_80",
        peak_fp32_tflops=19.5,
        peak_matrix_fp16_bf16_tflops=312.0,
        hbm_bw_gb_s=1555.0,
        onchip_sram_kib_per_core=164.0,
        num_cores=108,
        launch_floor_us=8.0,
    ),
    "nvidia_pro6000": HardwareProfile(
        chip="nvidia_pro6000",
        arch="sm_120",
        peak_fp32_tflops=125.0,
        peak_matrix_fp16_bf16_tflops=500.0,
        hbm_bw_gb_s=1792.0,
        onchip_sram_kib_per_core=228.0,
        num_cores=188,
        launch_floor_us=6.0,
    ),
}


@dataclass(frozen=True)
class SOLReference:
    """Analytical Speed-of-Light reference for one (chip, workload) task."""

    task_id: str
    chip: str
    domain: str  # "infer" | "train"
    natoms: int
    n_edges: int
    batch_size: int
    baseline_ms: float
    sol_ms_estimate: float
    unit: str = "steps/s"
    bound_regime: str = "compute_or_launch"
    assumptions: str = ""

    @property
    def baseline_throughput(self) -> float:
        return 1000.0 / max(1e-9, self.baseline_ms)

    @property
    def sol_throughput_estimate(self) -> float:
        return 1000.0 / max(1e-9, self.sol_ms_estimate)

    @property
    def sol_ratio(self) -> float:
        return self.sol_throughput_estimate / self.baseline_throughput

    def digest(self) -> str:
        payload = asdict(self)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["baseline_throughput"] = round(self.baseline_throughput, 4)
        d["sol_throughput_estimate"] = round(self.sol_throughput_estimate, 4)
        d["sol_ratio"] = round(self.sol_ratio, 4)
        d["digest_sha256"] = self.digest()[:16]
        return d


def estimate_dpa4c_sol_ms(
    chip: str,
    *,
    domain: str,
    natoms: int,
    n_edges: int,
    batch_size: int = 1,
    allow_matrix_cores: bool = False,
) -> tuple[float, str]:
    """First-principles Roofline analytical SOL lower bound (ms/step) for DPA4C Nano.

    Model geometry (verified from pretrained-dev.pt):
      - Edge radial + SwiGLU + Pair-FiLM + lmax=2 harmonics + analytic force bwd:
          ~1,650 FP32 FLOPs/directed edge (infer) | ~4,950 FLOPs/edge (train fwd+2nd-order bwd)
      - Atom FittingNet [70 -> 96 -> 96 -> 96 -> 1] fwd + bwd:
          ~102,000 FLOPs/atom (infer) | ~260,000 FLOPs/atom (train)
      - Minimum HBM footprint (resident coords/edges/forces + weights):
          coords+forces (24B/atom) + CSR edge metadata (24B/edge) + packed weights (214 KiB)
    """
    hw = HARDWARE_PROFILES.get(chip, HARDWARE_PROFILES["ascend_910"])
    tot_atoms = natoms * batch_size
    tot_edges = n_edges * batch_size

    if domain == "train":
        flops_vec = tot_edges * 2400.0 + tot_atoms * 60000.0
        flops_mat = tot_edges * 2550.0 + tot_atoms * 200000.0
        bytes_hbm = tot_atoms * 128.0 + tot_edges * 64.0 + 420_000.0
        # 3-4 fused kernel launches minimum in static graph
        launch_ms = (hw.launch_floor_us * 3.0) / 1000.0
    else:
        flops_vec = tot_edges * 900.0 + tot_atoms * 18000.0
        flops_mat = tot_edges * 750.0 + tot_atoms * 84000.0
        bytes_hbm = tot_atoms * 48.0 + tot_edges * 28.0 + 214_000.0
        # 2 fused native kernels minimum inside static graph
        launch_ms = (hw.launch_floor_us * 2.0) / 1000.0

    # Effective achievable analytical roofline (assuming 100% vector peak or Ozaki/BF16 matrix peak)
    vec_ms = (flops_vec / (hw.peak_fp32_tflops * 1e12)) * 1000.0
    mat_tflops = (
        hw.peak_matrix_fp16_bf16_tflops * (0.167 if domain == "infer" else 0.75)
        if allow_matrix_cores
        else hw.peak_fp32_tflops
    )
    mat_ms = (flops_mat / (mat_tflops * 1e12)) * 1000.0
    compute_ms = vec_ms + mat_ms
    bw_ms = (bytes_hbm / (hw.hbm_bw_gb_s * 1e9)) * 1000.0

    sol_ms = max(compute_ms, bw_ms) + launch_ms
    if launch_ms >= max(compute_ms, bw_ms):
        regime = "launch_bound"
    elif bw_ms >= compute_ms:
        regime = "hbm_bandwidth_bound"
    else:
        regime = "compute_bound"
    return round(sol_ms, 5), regime


def normalized_sol_score(speedup: float, sol_ratio: float) -> Optional[float]:
    """RSIBench-Infra SOL normalization: failed=0.0, baseline=0.5, analytical SOL=1.0."""
    if not math.isfinite(speedup) or speedup < 0:
        raise ValueError("Speedup must be finite and nonnegative")
    if not math.isfinite(sol_ratio) or sol_ratio <= 1.0:
        raise ValueError("sol_ratio (SOL/baseline) must be finite and > 1.0")
    if speedup == 0.0:
        return 0.0
    inv_r = 1.0 / sol_ratio
    if speedup <= 1.0:
        denom = 1.0 + speedup * (1.0 - 2.0 * inv_r)
        numer = speedup * (1.0 - inv_r)
    else:
        denom = 1.0 / speedup + 1.0 - 2.0 * inv_r
        numer = 1.0 - inv_r
    if denom <= 0.0:
        return None
    val = numer / denom
    return round(val, 6) if math.isfinite(val) else None


def score_with_sol(
    *,
    raw_speedup: float,
    gates_passed: bool,
    grm_compliant: bool,
    ref: SOLReference,
) -> Dict[str, Any]:
    """Compute gated reward, SOL-normalized score, and remaining hardware headroom."""
    reward = float(raw_speedup) if (gates_passed and grm_compliant) else 0.0
    sol_s = normalized_sol_score(reward, ref.sol_ratio)
    headroom = round(max(0.0, 1.0 - sol_s), 4) if sol_s is not None else 0.0
    return {
        "task_id": ref.task_id,
        "chip": ref.chip,
        "domain": ref.domain,
        "performance_score": round(float(raw_speedup), 4),
        "gates_passed": bool(gates_passed),
        "grm_compliant": bool(grm_compliant),
        "reward": round(reward, 4),
        "sol_ratio": round(ref.sol_ratio, 4),
        "sol_score": sol_s,
        "sol_score_valid": int(sol_s is not None),
        "sol_headroom": headroom,
        "sol_formula": SOL_FORMULA,
        "bound_regime": ref.bound_regime,
        "baseline_ms": ref.baseline_ms,
        "sol_ms_estimate": ref.sol_ms_estimate,
        "reference_digest": ref.digest()[:16],
    }


def build_default_dpa4c_sol_table() -> Dict[str, SOLReference]:
    """Canonical analytical SOL references for verified Ascend 910 & MTT S5000 DPA4C tasks."""
    specs = [
        # Huawei Ascend 910 (real measured v0 PyTorch baselines on openlibing-neXus002)
        ("ascend_infer_a08s_256", "ascend_910", "infer", 256, 17308, 1, 21.1383, False),
        ("ascend_infer_li6ps5cl_416", "ascend_910", "infer", 416, 24432, 1, 20.5814, False),
        ("ascend_infer_li6ps5cl_1404", "ascend_910", "infer", 1404, 82458, 1, 27.6529, True),
        ("ascend_infer_li6ps5cl_3328", "ascend_910", "infer", 3328, 195456, 1, 40.4921, True),
        ("ascend_train_a08_b16", "ascend_910", "train", 6, 150, 16, 50.3968, True),
        ("ascend_train_li6ps5cl_b8", "ascend_910", "train", 52, 3054, 8, 49.8560, True),
        # MTT S5000 (normalized to official cloud v0=1.0 -> relative ms units, SOL derived from mp_31)
        ("s5000_infer_gm9", "mtt_s5000", "infer", 416, 24432, 1, 16.0, True),
        ("s5000_train_gm3", "mtt_s5000", "train", 256, 17308, 4, 30.0, True),
    ]
    out: Dict[str, SOLReference] = {}
    for tid, chip, dom, nat, ned, bs, base_ms, mat_ok in specs:
        sol_ms, regime = estimate_dpa4c_sol_ms(
            chip, domain=dom, natoms=nat, n_edges=ned, batch_size=bs, allow_matrix_cores=mat_ok
        )
        # Ensure analytical SOL is strictly faster than unoptimized baseline
        sol_ms = min(sol_ms, base_ms * 0.45)
        out[tid] = SOLReference(
            task_id=tid,
            chip=chip,
            domain=dom,
            natoms=nat,
            n_edges=ned,
            batch_size=bs,
            baseline_ms=base_ms,
            sol_ms_estimate=round(sol_ms, 5),
            bound_regime=regime,
            assumptions=f"DPA4C Nano Roofline on {chip} (matrix_cores={'ON' if mat_ok else 'FP32_strict'})",
        )
    return out


def rank_bottlenecks_by_sol_headroom(scored_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Priority scheduler for Swarm A: rank tasks by largest remaining SOL headroom."""
    return sorted(
        scored_rows,
        key=lambda r: (float(r.get("sol_headroom", 0.0)), -float(r.get("sol_score") or 0.0)),
        reverse=True,
    )
