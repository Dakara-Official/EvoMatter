"""Weight-Agnostic Decoupled Engine Registry, Async ComputeDemandSignal, and Compute-ROI Gate."""

from .engine_contract import (
    ComputeDemandSignal,
    DecoupledEngineRegistry,
    EngineReleaseSpec,
    emit_compute_demand_signal,
    evaluate_compute_roi,
    read_compute_demand_queue,
)

__all__ = [
    "ComputeDemandSignal",
    "DecoupledEngineRegistry",
    "EngineReleaseSpec",
    "emit_compute_demand_signal",
    "evaluate_compute_roi",
    "read_compute_demand_queue",
]
