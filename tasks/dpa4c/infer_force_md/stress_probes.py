"""Untimed Stage-2 Physical Stress Probes for `dpa4c_infer_force_md` (NVlabs/kda `stress_probes.py` style).

Generates deterministic edge-case molecular configurations that normal public benchmarks rarely hit:
  1. `odd_n13_gate4`         : Prime atom count N=13 catching vector-width tail / warp-alignment bugs.
  2. `short_range_1p5a`      : Close contact pair r=1.55 A stressing 1/r, 1/r^2, and Bessel derivatives.
  3. `cutoff_boundary_6p0a`  : Pairs straddling r=5.999 A and r=6.001 A catching cutoff discontinuities.
  4. `isolated_zero_neighbor`: One atom >12 A away from all others (degree=0) catching div-by-zero / empty-CSR bugs.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def build_stress_probe_cases(seed: int = 2027) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)

    # 1. Odd-N=13 multi-element argyrodite slice (physical min_dist > 2.1 A)
    box13 = np.diag([14.0, 14.0, 14.0]).astype(np.float64)
    g13 = np.mgrid[0:3, 0:3, 0:2].reshape(3, -1).T[:13].astype(np.float64) * 3.8 + 2.0
    coords13 = g13 + rng.normal(0.0, 0.25, size=g13.shape)
    syms13 = ["Li", "Li", "Li", "Li", "Li", "Li", "P", "S", "S", "S", "S", "S", "Cl"]

    # 2. Short-range close contact (r = 1.55 A)
    box_sr = np.diag([16.0, 16.0, 16.0]).astype(np.float64)
    coords_sr = np.array(
        [[4.0, 4.0, 4.0], [5.55, 4.0, 4.0], [4.0, 6.2, 4.0], [7.5, 7.5, 7.5]],
        dtype=np.float64,
    )
    syms_sr = ["Li", "S", "P", "Cl"]

    # 3. Cutoff boundary straddle (r = 5.999 A vs 6.001 A)
    box_cut = np.diag([25.0, 25.0, 25.0]).astype(np.float64)
    coords_cut = np.array(
        [[5.0, 5.0, 5.0], [10.999, 5.0, 5.0], [5.0, 11.001, 5.0], [5.0, 5.0, 10.995]],
        dtype=np.float64,
    )
    syms_cut = ["Ag", "Pd", "Ag", "Pd"]

    # 4. Zero-neighbor isolated atom (tests CSR deg=0 empty tile handling)
    box_iso = np.diag([30.0, 30.0, 30.0]).astype(np.float64)
    coords_iso = np.array(
        [[2.0, 2.0, 2.0], [4.5, 2.0, 2.0], [18.0, 18.0, 18.0]],
        dtype=np.float64,
    )
    syms_iso = ["Li", "Cl", "P"]

    return [
        {"id": "odd_n13_gate4", "timed": False, "symbols": syms13, "coords": coords13, "box": box13},
        {"id": "short_range_1p5a", "timed": False, "symbols": syms_sr, "coords": coords_sr, "box": box_sr},
        {"id": "cutoff_boundary_6p0a", "timed": False, "symbols": syms_cut, "coords": coords_cut, "box": box_cut},
        {"id": "isolated_zero_neighbor", "timed": False, "symbols": syms_iso, "coords": coords_iso, "box": box_iso},
    ]
