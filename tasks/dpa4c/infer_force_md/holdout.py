"""Private Stage-3 Holdout Generator for `dpa4c_infer_force_md` (NVlabs/kda `holdout.py` style).

Generates secret-seeded triclinic & unseen-stoichiometry structures outside the public shape set.
In production Judge runs, only aggregate PASS/FAIL and weighted hidden speedup are returned to agents.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np


def build_private_holdout_cases(secret_seed: int = 987654321) -> List[Dict[str, object]]:
    rng = np.random.default_rng(secret_seed)
    cases: List[Dict[str, object]] = []

    # Hidden 1: Salted triclinic shear cell (tests non-orthorhombic PBC + dynamic salt, physical min_dist > 2.3 A)
    triclinic_box = np.array(
        [[16.2, 1.4, 0.0], [0.7, 16.6, 1.1], [0.0, 0.9, 15.9]],
        dtype=np.float64,
    )
    n_tri = 79  # Unseen prime atom count
    g5 = np.mgrid[0:5, 0:5, 0:4].reshape(3, -1).T.astype(np.float64)
    frac_grid = (g5[:n_tri] + 0.5) / np.array([5.0, 5.0, 4.0])
    frac = np.clip(frac_grid + rng.normal(0.0, 0.015, size=frac_grid.shape), 0.03, 0.97)
    coords_tri = frac @ triclinic_box
    syms_tri = ["Ag" if i % 3 == 0 else "Pd" for i in range(n_tri)]
    cases.append(
        {
            "id": "hidden_triclinic_agpd_79",
            "timed": True,
            "weight": 0.25,
            "symbols": syms_tri,
            "coords": coords_tri,
            "box": triclinic_box,
        }
    )

    # Hidden 2: Unseen halide-rich stoichiometry Li5PS4Cl2 cluster (N=100)
    box_cl2 = np.diag([16.5, 16.5, 16.5]).astype(np.float64)
    # Grid + jitter so no unphysical nuclear overlaps occur
    grid = np.mgrid[0:5, 0:5, 0:4].reshape(3, -1).T.astype(np.float64) * 3.1 + 1.5
    coords_cl2 = grid + rng.normal(0.0, 0.18, size=grid.shape)
    syms_cl2 = (["Li"] * 5 + ["P"] + ["S"] * 4 + ["Cl"] * 2) * 8 + ["Li", "S", "Cl", "Li"]
    cases.append(
        {
            "id": "hidden_li5ps4cl2_100",
            "timed": True,
            "weight": 0.35,
            "symbols": syms_cl2[:100],
            "coords": coords_cl2,
            "box": box_cl2,
        }
    )

    # Hidden 3: Large multi-scale proxy (N=343 = 7^3 odd cube)
    box_343 = np.diag([22.0, 22.0, 22.0]).astype(np.float64)
    grid3 = np.mgrid[0:7, 0:7, 0:7].reshape(3, -1).T.astype(np.float64) * 3.0 + 1.2
    coords_343 = grid3 + rng.normal(0.0, 0.15, size=grid3.shape)
    syms_343 = [["Li", "P", "S", "Cl"][i % 4] for i in range(343)]
    cases.append(
        {
            "id": "hidden_argyrodite_343",
            "timed": True,
            "weight": 0.40,
            "symbols": syms_343,
            "coords": coords_343,
            "box": box_343,
        }
    )
    return cases
