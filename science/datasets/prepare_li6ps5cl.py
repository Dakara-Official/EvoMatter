"""Zero-dependency downloader & converter for Zenodo 18902499 (Li6PS5Cl) DFT dataset -> DeepMD format.

Parses extended XYZ (.xyz / .extxyz) natively in pure Python + NumPy (no ASE dependency required),
extracts coordinates, triclinic lattice vectors, total energies (eV), and atomic forces (eV/A),
and exports leakage-free chronological Train (80%) / Val (10%) / Test (10%) DeepMD systems.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from collections import defaultdict
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parent, *_HERE.parents):
    if (_cand / "engines" / "common" / "paths.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
try:
    from engines.common.paths import bootstrap_evomatter_paths, resolve_ascendc_so, resolve_evomatter_root
    bootstrap_evomatter_paths(_HERE)
except ImportError:
    def resolve_evomatter_root(explicit=None):
        return Path(explicit).resolve() if explicit else Path(os.environ.get("EVOMATTER_ROOT", str(_HERE.parent))).resolve()
    def resolve_ascendc_so(so_name, root=None):
        r = resolve_evomatter_root(root)
        for c in (r / "engines" / "ascend_cann" / "build" / so_name, r / "ascendc_lab" / so_name):
            if c.is_file():
                return c
        return r / "ascendc_lab" / so_name

from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

ZENODO_URL = "https://zenodo.org/api/records/18902499/files/datasets.zip/content"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_extxyz_stream(path: Path) -> Iterator[Tuple[List[str], np.ndarray, np.ndarray, Optional[float], Optional[np.ndarray]]]:
    """Stream frames from an extended XYZ file with zero external dependencies."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            n_line = f.readline()
            if not n_line:
                break
            n_line = n_line.strip()
            if not n_line:
                continue
            nat = int(n_line)
            hdr = f.readline().strip()

            # Parse Lattice="..."
            lat_m = re.search(r'Lattice="([^"]+)"', hdr)
            box = np.fromstring(lat_m.group(1), sep=" ", dtype=np.float64).reshape(3, 3) if lat_m else np.eye(3) * 20.0

            # Parse energy / REF_energy / free_energy
            e_val: Optional[float] = None
            for key in ("REF_energy", "energy", "free_energy", "Energy"):
                em = re.search(rf'(?:^|\s){key}=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', hdr)
                if em:
                    e_val = float(em.group(1))
                    break

            # Parse Properties=species:S:1:pos:R:3:forces:R:3 (or REF_forces / force)
            prop_m = re.search(r'Properties=([^\s]+)', hdr)
            pos_col = 1
            force_col: Optional[int] = None
            if prop_m:
                parts = prop_m.group(1).split(":")
                col = 0
                for k in range(0, len(parts) - 2, 3):
                    pname, _, pcnt = parts[k], parts[k + 1], int(parts[k + 2])
                    if pname in ("pos", "positions"):
                        pos_col = col
                    elif pname in ("forces", "REF_forces", "force"):
                        force_col = col
                    col += pcnt

            syms: List[str] = []
            coords = np.empty((nat, 3), dtype=np.float64)
            forces = np.empty((nat, 3), dtype=np.float64) if force_col is not None else None
            for i in range(nat):
                toks = f.readline().split()
                syms.append(toks[0])
                coords[i, 0] = float(toks[pos_col])
                coords[i, 1] = float(toks[pos_col + 1])
                coords[i, 2] = float(toks[pos_col + 2])
                if force_col is not None and forces is not None:
                    forces[i, 0] = float(toks[force_col])
                    forces[i, 1] = float(toks[force_col + 1])
                    forces[i, 2] = float(toks[force_col + 2])
            yield syms, coords, box, e_val, forces


def export_deepmd_system(
    out_dir: Path,
    symbols: List[str],
    coords: np.ndarray,
    boxes: np.ndarray,
    energies: np.ndarray,
    forces: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(symbols))
    sym_to_idx = {s: i for i, s in enumerate(uniq)}
    type_raw = np.array([sym_to_idx[s] for s in symbols], dtype=np.int64)
    (out_dir / "type_map.raw").write_text("\n".join(uniq) + "\n", encoding="utf-8")
    np.savetxt(out_dir / "type.raw", type_raw, fmt="%d")

    set_dir = out_dir / "set.000"
    set_dir.mkdir(parents=True, exist_ok=True)
    nf, nat, _ = coords.shape
    np.save(set_dir / "coord.npy", coords.reshape(nf, nat * 3).astype(np.float64))
    np.save(set_dir / "box.npy", boxes.reshape(nf, 9).astype(np.float64))
    np.save(set_dir / "energy.npy", energies.reshape(nf).astype(np.float64))
    np.save(set_dir / "force.npy", forces.reshape(nf, nat * 3).astype(np.float64))


def convert_extxyz_tree(
    extract_dir: Path,
    out_root: Path,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    max_frames_per_sys: int = 1500,
    only_file: Optional[str] = None,
) -> Dict[str, object]:
    if only_file:
        target = extract_dir / only_file
        if not target.exists():
            raise FileNotFoundError(f"Requested file not found: {target}")
        xyz_files = [target]
    else:
        raw_files = list(extract_dir.rglob("*.extxyz")) + list(extract_dir.rglob("*.xyz"))
        xyz_files = sorted(
            p for p in raw_files
            if "__MACOSX" not in p.parts and not p.name.startswith("._")
        )
    if not xyz_files:
        raise FileNotFoundError(f"No .xyz/.extxyz files found under {extract_dir}")

    summary: Dict[str, object] = {"source_files": [str(p.relative_to(extract_dir)) for p in xyz_files], "systems": {}}
    grouped: Dict[Tuple[str, ...], List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = defaultdict(list)

    for xf in xyz_files:
        for syms, coords, box, e_val, forces in parse_extxyz_stream(xf):
            if e_val is None or forces is None:
                continue
            key = tuple(syms)
            grouped[key].append((coords, box, e_val, forces))

    for idx, (sym_tuple, items) in enumerate(sorted(grouped.items(), key=lambda kv: -len(kv[1]))):
        total_raw_frames = len(items)
        if max_frames_per_sys > 0 and len(items) > max_frames_per_sys:
            stride = np.linspace(0, len(items) - 1, num=max_frames_per_sys, dtype=np.int64)
            items = [items[int(i)] for i in stride]
        nf = len(items)
        if nf < 10:
            continue
        n_test = max(1, int(round(nf * test_frac)))
        n_val = max(1, int(round(nf * val_frac)))
        n_trn = nf - n_val - n_test
        if n_trn < 5:
            continue

        coords = np.stack([x[0] for x in items], axis=0)
        boxes = np.stack([x[1] for x in items], axis=0)
        energies = np.array([x[2] for x in items], dtype=np.float64)
        forces = np.stack([x[3] for x in items], axis=0)

        sys_name = f"li6ps5cl_sys{idx:02d}_n{len(sym_tuple)}"
        for split_name, sl in [
            ("train", slice(0, n_trn)),
            ("val", slice(n_trn, n_trn + n_val)),
            ("test", slice(n_trn + n_val, nf)),
        ]:
            export_deepmd_system(
                out_root / split_name / sys_name,
                list(sym_tuple),
                coords[sl],
                boxes[sl],
                energies[sl],
                forces[sl],
            )
        summary["systems"][sys_name] = {
            "natoms": len(sym_tuple),
            "elements": sorted(set(sym_tuple)),
            "composition": {el: sym_tuple.count(el) for el in sorted(set(sym_tuple))},
            "raw_frames_available": total_raw_frames,
            "train_frames": n_trn,
            "val_frames": n_val,
            "test_frames": n_test,
        }

        # Export clean 1x1x1 and 2x2x2 supercell seed structures from the lowest-energy frame
        best_i = int(np.argmin(energies))
        c0 = coords[best_i]
        b0 = boxes[best_i]
        syms0 = list(sym_tuple)
        sc_coords, sc_syms = [], []
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    shift = ix * b0[0] + iy * b0[1] + iz * b0[2]
                    sc_coords.append(c0 + shift[None, :])
                    sc_syms.extend(syms0)
        sc_coords_arr = np.concatenate(sc_coords, axis=0)
        sc_box = b0 * 2.0
        np.savez(
            out_root / f"{sys_name}_seed_1x1x1.npz",
            symbols=np.array(syms0),
            coords=c0,
            box=b0,
            energy=energies[best_i],
        )
        np.savez(
            out_root / f"{sys_name}_seed_2x2x2.npz",
            symbols=np.array(sc_syms),
            coords=sc_coords_arr,
            box=sc_box,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=(resolve_evomatter_root() / "data" / "li6ps5cl"))
    ap.add_argument("--out-subdir", type=str, default="deepmd_pbesol")
    ap.add_argument("--only-file", type=str, default="230923_PBEsol_28100.extxyz")
    ap.add_argument("--max-frames", type=int, default=2000)
    args = ap.parse_args()

    extract_dir = args.work_dir / "raw"
    if not extract_dir.exists():
        zip_path = args.work_dir / "datasets.zip"
        if not zip_path.exists():
            args.work_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(ZENODO_URL, zip_path)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    summary = convert_extxyz_tree(
        extract_dir,
        args.work_dir / args.out_subdir,
        max_frames_per_sys=args.max_frames,
        only_file=args.only_file or None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
