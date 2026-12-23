"""Download and convert Zenodo 18902499 (Li6PS5Cl) DFT dataset to DeepMD format for DPA4C finetuning.

Dataset provenance:
  A. Poletayev (2026), "Training data and models for molecular dynamics of Li6PS5Cl",
  DOI: 10.5281/zenodo.18902499, License: CC-BY-4.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ZENODO_URL = "https://zenodo.org/api/records/18902499/files/datasets.zip/content"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_datasets(dest_zip: Path) -> Path:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    if dest_zip.exists() and dest_zip.stat().st_size > 10_000_000:
        print(f"[skip] already downloaded: {dest_zip} ({dest_zip.stat().st_size:,} bytes)")
        return dest_zip
    print(f"[download] {ZENODO_URL} -> {dest_zip}")
    urllib.request.urlretrieve(ZENODO_URL, dest_zip)
    print(f"[done] size={dest_zip.stat().st_size:,} sha256={sha256_file(dest_zip)}")
    return dest_zip


def export_deepmd_system(
    out_dir: Path,
    symbols: List[str],
    coords: np.ndarray,
    boxes: np.ndarray,
    energies: np.ndarray,
    forces: np.ndarray,
) -> None:
    """Write a standard DeepMD system (type.raw, type_map.raw, set.000/*.npy)."""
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


def convert_extxyz_tree(extract_dir: Path, out_root: Path, val_frac: float = 0.1, test_frac: float = 0.1) -> Dict[str, object]:
    """Scan extracted .xyz/.extxyz files, group by stoichiometry/atom ordering, and split chronologically without leakage."""
    from ase.io import read as ase_read

    xyz_files = sorted(list(extract_dir.rglob("*.extxyz")) + list(extract_dir.rglob("*.xyz")))
    if not xyz_files:
        raise FileNotFoundError(f"No .xyz/.extxyz files found under {extract_dir}")

    summary = {"source_files": [str(p.relative_to(extract_dir)) for p in xyz_files], "systems": {}}
    grouped: Dict[Tuple[str, ...], List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = defaultdict(list)

    for xf in xyz_files:
        frames = ase_read(str(xf), index=":")
        for atoms in frames:
            e = atoms.info.get("energy", atoms.info.get("REF_energy", None))
            if e is None and atoms.calc is not None:
                e = atoms.get_potential_energy()
            f = atoms.arrays.get("forces", atoms.arrays.get("REF_forces", None))
            if f is None and atoms.calc is not None:
                f = atoms.get_forces()
            if e is None or f is None:
                continue
            key = tuple(atoms.get_chemical_symbols())
            grouped[key].append((
                atoms.get_positions().astype(np.float64),
                atoms.get_cell().array.astype(np.float64),
                float(e),
                np.asarray(f, dtype=np.float64),
            ))

    for idx, (sym_tuple, items) in enumerate(sorted(grouped.items(), key=lambda kv: -len(kv[1]))):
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
            "train_frames": n_trn,
            "val_frames": n_val,
            "test_frames": n_test,
        }

    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("./data/li6ps5cl"))
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()

    zip_path = download_datasets(args.work_dir / "datasets.zip")
    extract_dir = args.work_dir / "raw"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    if args.inspect_only:
        for p in sorted(extract_dir.rglob("*")):
            if p.is_file():
                print(f"  {p.relative_to(extract_dir)} ({p.stat().st_size:,} B)")
        return
    summary = convert_extxyz_tree(extract_dir, args.work_dir / "deepmd")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
