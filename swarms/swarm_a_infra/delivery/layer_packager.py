"""Atomic Deliver-Before-Optimize OCI-Style Whitebox Layer Packager.

Directly implements RSIBench-Infra's OCI filesystem layer delivery contract:
  - Phase 0 ("Deliver Before Optimize"): package and verify the baseline deliverable
    before starting optimization, so a valid deliverable always exists.
  - Explicit `DELIVER` manifest (never blind `git add -A`, no `__pycache__`, no `.git`,
    no model weights/logs/caches).
  - Supports OCI whiteout markers (`.wh.<filename>`).
  - Atomic validation & replacement (`temp -> validate gzip/tar/paths/size -> os.replace`)
    so failed or unverified experiments can NEVER corrupt the last-known-good layer.
  - Clean-room applier (`apply_layer_to_clean_root`) for 3-body isolated evaluation:
    Agent Workspace -> Clean Patched Copy -> Independent Immutable Judge.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

FORBIDDEN_PATH_PARTS = (".git", "__pycache__", ".pytest_cache", "node_modules", ".venv")
FORBIDDEN_PREFIXES = ("proc/", "sys/", "dev/", "run/", "logs/")
FORBIDDEN_SUFFIXES = (".pyc", ".pyo", ".pt", ".pt2", ".ckpt", ".safetensors", ".bin", ".log")
MAX_COMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MiB (RSIBench-Infra limit)
MAX_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GiB


class LayerContractError(ValueError):
    """Raised when a deliverable layer violates the OCI whitebox packaging contract."""


@dataclass
class LayerReceipt:
    layer_path: str
    sha256: str
    diff_id_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int
    delivered_files: List[str]
    whiteouts: List[str] = field(default_factory=list)
    required_entrypoint: str = ""
    created_at_utc: str = ""
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_relpath(rel: str) -> str:
    norm = str(rel).replace("\\", "/").lstrip("./")
    if not norm or norm.startswith("/") or ".." in Path(norm).parts:
        raise LayerContractError(f"Illegal path in DELIVER list: {rel!r}")
    parts = Path(norm).parts
    for bad in FORBIDDEN_PATH_PARTS:
        if bad in parts:
            raise LayerContractError(f"Forbidden directory {bad!r} in DELIVER path: {norm!r}")
    for pref in FORBIDDEN_PREFIXES:
        if norm.startswith(pref):
            raise LayerContractError(f"Forbidden system prefix {pref!r} in DELIVER path: {norm!r}")
    if Path(norm).suffix.lower() in FORBIDDEN_SUFFIXES:
        raise LayerContractError(f"Forbidden binary/weight/cache suffix in DELIVER path: {norm!r}")
    return norm


def build_and_commit_layer(
    *,
    repo_root: Path,
    deliver_relpaths: Sequence[str],
    out_layer_path: Path,
    required_entrypoint: str = "",
    whiteout_relpaths: Sequence[str] = (),
    label: str = "candidate",
) -> LayerReceipt:
    """Build, validate, and atomically commit a root-relative OCI-style `tar.gz` patch layer."""
    repo_root = Path(repo_root).resolve()
    out_layer_path = Path(out_layer_path).resolve()
    out_layer_path.parent.mkdir(parents=True, exist_ok=True)

    norm_files = sorted({_validate_relpath(r) for r in deliver_relpaths})
    if not norm_files:
        raise LayerContractError("DELIVER list cannot be empty")
    req_ep = _validate_relpath(required_entrypoint) if required_entrypoint else ""
    if req_ep and req_ep not in norm_files:
        raise LayerContractError(f"Required entrypoint {req_ep!r} missing from DELIVER list")

    norm_wh = sorted({_validate_relpath(w) for w in whiteout_relpaths})

    # Write deterministic tar into memory/temp to compute exact uncompressed diff_id (OCI spec)
    raw_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_tar_buf, mode="w") as tar:
        seen_dirs: set[str] = set()
        for rel in norm_files:
            src = repo_root / rel
            if not src.exists() or not src.is_file() or src.is_symlink():
                raise LayerContractError(f"DELIVER entry must be an existing regular file: {rel!r}")
            # Emit explicit ancestor directory entries (OCI spec requirement)
            for parent in reversed(Path(rel).parents):
                p_str = parent.as_posix()
                if p_str in (".", "") or p_str in seen_dirs:
                    continue
                d_info = tarfile.TarInfo(name=p_str)
                d_info.type = tarfile.DIRTYPE
                d_info.mode = 0o755
                d_info.mtime = 0
                tar.addfile(d_info)
                seen_dirs.add(p_str)
            data = src.read_bytes()
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mode = 0o755 if rel.endswith(".sh") else 0o644
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))

        for wh_target in norm_wh:
            wh_p = Path(wh_target)
            wh_name = (wh_p.parent / f".wh.{wh_p.name}").as_posix().lstrip("./")
            info = tarfile.TarInfo(name=wh_name)
            info.size = 0
            info.mode = 0o644
            info.mtime = 0
            tar.addfile(info, io.BytesIO(b""))

    raw_bytes = raw_tar_buf.getvalue()
    if len(raw_bytes) > MAX_UNCOMPRESSED_BYTES:
        raise LayerContractError(f"Uncompressed layer exceeds 1 GiB ({len(raw_bytes)} bytes)")
    diff_id = hashlib.sha256(raw_bytes).hexdigest()

    # Compress to temporary sibling file, verify completely, then atomically replace target
    fd, tmp_name = tempfile.mkstemp(prefix=".layer_", suffix=".tar.gz", dir=str(out_layer_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as raw_f, gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_f, mtime=0) as gz:
            gz.write(raw_bytes)
        comp_bytes = tmp_path.stat().st_size
        if comp_bytes > MAX_COMPRESSED_BYTES:
            raise LayerContractError(f"Compressed layer exceeds 100 MiB ({comp_bytes} bytes)")

        # Read-back verification before atomic commit
        verify_layer_archive(tmp_path, required_entrypoint=req_ep)
        layer_sha = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        os.replace(tmp_path, out_layer_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    receipt = LayerReceipt(
        layer_path=str(out_layer_path),
        sha256=layer_sha,
        diff_id_sha256=diff_id,
        compressed_bytes=comp_bytes,
        uncompressed_bytes=len(raw_bytes),
        delivered_files=norm_files,
        whiteouts=norm_wh,
        required_entrypoint=req_ep,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        label=label,
    )
    receipt_path = out_layer_path.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt.to_dict(), indent=2), encoding="utf-8")
    return receipt


def verify_layer_archive(layer_path: Path, *, required_entrypoint: str = "") -> List[str]:
    """Validate gzip/tar structure, entry types, path safety, and optional entrypoint."""
    members_files: List[str] = []
    with tarfile.open(layer_path, "r:gz") as tar:
        for m in tar.getmembers():
            norm = m.name.lstrip("./")
            if not norm:
                continue
            if m.issym() or m.islnk() or m.isdev() or m.isfifo():
                raise LayerContractError(f"Unsafe tar member type: {m.name!r}")
            if m.name.startswith("/") or ".." in Path(norm).parts:
                raise LayerContractError(f"Path escape in layer: {m.name!r}")
            if m.isfile():
                members_files.append(norm)
    if required_entrypoint and required_entrypoint not in members_files:
        raise LayerContractError(f"Required entrypoint {required_entrypoint!r} absent in archive")
    return sorted(members_files)


def apply_layer_to_clean_root(layer_path: Path, clean_root: Path) -> Dict[str, List[str]]:
    """Apply an OCI-style whitebox patch layer onto a clean base workspace (honoring .wh. whiteouts)."""
    clean_root = Path(clean_root).resolve()
    clean_root.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    deleted: List[str] = []

    with tarfile.open(layer_path, "r:gz") as tar:
        for m in tar.getmembers():
            norm = m.name.lstrip("./")
            if not norm:
                continue
            if m.issym() or m.islnk() or m.isdev() or m.isfifo() or ".." in Path(norm).parts or m.name.startswith("/"):
                raise LayerContractError(f"Refusing unsafe member during clean apply: {m.name!r}")
            p = Path(norm)
            if m.isfile() and p.name.startswith(".wh."):
                target_name = p.name[len(".wh.") :]
                target = clean_root / p.parent / target_name
                if target.exists() and target.is_file():
                    target.unlink()
                    deleted.append((p.parent / target_name).as_posix().lstrip("./"))
                continue
            dest = clean_root / norm
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(m)
                dest.write_bytes(src.read() if src is not None else b"")
                written.append(norm)
    return {"written": sorted(written), "deleted": sorted(deleted)}
