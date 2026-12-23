"""Exclusive Multi-Chip Accelerator Broker & Lease Manager (KDA `broker.py` + `gpu_lease.py`).

Prevents cross-cell GPU/NPU contention across parallel Swarm A cells and Judge workers:
  - Atomic directory-based exclusive device leases (`npu:0`, `npu:1`, `cuda:0`, `musa:0`)
  - Automatic stale-lock recovery when an owning PID has terminated unexpectedly
  - Real device clock / thermal / power telemetry snapshots (`npu-smi`, `nvidia-smi`, `mthreads-gmi`)
  - Append-only JSONL job receipt audit log
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def probe_device_telemetry(device_id: str) -> Dict[str, Any]:
    """Capture non-intrusive hardware clock/temp/power telemetry for ABBA hygiene."""
    dev_low = device_id.lower()
    if dev_low.startswith("npu"):
        cmd = ["npu-smi", "info"]
        tool = "npu-smi"
    elif dev_low.startswith("cuda"):
        idx = dev_low.split(":")[1] if ":" in dev_low else "0"
        cmd = [
            "nvidia-smi",
            "-i",
            idx,
            "--query-gpu=name,clocks.gr,temperature.gpu,power.draw",
            "--format=csv,noheader",
        ]
        tool = "nvidia-smi"
    elif dev_low.startswith("musa"):
        cmd = ["mthreads-gmi", "-q"]
        tool = "mthreads-gmi"
    else:
        return {"device_id": device_id, "tool": "cpu_mock", "status": "ok"}

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        snippet = (proc.stdout or proc.stderr).strip().splitlines()[:8]
        return {
            "device_id": device_id,
            "tool": tool,
            "returncode": proc.returncode,
            "snapshot": "\n".join(snippet)[:600],
            "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return {
            "device_id": device_id,
            "tool": tool,
            "returncode": -1,
            "snapshot": f"unavailable ({type(exc).__name__})",
            "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }


@dataclass
class DeviceLeaseReceipt:
    device_id: str
    cell_id: str
    purpose: str
    pid: int
    host: str
    acquired_utc: str
    released_utc: str
    duration_s: float
    telemetry_before: Dict[str, Any]
    telemetry_after: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AcceleratorBroker:
    """Exclusive cross-process lease broker for heterogeneous NPU/GPU accelerators."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.locks_dir = self.state_dir / "device_locks"
        self.receipts_path = self.state_dir / "broker_receipts.jsonl"
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    def _lock_dir(self, device_id: str) -> Path:
        safe = device_id.replace(":", "_").replace("/", "_")
        return self.locks_dir / f"lease_{safe}.lock"

    def _try_recover_stale(self, lock_dir: Path, stale_after_s: float) -> bool:
        owner_file = lock_dir / "owner.json"
        if not owner_file.exists():
            # Empty orphaned lock dir older than 5s
            try:
                if time.time() - lock_dir.stat().st_mtime > 5.0:
                    lock_dir.rmdir()
                    return True
            except OSError:
                return False
            return False
        try:
            meta = json.loads(owner_file.read_text(encoding="utf-8"))
            same_host = meta.get("host") == socket.gethostname()
            pid = int(meta.get("pid", -1))
            age = time.time() - float(meta.get("acquired_epoch", 0.0))
            if (same_host and not _pid_alive(pid)) or age > stale_after_s:
                owner_file.unlink(missing_ok=True)
                lock_dir.rmdir()
                return True
        except (OSError, ValueError, json.JSONDecodeError):
            return False
        return False

    @contextmanager
    def acquire(
        self,
        device_id: str,
        *,
        cell_id: str,
        purpose: str = "judge_or_bench",
        timeout_s: float = 60.0,
        poll_s: float = 0.2,
        stale_after_s: float = 7200.0,
        collect_telemetry: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """Acquire an exclusive lock on `device_id`, emit telemetry & broker receipt on release."""
        lock_dir = self._lock_dir(device_id)
        deadline = time.monotonic() + timeout_s
        acquired = False

        while True:
            try:
                os.mkdir(lock_dir)
                acquired = True
                break
            except FileExistsError:
                if self._try_recover_stale(lock_dir, stale_after_s):
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for exclusive lease on {device_id} ({lock_dir})")
                time.sleep(poll_s)

        t0 = time.monotonic()
        acq_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        owner = {
            "device_id": device_id,
            "cell_id": cell_id,
            "purpose": purpose,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "acquired_utc": acq_utc,
            "acquired_epoch": time.time(),
        }
        (lock_dir / "owner.json").write_text(json.dumps(owner, indent=2), encoding="utf-8")
        tele_before = probe_device_telemetry(device_id) if collect_telemetry else {}

        try:
            yield owner
        finally:
            tele_after = probe_device_telemetry(device_id) if collect_telemetry else {}
            rel_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            receipt = DeviceLeaseReceipt(
                device_id=device_id,
                cell_id=cell_id,
                purpose=purpose,
                pid=os.getpid(),
                host=socket.gethostname(),
                acquired_utc=acq_utc,
                released_utc=rel_utc,
                duration_s=round(time.monotonic() - t0, 4),
                telemetry_before=tele_before,
                telemetry_after=tele_after,
            )
            with self.receipts_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(receipt.to_dict(), ensure_ascii=False) + "\n")
            if acquired:
                (lock_dir / "owner.json").unlink(missing_ok=True)
                try:
                    lock_dir.rmdir()
                except OSError:
                    pass
