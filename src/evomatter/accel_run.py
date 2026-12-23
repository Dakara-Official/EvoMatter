"""Cross-Chip Exclusive Accelerator Runner (`accel-run`, generalizing NVlabs/kda `gpu-run`).

Acquires an exclusive per-device lease via `AcceleratorBroker` (`npu:0`, `cuda:0`, `musa:0`,
or `cpu_mock:0`), records before/after hardware telemetry & lease receipts, and runs the
requested benchmark/verification command cleanly.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from evomatter.backends.broker import AcceleratorBroker


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="accel-run", description="Run a command under an exclusive multi-chip device lease.")
    ap.add_argument("--device", default="npu:0", help="Target device (e.g. npu:0, cuda:0, musa:0, cpu_mock:0)")
    ap.add_argument("--cell-id", default="local-cell", help="Owning cell identifier")
    ap.add_argument("--purpose", default="bench_or_judge", help="Lease purpose recorded in broker_receipts.jsonl")
    ap.add_argument("--broker-dir", type=Path, default=Path(".runs/broker"), help="Broker lock/receipt directory")
    ap.add_argument("--timeout", type=float, default=600.0, help="Command timeout in seconds")
    ap.add_argument("--no-telemetry", action="store_true", help="Skip npu-smi/nvidia-smi telemetry probe")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with `--`)")
    args = ap.parse_args(argv)

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide a command after `--`, e.g. accel-run --device npu:0 -- python3 bench.py")

    broker = AcceleratorBroker(args.broker_dir)
    with broker.acquire(
        args.device,
        cell_id=args.cell_id,
        purpose=args.purpose,
        collect_telemetry=not args.no_telemetry,
    ):
        proc = subprocess.run(cmd, timeout=args.timeout)
        return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
