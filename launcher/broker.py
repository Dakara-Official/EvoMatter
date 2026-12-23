"""KDA-Grade Multi-Chip Accelerator Broker Entrypoint (`launcher/broker.py`).

Manages exclusive per-device leases and status probes across heterogeneous nodes:
  - Huawei Ascend 910 (`npu:0`, `npu:1`) via `npu-smi`
  - NVIDIA CUDA (`cuda:0..N`) via `nvidia-smi`
  - Moore Threads MTT S5000 (`musa:0..3`) via `mthreads-gmi`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evomatter.backends.broker import AcceleratorBroker, probe_device_telemetry


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True, help="Staged cell directory")
    ap.add_argument("--device", default="npu:0", help="Accelerator device ID")
    ap.add_argument("--probe-only", action="store_true", help="Print device telemetry and exit")
    args = ap.parse_args(argv)

    if args.probe_only:
        print(json.dumps(probe_device_telemetry(args.device), indent=2))
        return 0

    broker = AcceleratorBroker(args.cell / ".runs" / "broker")
    with broker.acquire(args.device, cell_id=args.cell.name, purpose="broker_healthcheck") as owner:
        print(json.dumps({"broker_ready": True, "owner": owner, "receipts": str(broker.receipts_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
