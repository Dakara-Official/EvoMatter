"""Unified EvoMatter v3.0 Verification Report Runner (16 Suites -> evidence/test_suite_report.json).

Executes the unified `tests/` suites (`test_core_platform.py` + `test_hmz_flows.py`) and
writes the structured JSON receipt consumed by the live Web integrity audit (`web/server.mjs`).
For standard interactive test runs, invoke `pytest` directly (`uv run --group dev pytest -v`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tests.test_core_platform import run_core_platform_tests
from tests.test_hmz_flows import run_all_hmz_tests


def main() -> None:
    results = [*run_core_platform_tests(), *run_all_hmz_tests()]
    report = {"all_passed": all(r["passed"] for r in results), "tests": results}
    out_p = REPO_ROOT / "evidence" / "test_suite_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert report["all_passed"]


if __name__ == "__main__":
    main()
