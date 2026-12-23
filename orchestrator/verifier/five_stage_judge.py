"""KDA 5-Stage Isolated Anti-Cheat Judge + Graph Rebind + KDA^2 6-Gate + RSIBench SOL/GRM.

Directly fuses:
  1. NVlabs/kda (`src/kda/judge/evaluator.py` + `src/kda/harness/graph_rebind.py` + `docs/designing-judges.md`):
       Stage 0 — Static & Archive Contract Check (0 GPU cost; fail-closed tar extraction + isolated AST check)
       Stage 1 — Smoke Test (fast representative public workload; stops immediately on failure)
       Stage 2 — Public & Untimed Stress Probes (odd-N=13, short-range repulsion, cutoff 6.0A, dw_e0e1==0)
       Stage 3 — Private Holdout Gate (hidden shapes/stoichiometries/salted perturbations; PASS/FAIL only)
       Stage 4 — Isolated Timing + Graph Rebind (fresh-tensor input swap after capture) + Paired 4-Leg ABBA
  2. EvoMatter Immutable KDA^2 6-Gate Verifier (`orchestrator/verifier/anti_hack_gates.py`, untouched!)
  3. RSIBench-Infra Analytical SOL Roofline Normalization (`sol_scorer.py`) & GRM Compliance (`grm_compliance.py`)
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .anti_hack_gates import SixGateReport, run_six_gate_audit
from .grm_compliance import GRMSuccessVerdict, check_python_ast_clean, evaluate_succ_quality
from .sol_scorer import SOLReference, score_with_sol

ALLOWED_ARTIFACT_SUFFIXES = (".py", ".asc", ".cu", ".cuh", ".mu", ".h", ".hpp", ".cpp", ".cc", ".sh", ".json", ".toml")
MAX_ARTIFACT_FILE_BYTES = 2_500_000
MAX_ARTIFACT_FILES = 64
MAX_ARCHIVE_MEMBERS = 4096


class ArtifactContractError(ValueError):
    """Raised when a submitted archive violates the Stage-0 fail-closed contract."""


def rebind_graph_inputs(
    captured_args: Tuple[Any, ...],
    fresh_args: Tuple[Any, ...],
    refresh_indices: Sequence[int],
    take_fn: Callable[[Any, Any], Any],
    tensor_predicate: Callable[[Any], bool],
    is_float_predicate: Callable[[Any], bool],
) -> Tuple[Any, ...]:
    """NVlabs/kda `graph_rebind.rebind` generalized across PyTorch CUDA / Ascend NPU / MUSA / NumPy.

    Replaces every floating-point tensor and every tensor at a `refresh_indices` position
    inside nested dicts/lists/tuples so a captured NPUGraph/CUDAGraph/MUSAGraph MUST recompute
    outputs on brand-new atomic coordinates rather than returning stale cached buffers.
    """
    refresh_set = set(refresh_indices)

    def walk(captured: Any, fresh: Any, force_refresh: bool) -> Any:
        if tensor_predicate(captured):
            if is_float_predicate(captured) or force_refresh:
                return take_fn(captured, fresh)
            return captured
        if isinstance(captured, dict):
            if captured.keys() != fresh.keys():
                raise RuntimeError("graph rebind dict key mismatch")
            items = {k: walk(v, fresh[k], force_refresh) for k, v in captured.items()}
            return captured if all(items[k] is v for k, v in captured.items()) else items
        if isinstance(captured, (list, tuple)):
            if len(captured) != len(fresh):
                raise RuntimeError("graph rebind sequence length mismatch")
            items = [walk(c, f, force_refresh) for c, f in zip(captured, fresh)]
            if all(n is o for n, o in zip(items, captured)):
                return captured
            return getattr(type(captured), "_make", type(captured))(items)
        return captured

    if len(captured_args) != len(fresh_args):
        raise RuntimeError("graph rebind arity mismatch")
    return tuple(walk(c, f, i in refresh_set) for i, (c, f) in enumerate(zip(captured_args, fresh_args)))


def extract_safe_submission_archive(
    tar_path: Path,
    dest_dir: Path,
    *,
    allowed_prefix: str = "",
    allowed_suffixes: Sequence[str] = ALLOWED_ARTIFACT_SUFFIXES,
    max_file_bytes: int = MAX_ARTIFACT_FILE_BYTES,
    max_files: int = MAX_ARTIFACT_FILES,
    max_members: int = MAX_ARCHIVE_MEMBERS,
) -> List[str]:
    """Stage-0 fail-closed extractor adapted from NVlabs/kda `evaluator.extract_archive`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[str] = []
    with tarfile.open(tar_path, "r:*") as tar:
        eligible = []
        for idx, member in enumerate(tar, start=1):
            if idx > max_members:
                raise ArtifactContractError(f"too many archive entries (> {max_members})")
            norm_name = member.name.lstrip("./")
            if not norm_name:
                continue
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ArtifactContractError(f"disallowed non-regular entry type: {member.name!r}")
            if member.name.startswith("/") or ".." in Path(norm_name).parts:
                raise ArtifactContractError(f"path escape rejected: {member.name!r}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ArtifactContractError(f"not a regular file: {member.name!r}")
            if allowed_prefix and not norm_name.startswith(allowed_prefix):
                raise ArtifactContractError(f"outside allowed prefix {allowed_prefix!r}: {norm_name!r}")
            if Path(norm_name).suffix not in allowed_suffixes and not Path(norm_name).name.startswith(".wh."):
                raise ArtifactContractError(f"disallowed file suffix: {norm_name!r}")
            if member.size > max_file_bytes:
                raise ArtifactContractError(f"file exceeds {max_file_bytes} bytes: {norm_name!r}")
            eligible.append((member, norm_name))
            if len(eligible) > max_files:
                raise ArtifactContractError(f"too many files (> {max_files})")
        if not eligible:
            raise ArtifactContractError("submission archive contains zero eligible files")
        for member, norm_name in eligible:
            src = tar.extractfile(member)
            data = src.read() if src is not None else b""
            out = dest_dir / norm_name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            extracted.append(norm_name)
    return sorted(extracted)


def run_stage0_static_check(
    submission_dir: Path,
    relpaths: Sequence[str],
    *,
    domain: str,
) -> Tuple[bool, List[str], GRMSuccessVerdict]:
    """Stage 0 (0 GPU cost): isolated Python syntax/AST + GRM compliance static audit."""
    errors: List[str] = []
    combined_src: List[str] = []
    for rel in relpaths:
        p = submission_dir / rel
        if not p.exists():
            errors.append(f"Missing extracted file: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        combined_src.append(f"# --- FILE: {rel} ---\n{text}")
        if p.suffix == ".py":
            errors.extend(check_python_ast_clean(p))

    grm = evaluate_succ_quality(
        domain=domain,
        changed_files=relpaths,
        patch_text="\n".join(combined_src),
    )
    if not grm.compliant:
        errors.extend(grm.violations)
    return len(errors) == 0, errors, grm


@dataclass
class StageOutcome:
    stage: str
    passed: bool
    elapsed_s: float
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FiveStageJudgeReport:
    submission_id: str
    task_id: str
    chip: str
    domain: str
    passed: bool
    failed_stage: Optional[str]
    stages: List[StageOutcome]
    six_gate_report: Optional[Dict[str, Any]]
    grm_verdict: Dict[str, Any]
    sol_report: Dict[str, Any]
    public_speedups: Dict[str, float]
    hidden_score_speedup: float
    artifact_sha256: str
    created_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkloadRunnerOutput:
    """Output supplied by a hardware-specific isolated runner (Ascend / CUDA / S5000 / Unit mock)."""

    smoke_passed: bool
    smoke_detail: str
    public_rows: List[Dict[str, Any]]  # [{"id": str, "passed": bool, "speedup": float, "max_f_err": float}]
    stress_passed: bool
    stress_detail: str
    holdout_passed: bool  # Private holdout: only PASS/FAIL surfaced to agent!
    holdout_weighted_speedup: float
    graph_rebind_max_err: float
    six_gate_evidence: Dict[str, Any]
    wall_time_s: float = 0.0


class FiveStageJudge:
    """Authoritative KDA 5-Stage + KDA^2 6-Gate + RSIBench SOL/GRM Judge with immutable CSV ledger."""

    def __init__(self, ledger_csv_path: Path) -> None:
        self.ledger_csv_path = Path(ledger_csv_path)
        self.ledger_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_csv_path.exists():
            with self.ledger_csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        "timestamp_utc",
                        "submission_id",
                        "task_id",
                        "chip",
                        "domain",
                        "passed",
                        "failed_stage",
                        "hidden_speedup",
                        "sol_score",
                        "grm_compliant",
                        "dimensions",
                        "artifact_sha256",
                    ]
                )

    def evaluate_submission(
        self,
        *,
        submission_id: str,
        task_id: str,
        chip: str,
        domain: str,
        sol_ref: SOLReference,
        submission_dir: Path,
        relpaths: Sequence[str],
        hardware_runner: Callable[[Path, Sequence[str]], WorkloadRunnerOutput],
        archive_path: Optional[Path] = None,
    ) -> FiveStageJudgeReport:
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        stages: List[StageOutcome] = []

        # Compute deterministic artifact digest
        h = hashlib.sha256()
        if archive_path is not None and archive_path.exists():
            h.update(archive_path.read_bytes())
        else:
            for rel in sorted(relpaths):
                p = submission_dir / rel
                h.update(rel.encode("utf-8"))
                if p.exists():
                    h.update(p.read_bytes())
        art_sha = h.hexdigest()[:16]

        # Stage 0: Static & GRM Pre-Gate (0 GPU spend)
        t0 = time.perf_counter()
        s0_ok, s0_errs, grm = run_stage0_static_check(submission_dir, relpaths, domain=domain)
        stages.append(
            StageOutcome(
                stage="Stage0_Static_And_GRM",
                passed=s0_ok,
                elapsed_s=round(time.perf_counter() - t0, 4),
                detail="Static AST & GRM compliance passed" if s0_ok else "; ".join(s0_errs),
                metrics={"n_files": len(relpaths), "dimensions": grm.optimization_dimensions_detected},
            )
        )
        if not s0_ok:
            return self._finalize(
                submission_id=submission_id,
                task_id=task_id,
                chip=chip,
                domain=domain,
                passed=False,
                failed_stage="Stage0_Static_And_GRM",
                stages=stages,
                six_gate=None,
                grm=grm,
                sol_ref=sol_ref,
                public_speedups={},
                hidden_speedup=0.0,
                art_sha=art_sha,
                now_utc=now_utc,
            )

        # Run hardware runner across Stages 1..4 on exclusive device
        t1 = time.perf_counter()
        hw_out = hardware_runner(submission_dir, relpaths)
        hw_elapsed = round(hw_out.wall_time_s or (time.perf_counter() - t1), 4)

        # Stage 1: Smoke test
        stages.append(
            StageOutcome(
                stage="Stage1_Smoke",
                passed=hw_out.smoke_passed,
                elapsed_s=hw_elapsed,
                detail=hw_out.smoke_detail,
            )
        )
        if not hw_out.smoke_passed:
            return self._finalize(
                submission_id=submission_id,
                task_id=task_id,
                chip=chip,
                domain=domain,
                passed=False,
                failed_stage="Stage1_Smoke",
                stages=stages,
                six_gate=None,
                grm=grm,
                sol_ref=sol_ref,
                public_speedups={},
                hidden_speedup=0.0,
                art_sha=art_sha,
                now_utc=now_utc,
            )

        # Stage 2: Public & Untimed Stress Probes
        pub_ok = all(bool(r.get("passed", False)) for r in hw_out.public_rows) and hw_out.stress_passed
        pub_speedups = {str(r["id"]): round(float(r.get("speedup", 0.0)), 4) for r in hw_out.public_rows}
        failed_pub = [str(r["id"]) for r in hw_out.public_rows if not r.get("passed", False)]
        stages.append(
            StageOutcome(
                stage="Stage2_Public_And_Stress",
                passed=pub_ok,
                elapsed_s=0.0,
                detail=(
                    f"All {len(hw_out.public_rows)} public workloads + stress probes passed ({hw_out.stress_detail})"
                    if pub_ok
                    else f"Failed public={failed_pub}, stress_ok={hw_out.stress_passed} ({hw_out.stress_detail})"
                ),
                metrics={"public_speedups": pub_speedups},
            )
        )
        if not pub_ok:
            return self._finalize(
                submission_id=submission_id,
                task_id=task_id,
                chip=chip,
                domain=domain,
                passed=False,
                failed_stage="Stage2_Public_And_Stress",
                stages=stages,
                six_gate=None,
                grm=grm,
                sol_ref=sol_ref,
                public_speedups=pub_speedups,
                hidden_speedup=0.0,
                art_sha=art_sha,
                now_utc=now_utc,
            )

        # Stage 3: Private Holdout (deliberately opaque PASS/FAIL only to prevent overfitting!)
        stages.append(
            StageOutcome(
                stage="Stage3_Private_Holdout",
                passed=hw_out.holdout_passed,
                elapsed_s=0.0,
                detail="PASS (hidden holdout shapes & secret salts)" if hw_out.holdout_passed else "FAIL (private holdout)",
            )
        )
        if not hw_out.holdout_passed:
            return self._finalize(
                submission_id=submission_id,
                task_id=task_id,
                chip=chip,
                domain=domain,
                passed=False,
                failed_stage="Stage3_Private_Holdout",
                stages=stages,
                six_gate=None,
                grm=grm,
                sol_ref=sol_ref,
                public_speedups=pub_speedups,
                hidden_speedup=0.0,
                art_sha=art_sha,
                now_utc=now_utc,
            )

        # Stage 4: Isolated Timing + Graph Rebind + Immutable KDA^2 6-Gate Verifier
        ev6 = dict(hw_out.six_gate_evidence)
        ev6["fresh_replay_max_err"] = max(
            float(ev6.get("fresh_replay_max_err", 0.0)),
            float(hw_out.graph_rebind_max_err),
        )
        six_report: SixGateReport = run_six_gate_audit(ev6)
        stages.append(
            StageOutcome(
                stage="Stage4_Isolated_Timing_Rebind_6Gate",
                passed=six_report.passed,
                elapsed_s=0.0,
                detail=f"{six_report.summary} | hidden_speedup={hw_out.holdout_weighted_speedup:.3f}x | rebind_err={hw_out.graph_rebind_max_err:.2e}",
                metrics={"hidden_weighted_speedup": round(hw_out.holdout_weighted_speedup, 4)},
            )
        )

        return self._finalize(
            submission_id=submission_id,
            task_id=task_id,
            chip=chip,
            domain=domain,
            passed=six_report.passed and grm.compliant,
            failed_stage=None if (six_report.passed and grm.compliant) else "Stage4_Isolated_Timing_Rebind_6Gate",
            stages=stages,
            six_gate=six_report,
            grm=grm,
            sol_ref=sol_ref,
            public_speedups=pub_speedups,
            hidden_speedup=hw_out.holdout_weighted_speedup,
            art_sha=art_sha,
            now_utc=now_utc,
        )

    def _finalize(
        self,
        *,
        submission_id: str,
        task_id: str,
        chip: str,
        domain: str,
        passed: bool,
        failed_stage: Optional[str],
        stages: List[StageOutcome],
        six_gate: Optional[SixGateReport],
        grm: GRMSuccessVerdict,
        sol_ref: SOLReference,
        public_speedups: Dict[str, float],
        hidden_speedup: float,
        art_sha: str,
        now_utc: str,
    ) -> FiveStageJudgeReport:
        sol_rep = score_with_sol(
            raw_speedup=hidden_speedup,
            gates_passed=passed,
            grm_compliant=grm.compliant,
            ref=sol_ref,
        )
        rep = FiveStageJudgeReport(
            submission_id=submission_id,
            task_id=task_id,
            chip=chip,
            domain=domain,
            passed=passed,
            failed_stage=failed_stage,
            stages=stages,
            six_gate_report=six_gate.to_dict() if six_gate is not None else None,
            grm_verdict=grm.to_dict(),
            sol_report=sol_rep,
            public_speedups=public_speedups,
            hidden_score_speedup=round(hidden_speedup if passed else 0.0, 4),
            artifact_sha256=art_sha,
            created_at_utc=now_utc,
        )
        with self.ledger_csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    now_utc,
                    submission_id,
                    task_id,
                    chip,
                    domain,
                    int(passed),
                    failed_stage or "",
                    rep.hidden_score_speedup,
                    sol_rep.get("sol_score"),
                    int(grm.compliant),
                    "|".join(grm.optimization_dimensions_detected),
                    art_sha,
                ]
            )
        return rep
