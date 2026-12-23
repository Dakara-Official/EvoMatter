"""EvoMatter Swarm A (`hmz` Flow): Cross-Chip AI Infra Acceleration RSI.

Unifies NVlabs/kda (`flame_chase`, `fork`, `derive_worktree`, cross-model review) and
RSIBench-Infra (`SOL` Roofline scoring, `GRM` compliance, OCI whitebox layers) on top of
Humanize (`hmz`) runtime primitives:
  - Physical Permission Fence locking `orchestrator/verifier/` and `tasks/` read-only
  - `on_session_start` Hook injecting EvoKernel KB + active `KILL-*` warnings + chip `SKILL.md`
  - `on_stop` Hook blocking incomplete turns missing parity / `dw_e0e1` / ABBA evidence
  - Prefix-sharing `agent.fork()` + `derive_worktree()` parallel D1..D5 exploration
  - Nested per-turn `Budget` time-boxing & `resumable=True` `ctx.state` persistence
  - Optional heterogeneous `EnvPool` (`Ascend 910` / `MTT S5000` / `NVIDIA CUDA`)
"""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    BudgetExceeded,
    Env,
    EnvCollection,
    EnvPool,
    EnvPoolCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    ForkAgentMixin,
    GitWorktreeEnvMixin,
    GPUEnvMixin,
    GPUEnvPoolMixin,
    HarnessError,
    LocalEnv,
    Permission,
    SessionStartHookParams,
    SessionStartHookResult,
    ShellEnvMixin,
    StopHookParams,
    StopHookResult,
    deny,
    flow,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field


IMMUTABLE_VERIFIER_FENCE = Permission(
    preset="workspace-write",
    network=False,
    granular=(
        read_only("./orchestrator/verifier"),
        read_only("./swarms/swarm_b_science/verifier"),
        read_only("./tasks"),
        deny("~/.ssh"),
    ),
)

CHIP_SKILL_MAP = {
    "ascend_910": "ascend910-hardware",
    "mtt_s5000": "s5000-mp31-hardware",
    "nvidia_cuda": "cuda-triton-hardware",
}

FORK_DIRECTIONS = (
    "D1/D2: Mathematical symmetry & zero-recapture static graph / half-edge reuse",
    "D4: On-chip SRAM/UB/LDS resident kernel fusion & zero-spill register tiling",
    "D3/D5: End-to-end MD neighbor-list / IO overlap or double-backward training fusion",
)


class Chaser(Agent, ForkAgentMixin):
    """Optimization worker locked out of verifier files and external network."""

    permission = IMMUTABLE_VERIFIER_FENCE


class Reviewer(Agent):
    """Independent cross-model auditor inspecting diffs and 5-Stage Judge receipts read-only."""

    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    first_chaser: Chaser
    second_chaser: Chaser
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    """Repository workspace supporting isolated git worktrees per search branch."""


class Envs(EnvCollection):
    workspace: Workspace


class AccelNode(Env, ShellEnvMixin, FilesEnvMixin, GPUEnvMixin):
    """Single accelerator slice acquired from a heterogeneous multi-chip EnvPool."""

    gpu_count = 1


class ComputeFleet(EnvPool[AccelNode], GPUEnvPoolMixin):
    """Bounded cross-chip accelerator pool (Ascend 910 / MTT S5000 / NVIDIA CUDA)."""

    max_gpu_count = 4
    total_gpu_count = 8


class Pools(EnvPoolCollection):
    fleet: ComputeFleet | None = None


class SwarmAParams(FlowParams):
    chip: Literal["ascend_910", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    domain: Literal["infer", "train"] = "infer"
    target_task: str = "ascend_infer_li6ps5cl_416"
    fork_width: int = Field(default=2, ge=1, le=3)
    chase_rounds: int = Field(default=2, ge=1, le=12)
    turn_seconds: float = Field(default=600.0, gt=0.0)
    verify_command: str = "python3 scripts/run_rsi_ablation_and_tests.py"


class ReviewVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["accept", "revise", "reject"]
    sol_verified: bool = False
    evidence: str = Field(min_length=1)
    next_action: str = ""


def load_kb_context_summary(repo_root: Path, chip: str, domain: str) -> str:
    """Load top EvoKernel OPT strategies and mandatory KILL warnings for hook injection."""
    kb_path = repo_root / "knowledge" / "evokernel_kb_v1.json"
    if not kb_path.exists():
        kb_path = repo_root / "knowledge" / "s5000_kb_v0.json"
    if not kb_path.exists():
        return f"Target chip={chip}, domain={domain}. Follow KDA^2 6-Gate and GRM rules."
    try:
        data = json.loads(kb_path.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
    except Exception:
        return f"Target chip={chip}, domain={domain}. Follow KDA^2 6-Gate and GRM rules."

    kills = [e for e in entries if e.get("transfer_tier") == "NEGATIVE_KILL"]
    opts = [e for e in entries if e.get("transfer_tier") != "NEGATIVE_KILL" and e.get("domain") in (domain, "both")][:4]
    lines = [
        f"[EvoMatter Swarm-A Memory Injection | chip={chip} | domain={domain} | skill={CHIP_SKILL_MAP.get(chip, '')}]",
        "Mandatory Anti-Hack Invariants: NEVER modify orchestrator/verifier/ or tasks/; keep rcut=6.0 A; preserve dw_e0e1=0.0.",
        "Active Kill-Ledger Bans:",
    ]
    for k in kills[:5]:
        lines.append(f"  - {k.get('id')}: {k.get('title')}")
    if opts:
        lines.append("Top Transferable Priors:")
        for o in opts:
            lines.append(f"  - {o.get('id')}: {o.get('title')} (tier={o.get('transfer_tier')})")
    return "\n".join(lines)


def make_session_start_hook(kb_banner: str):
    async def _inject_kb(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=kb_banner)

    return _inject_kb


def make_infra_stop_hook():
    """Block premature turn completion when parity/ABBA verification markers are missing."""

    async def _require_verification(params: StopHookParams) -> StopHookResult:
        said_low = (params.said or "").lower()
        has_parity = any(tok in said_low for tok in ("dw_e0e1", "max_f_err", "parity", "passed", "6-gate"))
        has_perf = any(tok in said_low for tok in ("ms/step", "speedup", "sol", "abba"))
        if (has_parity and has_perf) or params.again >= 2:
            return StopHookResult()
        return StopHookResult(
            block=True,
            reason=(
                "Before ending your turn, report concrete verification evidence: "
                "(1) force/energy parity & dw_e0e1=0.0 check, and (2) 4-leg ABBA ms/step or SOL score."
            ),
        )

    return _require_verification


@flow(agents=Agents, envs=Envs, pools=Pools, params=SwarmAParams, resumable=True)
async def swarm_a_infra(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    pools: Pools,
    params: SwarmAParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Run Swarm A cross-chip optimization sprint (Forked Tree Search -> Flame-Chase -> Cross-Model Review)."""
    state = ctx.state
    assert state is not None
    workspace = envs["workspace"]
    first_chaser = agents["first_chaser"]
    second_chaser = agents["second_chaser"]
    reviewer = agents["reviewer"]

    kb_banner = load_kb_context_summary(Path.cwd(), params.chip, params.domain)
    start_hook = make_session_start_hook(kb_banner)
    stop_hook = make_infra_stop_hook()

    for chaser in (first_chaser, second_chaser):
        chaser.on_session_start(start_hook)
        chaser.on_stop(stop_hook)

    turn_budget = Budget(
        duration=datetime.timedelta(seconds=params.turn_seconds),
        graceful=False,
    )

    # Phase 1: Shared-Prefix Scan + Parallel Tree Forking across isolated git worktrees
    fork_summaries: list[str] = list(state["fork_summaries"]) if "fork_summaries" in state else []
    if not fork_summaries:
        base = await first_chaser.spawn()
        scan_prompt = (
            f"Profile and inspect the DPA4C codebase for task `{params.target_task}` on `{params.chip}` "
            f"(domain={params.domain}). Do NOT edit files yet; list top SOL bottlenecks and invariants.\n\n{task}"
        )
        await first_chaser.run(scan_prompt, session=base, env=workspace, budget=turn_budget)

        directions = FORK_DIRECTIONS[: params.fork_width]

        async def _run_fork(direction: str) -> str:
            branch = await first_chaser.fork(base)
            with await workspace.derive_worktree():
                try:
                    return await first_chaser.run(
                        f"Implement and benchmark one clean, whitebox candidate along:\n{direction}\n"
                        "Report parity (max_f_err, dw_e0e1) and 4-leg ABBA ms/step + SOL score.",
                        session=branch,
                        budget=turn_budget,
                    )
                except BudgetExceeded as exc:
                    if not exc.own:
                        raise
                    return f"BUDGET_CAPPED({direction})"

        fork_summaries = list(await asyncio.gather(*(_run_fork(d) for d in directions)))
        state["fork_summaries"] = fork_summaries

    # Phase 2: Alternating Dual-Model Flame-Chase Refinement (fresh session each round)
    chasers = (first_chaser, second_chaser)
    start_round = int(state["chase_round"]) if "chase_round" in state else 0
    round_logs: list[str] = list(state["round_logs"]) if "round_logs" in state else []
    consec_failures = 0

    for r_idx in range(start_round, params.chase_rounds):
        chaser = chasers[r_idx % len(chasers)]
        session = await chaser.spawn()
        chase_prompt = (
            f"Flame-Chase Round {r_idx + 1}/{params.chase_rounds} for `{params.target_task}` on `{params.chip}`.\n"
            f"Forked scout summaries:\n" + "\n---\n".join(fork_summaries) + "\n\n"
            f"Synthesize the strongest verified patch, run `{params.verify_command}`, and report parity + ABBA SOL."
        )
        try:
            reply = await chaser.run(chase_prompt, session=session, env=workspace, budget=turn_budget)
            round_logs.append(reply)
            consec_failures = 0
        except BudgetExceeded as exc:
            if not exc.own:
                raise
            round_logs.append(f"ROUND_{r_idx + 1}_TURN_BUDGET_REACHED")
        except HarnessError:
            consec_failures += 1
            round_logs.append(f"ROUND_{r_idx + 1}_HARNESS_FAILOVER")
            if consec_failures >= 3:
                raise
        state["chase_round"] = r_idx + 1
        state["round_logs"] = round_logs

    # Optional Phase 2b: Remote Accelerator Pool Verification when EnvPool is attached
    pool_verify_rc: int | None = None
    fleet = pools["fleet"]
    if fleet is not None:
        async with fleet.acquire(gpu_count=1) as node:
            rc, _out, _err = await node.exec(params.verify_command)
            pool_verify_rc = rc

    # Deterministic local workspace check
    check_rc, check_out, _check_err = await workspace.exec(params.verify_command)

    # Phase 3: Independent Read-Only Cross-Model Review
    rev_session = await reviewer.spawn()
    verdict = await reviewer.run(
        (
            f"Audit the final Swarm-A `{params.chip}` patch for `{params.target_task}`.\n"
            f"Local verification exit_code={check_rc}, pool_exit_code={pool_verify_rc}.\n"
            f"Verification stdout tail:\n{check_out[-1500:]}\n"
            "Verify zero verifier tampering, dw_e0e1=0.0, holdout parity, and SOL improvement."
        ),
        session=rev_session,
        env=workspace,
        output_schema=ReviewVerdict,
    )

    return {
        "flow": "swarm_a_infra",
        "chip": params.chip,
        "domain": params.domain,
        "target_task": params.target_task,
        "forks_evaluated": len(fork_summaries),
        "rounds_completed": len(round_logs),
        "local_verify_rc": check_rc,
        "pool_verify_rc": pool_verify_rc,
        "reviewer_verdict": verdict.model_dump(),
        "usage": {
            "cost_usd": ctx.usage.cost,
            "output_tokens": ctx.usage.output_tokens,
        },
    }
