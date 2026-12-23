"""Swarm A `flame_chase` (`hmz` Flow): Forked Tree Search + Alternating Dual-Model Chase + Review."""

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


IMMUTABLE_JUDGE_FENCE = Permission(
    preset="workspace-write",
    network=False,
    granular=(
        read_only("./src/evomatter/judge"),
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
    permission = IMMUTABLE_JUDGE_FENCE


class Reviewer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    first_chaser: Chaser
    second_chaser: Chaser
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, GitWorktreeEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class AccelNode(Env, ShellEnvMixin, FilesEnvMixin, GPUEnvMixin):
    gpu_count = 1


class ComputeFleet(EnvPool[AccelNode], GPUEnvPoolMixin):
    max_gpu_count = 4
    total_gpu_count = 8


class Pools(EnvPoolCollection):
    fleet: ComputeFleet | None = None


class FlameChaseParams(FlowParams):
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
    kb_path = repo_root / "knowledge" / "evokernel_kb_v1.json"
    if not kb_path.exists():
        kb_path = repo_root / "knowledge" / "s5000_kb_v0.json"
    if not kb_path.exists():
        return f"Target chip={chip}, domain={domain}. Follow KDA^2 6-Gate and GRM rules."
    try:
        entries = json.loads(kb_path.read_text(encoding="utf-8")).get("entries", [])
    except Exception:
        return f"Target chip={chip}, domain={domain}. Follow KDA^2 6-Gate and GRM rules."

    kills = [e for e in entries if e.get("transfer_tier") == "NEGATIVE_KILL"]
    opts = [e for e in entries if e.get("transfer_tier") != "NEGATIVE_KILL" and e.get("domain") in (domain, "both")][:4]
    lines = [
        f"[EvoMatter Swarm-A Memory | chip={chip} | domain={domain} | skill={CHIP_SKILL_MAP.get(chip, '')}]",
        "Immutable Boundary: NEVER modify src/evomatter/judge/ or tasks/; keep rcut=6.0 A; preserve dw_e0e1=0.0.",
        "Active Kill-Ledger Bans:",
    ]
    for k in kills[:5]:
        lines.append(f"  - {k.get('id')}: {k.get('title')}")
    for o in opts:
        lines.append(f"  + {o.get('id')}: {o.get('title')} ({o.get('transfer_tier')})")
    return "\n".join(lines)


def make_session_start_hook(kb_banner: str):
    async def _inject_kb(params: SessionStartHookParams) -> SessionStartHookResult:
        return SessionStartHookResult(context=kb_banner)

    return _inject_kb


def make_infra_stop_hook():
    async def _require_verification(params: StopHookParams) -> StopHookResult:
        said_low = (params.said or "").lower()
        has_parity = any(tok in said_low for tok in ("dw_e0e1", "max_f_err", "parity", "passed", "6-gate"))
        has_perf = any(tok in said_low for tok in ("ms/step", "speedup", "sol", "abba"))
        if (has_parity and has_perf) or params.again >= 2:
            return StopHookResult()
        return StopHookResult(
            block=True,
            reason=(
                "Verification gate: report (1) force/energy parity & dw_e0e1=0.0, and "
                "(2) 4-leg ABBA ms/step or SOL score (via `evomatter submit`) before stopping."
            ),
        )

    return _require_verification


@flow(agents=Agents, envs=Envs, pools=Pools, params=FlameChaseParams, resumable=True)
async def swarm_a_flame_chase(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    pools: Pools,
    params: FlameChaseParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    state = ctx.state
    assert state is not None
    workspace = envs["workspace"]
    first_chaser, second_chaser, reviewer = agents["first_chaser"], agents["second_chaser"], agents["reviewer"]

    kb_banner = load_kb_context_summary(Path.cwd(), params.chip, params.domain)
    start_hook = make_session_start_hook(kb_banner)
    stop_hook = make_infra_stop_hook()
    for ch in (first_chaser, second_chaser):
        ch.on_session_start(start_hook)
        ch.on_stop(stop_hook)

    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)

    # Phase 1: Shared-Prefix Scan + Parallel Tree Forking across isolated git worktrees
    fork_summaries: list[str] = list(state["fork_summaries"]) if "fork_summaries" in state else []
    if not fork_summaries:
        base = await first_chaser.spawn()
        await first_chaser.run(
            f"Profile `{params.target_task}` on `{params.chip}` (domain={params.domain}). Do NOT edit files yet.\n\n{task}",
            session=base,
            env=workspace,
            budget=turn_budget,
        )

        async def _run_fork(direction: str) -> str:
            branch = await first_chaser.fork(base)
            with await workspace.derive_worktree():
                try:
                    return await first_chaser.run(
                        f"Implement & benchmark one whitebox candidate along:\n{direction}\n"
                        "Package via `evomatter submit` and report parity (dw_e0e1=0.0) + ABBA ms/step & SOL.",
                        session=branch,
                        budget=turn_budget,
                    )
                except BudgetExceeded as exc:
                    if not exc.own:
                        raise
                    return f"BUDGET_CAPPED({direction})"

        fork_summaries = list(await asyncio.gather(*(_run_fork(d) for d in FORK_DIRECTIONS[: params.fork_width])))
        state["fork_summaries"] = fork_summaries

    # Phase 2: Alternating Dual-Model Flame-Chase (fresh session per round)
    chasers = (first_chaser, second_chaser)
    start_round = int(state["chase_round"]) if "chase_round" in state else 0
    round_logs: list[str] = list(state["round_logs"]) if "round_logs" in state else []
    consec_failures = 0

    for r_idx in range(start_round, params.chase_rounds):
        chaser = chasers[r_idx % len(chasers)]
        session = await chaser.spawn()
        try:
            reply = await chaser.run(
                f"Flame-Chase Round {r_idx + 1}/{params.chase_rounds} (`{params.target_task}` on `{params.chip}`).\n"
                f"Fork summaries:\n" + "\n---\n".join(fork_summaries) + "\n\n"
                f"Commit the best verified OCI layer via `evomatter submit` and run `{params.verify_command}`.",
                session=session,
                env=workspace,
                budget=turn_budget,
            )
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

    pool_verify_rc: int | None = None
    fleet = pools["fleet"]
    if fleet is not None:
        async with fleet.acquire(gpu_count=1) as node:
            pool_verify_rc, _, _ = await node.exec(params.verify_command)

    check_rc, check_out, _ = await workspace.exec(params.verify_command)
    verdict = await reviewer.run(
        f"Audit `{params.chip}` patch for `{params.target_task}` (local_rc={check_rc}, pool_rc={pool_verify_rc}):\n{check_out[-1500:]}",
        session=await reviewer.spawn(),
        env=workspace,
        output_schema=ReviewVerdict,
    )

    return {
        "flow": "swarm_a_flame_chase",
        "chip": params.chip,
        "domain": params.domain,
        "target_task": params.target_task,
        "forks_evaluated": len(fork_summaries),
        "rounds_completed": len(round_logs),
        "local_verify_rc": check_rc,
        "pool_verify_rc": pool_verify_rc,
        "reviewer_verdict": verdict.model_dump(),
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
