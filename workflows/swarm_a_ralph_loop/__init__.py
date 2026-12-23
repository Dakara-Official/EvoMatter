"""Swarm A `ralph_loop` (`hmz` Flow): Offline Fresh-Session Single-Nous Deep Kernel Sprint."""

from __future__ import annotations

import datetime
from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    BudgetExceeded,
    EnvCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    HarnessError,
    LocalEnv,
    Permission,
    ShellEnvMixin,
    StopHookParams,
    StopHookResult,
    deny,
    flow,
    read_only,
)
from pydantic import Field


class RalphWorker(Agent):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./src/evomatter/judge"), read_only("./tasks"), deny("~/.ssh")),
    )


class Agents(AgentCollection):
    agent: RalphWorker


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class RalphParams(FlowParams):
    chip: Literal["ascend_910", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    rounds: int = Field(default=3, ge=1, le=50)
    turn_seconds: float = Field(default=600.0, gt=0.0)


@flow(agents=Agents, envs=Envs, params=RalphParams, resumable=True)
async def swarm_a_ralph_loop(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: RalphParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Fresh-session offline Ralph loop (NVlabs/kda `ralph_loop_offline`)."""
    state = ctx.state
    assert state is not None
    worker, workspace = agents["agent"], envs["workspace"]

    async def _stop_gate(p: StopHookParams) -> StopHookResult:
        low = (p.said or "").lower()
        if ("parity" in low and ("ms/step" in low or "sol" in low)) or p.again >= 2:
            return StopHookResult()
        return StopHookResult(block=True, reason="Report parity and ABBA ms/step or SOL score before finishing.")

    worker.on_stop(_stop_gate)
    turn_budget = Budget(duration=datetime.timedelta(seconds=params.turn_seconds), graceful=False)

    start_r = int(state["round"]) if "round" in state else 0
    replies: list[str] = list(state["replies"]) if "replies" in state else []
    fails = 0
    for r in range(start_r, params.rounds):
        session = await worker.spawn()
        try:
            said = await worker.run(
                f"[Ralph Round {r + 1}/{params.rounds} | chip={params.chip}]\n{task}",
                session=session,
                env=workspace,
                budget=turn_budget,
            )
            replies.append(said)
            fails = 0
        except BudgetExceeded as exc:
            if not exc.own:
                raise
            replies.append(f"ROUND_{r + 1}_BUDGET_CAPPED")
        except HarnessError:
            fails += 1
            if fails >= 3:
                raise
        state["round"] = r + 1
        state["replies"] = replies

    return {
        "flow": "swarm_a_ralph_loop",
        "chip": params.chip,
        "rounds_completed": len(replies),
        "usage": {"cost_usd": ctx.usage.cost, "output_tokens": ctx.usage.output_tokens},
    }
