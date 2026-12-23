"""Swarm A EDA `kernel_to_engine` (`hmz` Flow): Intake -> Clean-Room OCI Pilot -> Compare."""

from __future__ import annotations

from typing import Any, Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    EnvCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    LocalEnv,
    Permission,
    ShellEnvMixin,
    deny,
    flow,
    read_only,
)
from pydantic import BaseModel, ConfigDict, Field


class Integrator(Agent):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./src/evomatter/judge"), deny("~/.ssh")),
    )


class Reviewer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    engineer: Integrator
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class K2EParams(FlowParams):
    submission_id: str = "sub-latest"
    layer_relpath: str = "submission/submit_layer.tar.gz"
    through: Literal["intake", "pilot", "compare"] = "compare"
    repairs: int = Field(default=1, ge=0, le=3)


class K2EVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["pass", "fix", "blocked"]
    evidence: str = Field(min_length=1)
    action: str = ""
    next_steps: list[str] = Field(default_factory=list)


STAGES = ("intake", "pilot", "compare")
PROMPTS = {
    "intake": "INTAKE (static, 0 GPU): Verify OCI whitebox layer digest, judge CSV ledger row, ABI & fallback rules.",
    "pilot": "PILOT (clean room): Apply OCI layer to a clean base tree, verify live dispatch hits, graph rebind, and fallback safety.",
    "compare": "COMPARE: Benchmark clean-room candidate vs stock baseline end-to-end (4-leg ABBA, NVE drift, Retention R) and draft REPORT.md.",
}


@flow(agents=Agents, envs=Envs, params=K2EParams, resumable=True)
async def swarm_a_kernel_to_engine(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: K2EParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Execute KDA k2e release gate; only writes NEXT_STEPS.md after independent approval."""
    engineer, reviewer, workspace = agents["engineer"], agents["reviewer"], envs["workspace"]
    stop_idx = STAGES.index(params.through)
    eng_sess = await engineer.spawn()

    receipts: dict[str, Any] = {}
    last_next_steps: list[str] = []
    for stage in STAGES[: stop_idx + 1]:
        prompt = f"{PROMPTS[stage]}\nSubmission: `{params.submission_id}` ({params.layer_relpath})\n\n{task}"
        for attempt in range(params.repairs + 1):
            body = await engineer.run(prompt, session=eng_sess, env=workspace)
            rev = await reviewer.run(
                f"Audit k2e `{stage}` for `{params.submission_id}`:\n{body}",
                session=await reviewer.spawn(),
                env=workspace,
                output_schema=K2EVerdict,
            )
            if rev.decision == "pass":
                receipts[stage] = rev.model_dump()
                if stage == "compare":
                    await workspace.write(".runs/k2e/REPORT.md", body.encode("utf-8"))
                    last_next_steps = list(rev.next_steps)
                break
            if rev.decision == "blocked" or attempt == params.repairs:
                return {"flow": "swarm_a_kernel_to_engine", "decision": "reject", "failed_stage": stage, "receipts": receipts}
            prompt = f"Reviewer requested k2e `{stage}` fix: {rev.action}"

    # Flow alone writes NEXT_STEPS.md strictly after reviewer approval (NVlabs/kda rule!)
    if "compare" in receipts:
        ns_md = "# NEXT STEPS (Approved by K2E Release Gate)\n\n" + "\n".join(
            f"- {item}" for item in (last_next_steps or ["Promote layer to DecoupledEngineRegistry."])
        )
        await workspace.write(".runs/k2e/NEXT_STEPS.md", ns_md.encode("utf-8"))

    return {"flow": "swarm_a_kernel_to_engine", "decision": "accept", "submission_id": params.submission_id, "receipts": receipts}
