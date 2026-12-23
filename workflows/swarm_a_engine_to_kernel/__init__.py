"""Swarm A EDA `engine_to_kernel` (`hmz` Flow): Pilot -> Scan -> Batch + Cross-Model SHA-256 Review."""

from __future__ import annotations

import hashlib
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


class Engineer(Agent):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./src/evomatter/judge"), deny("~/.ssh")),
    )


class Reviewer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    engineer: Engineer
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class E2KParams(FlowParams):
    target_chip: Literal["ascend_910", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    through: Literal["pilot", "scan", "batch"] = "batch"
    repairs: int = Field(default=1, ge=0, le=3)


class StageVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["pass", "fix", "blocked"]
    evidence: str = Field(min_length=1)
    action: str = ""


STAGE_ORDER = ("pilot", "scan", "batch")
STAGE_PROMPTS = {
    "pilot": "PILOT: Run stock baseline trace on target chip, verify 4-leg ABBA denominator, and record launch counts in PILOT.md.",
    "scan": "SCAN: Run `evomatter sol --chip {chip}` to rank bottlenecks by analytical SOL headroom across D1..D5 and write SCAN.md.",
    "batch": "BATCH: Freeze task.toml + TASK.md + stress probes + private holdout spec without revealing holdout inputs to cells; write BATCH.md.",
}


@flow(agents=Agents, envs=Envs, params=E2KParams, resumable=True)
async def swarm_a_engine_to_kernel(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: E2KParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Execute KDA EDA Pilot -> Scan -> Batch with independent SHA-256 stage review."""
    state = ctx.state
    assert state is not None
    engineer, reviewer, workspace = agents["engineer"], agents["reviewer"], envs["workspace"]
    stop_idx = STAGE_ORDER.index(params.through)
    eng_session = await engineer.spawn()

    approved: dict[str, dict[str, Any]] = dict(state["approved"]) if "approved" in state else {}
    for stage in STAGE_ORDER[: stop_idx + 1]:
        if stage in approved:
            continue
        prompt = f"{STAGE_PROMPTS[stage].format(chip=params.target_chip)}\n\nAssignment:\n{task}"
        verdict: StageVerdict | None = None
        note_text = ""
        for attempt in range(params.repairs + 1):
            note_text = await engineer.run(prompt, session=eng_session, env=workspace)
            note_file = f".runs/e2k/{stage.upper()}.md"
            await workspace.write(note_file, note_text.encode("utf-8"))
            sha = hashlib.sha256(note_text.encode("utf-8")).hexdigest()[:16]

            rev_session = await reviewer.spawn()
            verdict = await reviewer.run(
                f"Review `{note_file}` (sha256={sha}) for `{params.target_chip}`:\n{note_text}",
                session=rev_session,
                env=workspace,
                output_schema=StageVerdict,
            )
            if verdict.decision == "pass":
                approved[stage] = {"file": note_file, "sha256": sha, "verdict": verdict.model_dump()}
                state["approved"] = approved
                break
            if verdict.decision == "blocked" or attempt == params.repairs:
                return {"flow": "swarm_a_engine_to_kernel", "status": verdict.decision, "failed_stage": stage, "approved": approved}
            prompt = f"Reviewer requested fix on {stage}: {verdict.action}\nEvidence: {verdict.evidence}"

    return {"flow": "swarm_a_engine_to_kernel", "status": "approved", "chip": params.target_chip, "approved": approved}
