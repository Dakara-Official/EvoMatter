"""Swarm A `whole_engine_diagnosis` (`hmz` Flow): Profile -> D1–D5 SOL/Roofline Scan -> Contract Freeze."""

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
        granular=(read_only("./src/evomatter/judge"), read_only("./tasks"), deny("~/.ssh")),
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


class DiagnosisParams(FlowParams):
    target_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    domain: Literal["infer", "infer_batch", "train"] = "infer"
    through: Literal["profile", "scan", "freeze"] = "freeze"
    repairs: int = Field(default=1, ge=0, le=3)


class StageVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["pass", "fix", "blocked"]
    evidence: str = Field(min_length=1)
    action: str = ""


STAGE_ORDER = ("profile", "scan", "freeze")
STAGE_PROMPTS = {
    "profile": (
        "PROFILE (whole-engine MLIP flamegraph): Capture end-to-end baseline flamegraph & kernel launch breakdown "
        "on `{chip}` (domain={domain}: analytic forces, neighbor list, batched MD, and fused training DAG), "
        "verify 4-leg ABBA denominator, and record launch/memory floor in PROFILE.md."
    ),
    "scan": (
        "SCAN (D1–D5 SOL roofline): Run `evomatter sol --chip {chip}` to rank whole-engine bottlenecks by "
        "analytical SOL headroom across D1–D5 (D1 analytic forces/symmetry, D2 supergraph/runtime scheduling, "
        "D3 batched MD pipeline, D4 SRAM/register kernel fusion, D5 FP32 conservation & native training) and write SCAN.md."
    ),
    "freeze": (
        "FREEZE (task contract): Lock `task.toml` + `TASK.md` + stress probes + private holdout spec for the "
        "highest-headroom whole-engine D1–D5 target without revealing holdout inputs to cells; write FREEZE.md."
    ),
}


@flow(agents=Agents, envs=Envs, params=DiagnosisParams, resumable=True)
async def swarm_a_whole_engine_diagnosis(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: DiagnosisParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Execute MLIP whole-engine diagnosis (Profile -> D1–D5 SOL Scan -> Freeze) with SHA-256 cross-model review."""
    state = ctx.state
    assert state is not None
    engineer, reviewer, workspace = agents["engineer"], agents["reviewer"], envs["workspace"]
    stop_idx = STAGE_ORDER.index(params.through)
    eng_session = await engineer.spawn()

    approved: dict[str, dict[str, Any]] = dict(state["approved"]) if "approved" in state else {}
    for stage in STAGE_ORDER[: stop_idx + 1]:
        if stage in approved:
            continue
        prompt = f"{STAGE_PROMPTS[stage].format(chip=params.target_chip, domain=params.domain)}\n\nAssignment:\n{task}"
        verdict: StageVerdict | None = None
        note_text = ""
        for attempt in range(params.repairs + 1):
            note_text = await engineer.run(prompt, session=eng_session, env=workspace)
            note_file = f".runs/whole_engine_diagnosis/{stage.upper()}.md"
            await workspace.write(note_file, note_text.encode("utf-8"))
            sha = hashlib.sha256(note_text.encode("utf-8")).hexdigest()[:16]

            rev_session = await reviewer.spawn()
            verdict = await reviewer.run(
                f"Review whole-engine diagnosis `{note_file}` (sha256={sha}) for `{params.target_chip}` ({params.domain}):\n{note_text}",
                session=rev_session,
                env=workspace,
                output_schema=StageVerdict,
            )
            if verdict.decision == "pass":
                approved[stage] = {"file": note_file, "sha256": sha, "verdict": verdict.model_dump()}
                state["approved"] = approved
                break
            if verdict.decision == "blocked" or attempt == params.repairs:
                return {
                    "flow": "swarm_a_whole_engine_diagnosis",
                    "status": verdict.decision,
                    "failed_stage": stage,
                    "chip": params.target_chip,
                    "domain": params.domain,
                    "approved": approved,
                }
            prompt = f"Reviewer requested fix on diagnosis stage `{stage}`: {verdict.action}\nEvidence: {verdict.evidence}"

    return {
        "flow": "swarm_a_whole_engine_diagnosis",
        "status": "approved",
        "chip": params.target_chip,
        "domain": params.domain,
        "approved": approved,
    }
