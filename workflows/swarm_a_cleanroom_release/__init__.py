"""Swarm A `cleanroom_release` (`hmz` Flow): OCI Intake -> Clean-Room Certification -> Registry Promotion."""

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
        granular=(read_only("./src/evomatter/judge"), read_only("./tasks"), deny("~/.ssh")),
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


class CleanRoomReleaseParams(FlowParams):
    submission_id: str = "sub-latest"
    layer_relpath: str = "submission/submit_layer.tar.gz"
    target_chip: Literal["ascend_910", "ascend_910b4", "mtt_s5000", "nvidia_cuda"] = "nvidia_cuda"
    through: Literal["intake", "certify", "promote"] = "promote"
    repairs: int = Field(default=1, ge=0, le=3)


class ReleaseVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["pass", "fix", "blocked"]
    evidence: str = Field(min_length=1)
    action: str = ""
    registry_engine_id: str = ""
    next_steps: list[str] = Field(default_factory=list)


STAGES = ("intake", "certify", "promote")
PROMPTS = {
    "intake": (
        "INTAKE (Deliver-Before-Optimize static audit, 0 GPU): Verify OCI whitebox layer SHA-256 digest, "
        "Stage-0 AST/GRM compliance, immutable judge CSV ledger row, and standalone ABI/fallback contract."
    ),
    "certify": (
        "CERTIFY (OCI clean room): Apply whitebox layer to a clean base tree, compile/load standalone engine, "
        "and verify 6-Gate parity (dF/dE, dw_e0e1=0.0, graph rebind), 1,000-step NVE energy conservation "
        "(< 1e-3 eV/atom/ps), and weight-agnostic speedup retention R ≈ 1.00."
    ),
    "promote": (
        "PROMOTE (DecoupledEngineRegistry): Benchmark clean-room candidate vs stock baseline end-to-end "
        "(4-leg ABBA + analytical SOL score), certify active registry contract for `DecoupledEngineRegistry`, "
        "and draft REPORT.md."
    ),
}


@flow(agents=Agents, envs=Envs, params=CleanRoomReleaseParams, resumable=True)
async def swarm_a_cleanroom_release(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: CleanRoomReleaseParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Execute RSIBench-Infra Deliver-Before-Optimize clean-room release; writes NEXT_STEPS.md strictly post-approval."""
    engineer, reviewer, workspace = agents["engineer"], agents["reviewer"], envs["workspace"]
    stop_idx = STAGES.index(params.through)
    eng_sess = await engineer.spawn()

    receipts: dict[str, Any] = {}
    last_next_steps: list[str] = []
    promoted_engine_id = ""
    for stage in STAGES[: stop_idx + 1]:
        prompt = (
            f"{PROMPTS[stage]}\nSubmission: `{params.submission_id}` "
            f"(chip={params.target_chip}, layer={params.layer_relpath})\n\n{task}"
        )
        for attempt in range(params.repairs + 1):
            body = await engineer.run(prompt, session=eng_sess, env=workspace)
            rev = await reviewer.run(
                f"Audit clean-room release `{stage}` for `{params.submission_id}` ({params.target_chip}):\n{body}",
                session=await reviewer.spawn(),
                env=workspace,
                output_schema=ReleaseVerdict,
            )
            if rev.decision == "pass":
                receipts[stage] = rev.model_dump()
                if stage == "promote":
                    await workspace.write(".runs/cleanroom_release/REPORT.md", body.encode("utf-8"))
                    last_next_steps = list(rev.next_steps)
                    promoted_engine_id = rev.registry_engine_id
                break
            if rev.decision == "blocked" or attempt == params.repairs:
                return {
                    "flow": "swarm_a_cleanroom_release",
                    "decision": "reject",
                    "failed_stage": stage,
                    "submission_id": params.submission_id,
                    "receipts": receipts,
                }
            prompt = f"Reviewer requested clean-room release `{stage}` fix: {rev.action}"

    # Flow alone writes NEXT_STEPS.md strictly after independent reviewer approval
    if "promote" in receipts:
        ns_md = "# NEXT STEPS (Approved by Clean-Room Release Gate)\n\n" + "\n".join(
            f"- {item}" for item in (last_next_steps or ["Register active engine artifact in DecoupledEngineRegistry."])
        )
        await workspace.write(".runs/cleanroom_release/NEXT_STEPS.md", ns_md.encode("utf-8"))

    return {
        "flow": "swarm_a_cleanroom_release",
        "decision": "accept",
        "submission_id": params.submission_id,
        "target_chip": params.target_chip,
        "promoted_engine_id": promoted_engine_id,
        "receipts": receipts,
    }
