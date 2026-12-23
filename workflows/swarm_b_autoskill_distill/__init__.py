"""Swarm B `autoskill_distill` (`hmz` Flow): Observation Graph -> Verified `SKILL.md` Distillation."""

from __future__ import annotations

from typing import Any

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


class Distiller(Agent):
    permission = Permission(
        preset="workspace-write",
        network=False,
        granular=(read_only("./engines"), read_only("./src/evomatter/judge"), deny("~/.ssh")),
    )


class Reviewer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    distiller: Distiller
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class DistillParams(FlowParams):
    memory_dir: str = "knowledge/science_memory"
    skills_root: str = "skills"


class SkillAuditVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    approved: bool
    skills_checked: list[str] = Field(default_factory=list)
    kill_guards_present: bool = True
    notes: str = Field(min_length=1)


@flow(agents=Agents, envs=Envs, params=DistillParams, resumable=True)
async def swarm_b_autoskill_distill(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: DistillParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Run deterministic `evomatter distill-skills`, refine SKILL.md protocols, and audit kill guards."""
    distiller, reviewer, workspace = agents["distiller"], agents["reviewer"], envs["workspace"]
    rc, out, _ = await workspace.exec(
        f"evomatter distill-skills --memory-dir {params.memory_dir} --skills-root {params.skills_root}"
    )
    summary = await distiller.run(
        f"Review distilled AutoSkills (rc={rc}):\n{out[-1200:]}\nEnsure every SKILL.md preserves kill_guards.\n\n{task}",
        session=await distiller.spawn(),
        env=workspace,
    )
    verdict = await reviewer.run(
        f"Audit distilled AutoSkills for scientific completeness and mandatory kill_guards:\n{summary}",
        session=await reviewer.spawn(),
        env=workspace,
        output_schema=SkillAuditVerdict,
    )
    return {
        "flow": "swarm_b_autoskill_distill",
        "distill_rc": rc,
        "audit": verdict.model_dump(),
    }
