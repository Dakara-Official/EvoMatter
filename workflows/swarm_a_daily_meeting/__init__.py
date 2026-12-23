"""Swarm A `daily_meeting` (`hmz` Flow): Parallel Dual-Model Ideators -> Kill-Ledger Veto -> Cell Briefs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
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
    flow,
)
from pydantic import BaseModel, ConfigDict, Field


class Ideator(Agent):
    permission = Permission(preset="read-only", network=False)


class Synthesizer(Agent):
    permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    ideator_a: Ideator
    ideator_b: Ideator
    synthesizer: Synthesizer


class Workspace(LocalEnv, FilesEnvMixin):
    pass


class Envs(EnvCollection):
    workspace: Workspace


class MeetingParams(FlowParams):
    target_chip: Literal["ascend_910", "mtt_s5000", "nvidia_cuda"] = "ascend_910"
    max_cells: int = Field(default=3, ge=1, le=8)


class ProposedIdea(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    idea_id: str
    title: str
    dimension: str
    expected_sol_gain: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    risk: float = Field(ge=0.0, le=1.0)
    referenced_kb_ids: list[str] = Field(default_factory=list)
    first_check: str


class IdeaBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ideas: list[ProposedIdea] = Field(default_factory=list)


def load_active_kill_ids(repo_root: Path) -> set[str]:
    for name in ("evokernel_kb_v1.json", "s5000_kb_v0.json"):
        p = repo_root / "knowledge" / name
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return {e["id"] for e in data.get("entries", []) if e.get("transfer_tier") == "NEGATIVE_KILL"}
            except Exception:
                return set()
    return set()


@flow(agents=Agents, envs=Envs, params=MeetingParams, resumable=True)
async def swarm_a_daily_meeting(
    task: str,
    *,
    agents: Agents,
    envs: Envs,
    params: MeetingParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Run parallel cross-model brainstorm, filter KILL-* collisions, and rank top Cell briefs."""
    workspace = envs["workspace"]
    prompt = (
        f"Propose orthogonal D1..D5 optimization ideas for `{params.target_chip}` grounded in analytical SOL headroom. "
        f"Avoid all active KILL-* patterns.\n\nFocus:\n{task}"
    )

    s_a, s_b = await asyncio.gather(agents["ideator_a"].spawn(), agents["ideator_b"].spawn())
    batch_a, batch_b = await asyncio.gather(
        agents["ideator_a"].run(prompt, session=s_a, env=workspace, output_schema=IdeaBatch),
        agents["ideator_b"].run(prompt, session=s_b, env=workspace, output_schema=IdeaBatch),
    )

    kill_ids = load_active_kill_ids(Path.cwd())
    all_ideas = [*batch_a.ideas, *batch_b.ideas]
    vetoed: list[dict[str, Any]] = []
    surviving: list[tuple[float, ProposedIdea]] = []
    for idea in all_ideas:
        hit_kills = [k for k in idea.referenced_kb_ids if k in kill_ids or k.startswith("KILL-")]
        if hit_kills:
            vetoed.append({"idea_id": idea.idea_id, "title": idea.title, "kill_hits": hit_kills})
            continue
        score = round(idea.expected_sol_gain * idea.confidence * (1.0 - 0.5 * idea.risk), 4)
        surviving.append((score, idea))

    surviving.sort(key=lambda x: x[0], reverse=True)
    selected = [{"priority_score": sc, **idea.model_dump()} for sc, idea in surviving[: params.max_cells]]

    synth_sess = await agents["synthesizer"].spawn()
    brief_md = await agents["synthesizer"].run(
        f"Synthesize concise Cell briefs for the top {len(selected)} surviving ideas:\n{json.dumps(selected, indent=2)}",
        session=synth_sess,
        env=workspace,
    )
    await workspace.write(".runs/meeting/OVERVIEW.md", brief_md.encode("utf-8"))

    return {
        "flow": "swarm_a_daily_meeting",
        "chip": params.target_chip,
        "total_proposed": len(all_ideas),
        "vetoed": vetoed,
        "selected_cells": selected,
    }
