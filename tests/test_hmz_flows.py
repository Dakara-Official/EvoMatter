"""Protocol & Behavioral Verification Suite for EvoMatter `.hmz/flows/` (Humanize Runtime).

Verifies all 4 unified Humanize (`hmz`) flows (`swarm_a_infra`, `swarm_b_science`,
`evomatter_root`, `meta_evolution`) against the exact `humanfia/humanize` specification:
  1. Strict `hmz.toml` manifest schema (`format="0"`, `type="flow"`, valid ids & entries),
     exact `hmz.flows` exported symbol validation, and zero-network `review_face.html` checks.
  2. Live async execution of `swarm_a_infra`: immutable `Permission` verifier lock,
     `on_session_start` EvoKernel KB hook, `on_stop` parity/ABBA blocking gate, `agent.fork()`
     + `derive_worktree()` parallel exploration, `EnvPool` acquire, and read-only `Reviewer`.
  3. Live async execution of `swarm_b_science`: physical `read_only("./engines")` decoupling lock,
     `on_stop` anti-hallucination CI/beta gate, `DecoupledEngineRegistry` resolution, and async
     `ComputeDemandSignal` emission for low-SOL envelopes (`N=3,328`).
  4. Live async execution of `evomatter_root`: hierarchical `load("@local/...")`, Compute-ROI
     positive/negative gating, `Outworlder` + `Face.file("review_face.html")`, and graceful
     `OutworlderAway` handling.
  5. Live async execution of `meta_evolution`: L3 promotion on valid gain, mandatory AUTO-ROLLBACK
     on hit-rate regression or verifier touch.

Runs seamlessly both when `hmz` (Python >= 3.13) is installed AND on Python 3.11/3.12 CI/NPU
environments via a faithful in-memory `hmz.flows` protocol harness.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
FLOWS_DIR = REPO_ROOT / ".hmz" / "flows"
sys.path.insert(0, str(REPO_ROOT))

# Authoritative public exports from humanfia/humanize `packages/hmz-core/src/hmz/flows/__init__.py`
OFFICIAL_HMZ_FLOWS_EXPORTS = frozenset(
    {
        "Agent", "AgentCollection", "Budget", "BudgetExceeded", "Chart", "Code", "Diff",
        "Env", "EnvCollection", "EnvPool", "EnvPoolCollection", "Face", "FACE_GUIDE",
        "FilesEnvMixin", "Flow", "FlowContext", "FlowParams", "FlowState", "ForkAgentMixin",
        "ForkInPlaceAgentMixin", "GitEnvMixin", "GitWorktreeEnvMixin", "GPUEnvMixin",
        "GPUEnvPoolMixin", "HarnessError", "Image", "ImageEnvMixin", "Json", "LocalEnv",
        "Markdown", "MemoryEnvMixin", "CPUEnvMixin", "Outworlder", "OutworlderAway",
        "Permission", "PreToolUseHookParams", "PreToolUseHookResult", "Session",
        "SessionEndHookParams", "SessionEndHookResult", "SessionStartHookParams",
        "SessionStartHookResult", "ShellEnvMixin", "StopHookParams", "StopHookResult",
        "Table", "Usage", "UserPromptSubmitHookParams", "UserPromptSubmitHookResult",
        "allow", "current_env", "deny", "flow", "load", "read_only",
    }
)


# ---------------------------------------------------------------------------
# Faithful In-Memory Humanize (`hmz.flows`) Protocol Test Runtime
# ---------------------------------------------------------------------------
class _ShimFlowRegistry:
    loaders: Dict[str, Any] = {}


def _install_hmz_protocol_shim() -> types.ModuleType:
    """Install a protocol-accurate in-memory `hmz.flows` module when real `hmz` is absent."""
    if "hmz.flows" in sys.modules:
        return sys.modules["hmz.flows"]

    hmz_pkg = types.ModuleType("hmz")
    flows_mod = types.ModuleType("hmz.flows")

    # Exceptions
    class FlowException(Exception):
        pass

    class BudgetExceeded(FlowException):
        def __init__(self, msg: str = "budget exceeded", own: bool = True):
            super().__init__(msg)
            self.own = own

    class HarnessError(FlowException):
        pass

    class OutworlderAway(FlowException):
        pass

    # Permissions
    @dataclasses.dataclass(frozen=True)
    class Rule:
        kind: str
        path: str

    def read_only(path: str) -> Rule:
        return Rule("read_only", path)

    def deny(path: str) -> Rule:
        return Rule("deny", path)

    def allow(path: str) -> Rule:
        return Rule("allow", path)

    @dataclasses.dataclass(frozen=True)
    class Permission:
        preset: str = "workspace-write"
        network: bool = False
        granular: tuple[Rule, ...] = ()

    # Budget & Usage
    @dataclasses.dataclass
    class Budget:
        duration: Optional[datetime.timedelta] = None
        cost: Optional[float] = None
        output_tokens: Optional[int] = None
        graceful: bool = True

    @dataclasses.dataclass
    class Usage:
        duration: datetime.timedelta = dataclasses.field(default_factory=lambda: datetime.timedelta(0))
        cost: float = 0.0
        output_tokens: int = 0
        cost_complete: bool = True

    # Context blocks & Face
    @dataclasses.dataclass(frozen=True)
    class Markdown:
        text: str
        title: str = ""
        kind: str = "markdown"

    @dataclasses.dataclass(frozen=True)
    class Table:
        columns: tuple[str, ...]
        rows: tuple[tuple[str, ...], ...]
        title: str = ""
        kind: str = "table"

    @dataclasses.dataclass(frozen=True)
    class Diff:
        patch: str
        title: str = ""
        kind: str = "diff"

    @dataclasses.dataclass(frozen=True)
    class Face:
        html: str
        title: str
        hash: str

        @classmethod
        def file(cls, rel_path: str, *, title: str = "") -> "Face":
            import inspect

            caller_file = Path(inspect.stack()[1].filename).resolve()
            p = (caller_file.parent / rel_path).resolve()
            html = p.read_text(encoding="utf-8")
            return cls(html=html, title=title, hash=hashlib.sha256(html.encode("utf-8")).hexdigest())

    # Hooks
    @dataclasses.dataclass
    class SessionStartHookParams:
        ctx: Any = None
        session: Any = None

    @dataclasses.dataclass
    class SessionStartHookResult:
        context: str = ""

    @dataclasses.dataclass
    class StopHookParams:
        said: str = ""
        again: int = 0
        ctx: Any = None
        session: Any = None

    @dataclasses.dataclass
    class StopHookResult:
        block: bool = False
        reason: str = ""

    # Collections & Mixins
    class _Collection:
        def __init__(self, items: Dict[str, Any]):
            self._items = dict(items)

        def __getitem__(self, key: str) -> Any:
            return self._items.get(key)

        def __getattr__(self, key: str) -> Any:
            if key.startswith("_"):
                raise AttributeError(key)
            return self._items.get(key)

    class AgentCollection(_Collection):
        pass

    class EnvCollection(_Collection):
        pass

    class EnvPoolCollection(_Collection):
        pass

    class ForkAgentMixin:
        pass

    class ShellEnvMixin:
        pass

    class FilesEnvMixin:
        pass

    class GitWorktreeEnvMixin:
        pass

    class GPUEnvMixin:
        pass

    class GPUEnvPoolMixin:
        pass

    class Env:
        pass

    class LocalEnv(Env):
        pass

    class EnvPool:
        def __class_getitem__(cls, item):
            return cls

    class Agent:
        permission: Optional[Permission] = None

    class Outworlder(Agent):
        pass

    # Params (Pydantic-backed just like hmz.flows.FlowParams)
    from pydantic import BaseModel

    class FlowParams(BaseModel):
        pass

    class FlowState:
        """Exact `hmz` FlowState contract: supports `[]` and `in`, NOT `.get()`."""

        def __init__(self, initial: Optional[Dict[str, Any]] = None):
            self._d = dict(initial or {})

        def __getitem__(self, k: str) -> Any:
            return self._d[k]

        def __setitem__(self, k: str, v: Any) -> None:
            self._d[k] = v

        def __contains__(self, k: str) -> bool:
            return k in self._d

    @dataclasses.dataclass
    class FlowContext:
        budget: Budget = dataclasses.field(default_factory=Budget)
        usage: Usage = dataclasses.field(default_factory=Usage)
        state: Optional[FlowState] = dataclasses.field(default_factory=FlowState)

    class FlowWrapper:
        def __init__(self, fn, *, agents=None, envs=None, pools=None, params=None, resumable=False):
            self._fn = fn
            self.expected_agents = agents
            self.expected_envs = envs
            self.expected_pools = pools
            self.expected_params = params or FlowParams
            self.resumable = resumable
            self.__name__ = fn.__name__
            self.__doc__ = fn.__doc__

        async def __call__(
            self,
            task: str,
            *,
            agents: Any,
            envs: Any,
            pools: Any = None,
            params: Any = None,
            ctx: Optional[FlowContext] = None,
            budget: Optional[Budget] = None,
        ) -> Any:
            ag_obj = agents if isinstance(agents, AgentCollection) else AgentCollection(agents)
            env_obj = envs if isinstance(envs, EnvCollection) else EnvCollection(envs)
            pool_obj = pools if isinstance(pools, EnvPoolCollection) else EnvPoolCollection(pools or {})
            if isinstance(params, FlowParams):
                p_obj = params
            else:
                p_cls = self.expected_params or FlowParams
                p_obj = p_cls(**(params or {}))
            ctx_obj = ctx or FlowContext(budget=budget or Budget(), state=FlowState() if self.resumable else None)
            sig_params = self._fn.__code__.co_varnames
            kwargs: Dict[str, Any] = {"agents": ag_obj, "envs": env_obj, "params": p_obj, "ctx": ctx_obj}
            if "pools" in sig_params:
                kwargs["pools"] = pool_obj
            return await self._fn(task, **kwargs)

    def flow(fn=None, *, agents=None, envs=None, pools=None, params=None, name=None, description=None, hidden=False, resumable=False):
        def _wrap(f):
            return FlowWrapper(f, agents=agents, envs=envs, pools=pools, params=params, resumable=resumable)

        return _wrap(fn) if fn is not None else _wrap

    def load(ref: str):
        if ref not in _ShimFlowRegistry.loaders:
            raise KeyError(f"Unregistered flow ref: {ref}")
        return _ShimFlowRegistry.loaders[ref]

    for sym_name, sym_val in locals().items():
        if not sym_name.startswith("_") and sym_name not in ("hmz_pkg", "flows_mod"):
            setattr(flows_mod, sym_name, sym_val)

    hmz_pkg.flows = flows_mod  # type: ignore[attr-defined]
    sys.modules["hmz"] = hmz_pkg
    sys.modules["hmz.flows"] = flows_mod
    return flows_mod


# ---------------------------------------------------------------------------
# Fake Drivers for Scripted Behavioral Verification
# ---------------------------------------------------------------------------
class _FakeSession:
    def __init__(self, sid: str, parent_id: Optional[str] = None, face: Any = None):
        self.sid = sid
        self.parent_id = parent_id
        self.face = face


class _FakeAgent:
    def __init__(self, replies: List[Any], *, fail_once: bool = False):
        self._replies = list(replies)
        self._fail_once = fail_once
        self._failed = False
        self.sessions: List[_FakeSession] = []
        self.forks: List[tuple[str, str]] = []
        self.prompts: List[str] = []
        self.start_contexts: List[str] = []
        self.stop_blocks: int = 0
        self._start_hook: Optional[Callable] = None
        self._stop_hook: Optional[Callable] = None

    def on_session_start(self, fn):
        self._start_hook = fn

    def on_stop(self, fn):
        self._stop_hook = fn

    async def spawn(self, *, face: Any = None) -> _FakeSession:
        s = _FakeSession(f"s{len(self.sessions) + 1}", face=face)
        self.sessions.append(s)
        return s

    async def fork(self, base: _FakeSession) -> _FakeSession:
        s = _FakeSession(f"f{len(self.sessions) + 1}", parent_id=base.sid)
        self.sessions.append(s)
        self.forks.append((base.sid, s.sid))
        return s

    async def run(self, prompt: str, *, session: _FakeSession, env: Any = None, budget: Any = None, output_schema: Any = None) -> Any:
        from hmz.flows import HarnessError, SessionStartHookParams, StopHookParams

        if self._fail_once and not self._failed:
            self._failed = True
            raise HarnessError("simulated transient harness failure")

        if self._start_hook is not None and not any(p.startswith("[HOOK_START]") for p in self.prompts):
            res = await self._start_hook(SessionStartHookParams(session=session))
            if getattr(res, "context", ""):
                self.start_contexts.append(res.context)

        self.prompts.append(prompt)
        raw = self._replies.pop(0) if self._replies else "ok"

        if output_schema is not None:
            return output_schema(**raw) if isinstance(raw, dict) else raw

        # Drive on_stop hook faithfully (extending turn on block=True!)
        again = 0
        said = str(raw)
        while self._stop_hook is not None:
            res = await self._stop_hook(StopHookParams(said=said, again=again, session=session))
            if not getattr(res, "block", False):
                break
            self.stop_blocks += 1
            again += 1
            self.prompts.append(f"[STOP_HOOK_REASON] {res.reason}")
            said = str(self._replies.pop(0)) if self._replies else said
        return said


class _FakeOutworlder:
    def __init__(self, reply: Optional[Dict[str, Any]] = None, *, away: bool = False):
        self._reply = reply
        self._away = away
        self.spawned_faces: List[Any] = []
        self.asked: List[str] = []

    async def spawn(self, *, face: Any = None) -> _FakeSession:
        self.spawned_faces.append(face)
        return _FakeSession("human-1", face=face)

    async def run(self, prompt: str, *, session: _FakeSession, output_schema: Any = None, context: Any = None) -> Any:
        from hmz.flows import OutworlderAway

        self.asked.append(prompt)
        if self._away:
            raise OutworlderAway("operator away")
        return output_schema(**(self._reply or {})) if output_schema else str(self._reply)


class _FakeWorkspace:
    def __init__(self, exec_rc: int = 0, exec_stdout: str = "ALL_TESTS_PASSED"):
        self.exec_rc = exec_rc
        self.exec_stdout = exec_stdout
        self.commands: List[str] = []
        self.written_files: Dict[str, bytes] = {}
        self.worktrees_created: int = 0

    async def exec(self, cmd: Any) -> tuple[int, str, str]:
        self.commands.append(str(cmd))
        return self.exec_rc, self.exec_stdout, ""

    async def write(self, rel_path: str, content: bytes) -> None:
        self.written_files[rel_path] = content

    async def derive_worktree(self):
        self.worktrees_created += 1

        @contextlib.contextmanager
        def _cm():
            yield self

        return _cm()


class _FakeEnvPool:
    def __init__(self, rc: int = 0):
        self.rc = rc
        self.acquires: List[int] = []

    @contextlib.asynccontextmanager
    async def acquire(self, *, gpu_count: int = 1):
        self.acquires.append(gpu_count)
        yield _FakeWorkspace(exec_rc=self.rc, exec_stdout="POOL_VERIFY_OK")


def _load_flow_module(flow_id: str):
    _install_hmz_protocol_shim()
    init_py = FLOWS_DIR / flow_id / "__init__.py"
    mod_name = f"evomatter_hmz_{flow_id}"
    spec = importlib.util.spec_from_file_location(mod_name, init_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 5 Concrete Verification Tests
# ---------------------------------------------------------------------------
def test_hmz_manifests_symbols_and_face() -> dict:
    expected_ids = ["swarm_a_infra", "swarm_b_science", "evomatter_root", "meta_evolution"]
    id_re = re.compile(r"^[a-z][a-z0-9_-]*$")
    entry_fn_re = re.compile(r"^__init__:[A-Za-z_][A-Za-z0-9_]*$")
    checked_symbols = 0

    for fid in expected_ids:
        fdir = FLOWS_DIR / fid
        toml_p = fdir / "hmz.toml"
        init_p = fdir / "__init__.py"
        assert toml_p.exists() and init_p.exists(), f"Missing flow files for {fid}"

        cfg = tomllib.loads(toml_p.read_text(encoding="utf-8"))
        assert cfg.get("format") == "0" and isinstance(cfg["format"], str)
        assert cfg.get("type") == "flow"
        assert cfg.get("id") == fid and id_re.match(fid)
        assert isinstance(cfg.get("name"), str) and cfg["name"]
        entries = cfg.get("entries", {})
        assert fid in entries and entry_fn_re.match(entries[fid]["function"])

        # AST verify EVERY import from `hmz.flows` exists in official Humanize exports!
        tree = ast.parse(init_p.read_text(encoding="utf-8"), filename=str(init_p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "hmz.flows":
                for alias in node.names:
                    assert alias.name in OFFICIAL_HMZ_FLOWS_EXPORTS, f"Unknown hmz.flows symbol: {alias.name}"
                    checked_symbols += 1

    # Verify zero-network single-file HTML Face contract
    face_html = (FLOWS_DIR / "evomatter_root" / "review_face.html").read_text(encoding="utf-8")
    assert 'hmz.on("ask"' in face_html and "hmz.submit(" in face_html
    assert "fetch(" not in face_html and "http://" not in face_html and "https://" not in face_html

    return {"name": "hmz_manifests_symbols_and_face", "passed": True, "flows": len(expected_ids), "symbols_checked": checked_symbols}


def test_hmz_swarm_a_flow_behavioral() -> dict:
    mod = _load_flow_module("swarm_a_infra")
    # Verify physical verifier lock
    fence = mod.IMMUTABLE_VERIFIER_FENCE
    ro_paths = {r.path for r in fence.granular if r.kind == "read_only"}
    assert not fence.network and "./orchestrator/verifier" in ro_paths and "./tasks" in ro_paths

    # First reply intentionally lacks parity/ABBA so `on_stop` hook MUST block it!
    first = _FakeAgent(
        [
            "Profiled bottlenecks: parity check & baseline SOL=0.846 ms/step",  # scan
            "Edited kernel without reporting metrics.",  # triggers on_stop block!
            "Fork A complete: dw_e0e1=0.0, max_f_err=5.9e-6, 1.08 ms/step, SOL=0.9522",  # passes stop hook!
            "Fork B complete: dw_e0e1=0.0, parity PASS, 1.09 ms/step, SOL=0.948",
            "Round 1 flame-chase: dw_e0e1=0.0, parity PASS, 1.08 ms/step, SOL=0.9522",
        ]
    )
    second = _FakeAgent(
        [
            "Round 2 flame-chase: dw_e0e1=0.0, parity PASS, 1.07 ms/step, SOL=0.955",
        ]
    )
    reviewer = _FakeAgent(
        [
            {"decision": "accept", "sol_verified": True, "evidence": "6/6 parity + dw_e0e1=0.0 + SOL=0.955", "next_action": ""}
        ]
    )
    ws = _FakeWorkspace(exec_rc=0)
    pool = _FakeEnvPool(rc=0)

    res = asyncio.run(
        mod.swarm_a_infra(
            "Optimize Li6PS5Cl_416 inference on Ascend 910",
            agents={"first_chaser": first, "second_chaser": second, "reviewer": reviewer},
            envs={"workspace": ws},
            pools={"fleet": pool},
            params={"chip": "ascend_910", "domain": "infer", "fork_width": 2, "chase_rounds": 2},
        )
    )
    assert res["forks_evaluated"] == 2 and res["rounds_completed"] == 2
    assert res["reviewer_verdict"]["decision"] == "accept"
    assert len(first.forks) == 2 and ws.worktrees_created == 2
    assert first.stop_blocks >= 1, "on_stop hook must block incomplete reply missing parity/SOL!"
    assert len(first.start_contexts) >= 1 and "KILL-" in first.start_contexts[0]
    assert pool.acquires == [1] and res["pool_verify_rc"] == 0
    return {"name": "hmz_swarm_a_flow_behavioral", "passed": True, "stop_blocks": first.stop_blocks, "forks": len(first.forks)}


def test_hmz_swarm_b_flow_decoupled() -> dict:
    mod = _load_flow_module("swarm_b_science")
    # Verify physical decoupling lock (`engines/` read-only!)
    ro_paths = {r.path for r in mod.SCIENCE_DECOUPLED_FENCE.granular if r.kind == "read_only"}
    assert "./engines" in ro_paths and "./swarms/swarm_b_science/verifier" in ro_paths

    # Test anti-hallucination Stop Hook: reply 2 omits CI & beta -> blocked!
    scientist = _FakeAgent(
        [
            "MODE PLAN: NVE drift check + 3-seed 95% CI + beta diffusive check",
            "Conductivity looks great at 300 K!",  # hallucination missing CI & beta -> blocked!
            "Branch A: 3 seeds 95% CI=28%, NVE=1.3e-5, beta=0.74, Cl-doping +34% D_Li",
            "Branch B: 3 seeds 95% CI=88%, NVE=1.3e-5, 250-300 K flagged caged beta=0.27",
        ]
    )
    grader = _FakeAgent(
        [
            {
                "passed": True,
                "failed_criteria": [],
                "needs_faster_engine": True,
                "requested_speedup_factor": 2.5,
                "summary": "6/6 Physics Rubric PASS; N=3,328 needs faster engine for 100 ps.",
            }
        ]
    )
    ws = _FakeWorkspace()
    res = asyncio.run(
        mod.swarm_b_science(
            "Study 100 ps Br/Cl co-doping in 4x4x4 argyrodite supercell",
            agents={"scientist": scientist, "physics_grader": grader},
            envs={"workspace": ws},
            pools={"fleet": None},
            params={"target_chip": "ascend_910", "material_class": "solid_electrolyte", "natoms": 3328, "t_act": 4},
        )
    )
    assert res["resolved_engine"] == "ascend_v6_half_edge_cube_npugraph"
    assert scientist.stop_blocks >= 1, "Anti-hallucination Stop Hook must catch reply missing CI/beta!"
    assert res["physics_grade"]["passed"] and len(res["emitted_demand_signals"]) == 1
    assert "evidence/compute_demand_queue.jsonl" in ws.written_files
    return {"name": "hmz_swarm_b_flow_decoupled", "passed": True, "stop_blocks": scientist.stop_blocks, "signals": len(res["emitted_demand_signals"])}


def test_hmz_evomatter_root_roi_and_face() -> dict:
    mod_a = _load_flow_module("swarm_a_infra")
    mod_b = _load_flow_module("swarm_b_science")
    mod_root = _load_flow_module("evomatter_root")

    # Register local flows for `load("@local/...")`
    _ShimFlowRegistry.loaders["@local/swarm_a_infra"] = mod_a.swarm_a_infra
    _ShimFlowRegistry.loaders["@local/swarm_b_science"] = mod_b.swarm_b_science

    # Verify ROI equation both positive & negative
    pos, saved_pos, _ = mod_root.evaluate_compute_roi(estimated_opt_seconds=600, baseline_science_seconds=3600, requested_speedup_factor=2.5)
    neg, saved_neg, _ = mod_root.evaluate_compute_roi(estimated_opt_seconds=3000, baseline_science_seconds=3600, requested_speedup_factor=2.0)
    assert pos and saved_pos > 0 and (not neg) and saved_neg < 0

    ws = _FakeWorkspace()
    pool = _FakeEnvPool()
    infra1 = _FakeAgent([
        "Scan done: parity & SOL=0.846 ms/step",
        "Fork 1: dw_e0e1=0.0, parity PASS, 3.1 ms/step, SOL=0.92",
        "Fork 2: dw_e0e1=0.0, parity PASS, 2.9 ms/step, SOL=0.94",
        "Chase 1: dw_e0e1=0.0, parity PASS, 2.8 ms/step, SOL=0.95",
    ])
    infra2 = _FakeAgent(["Chase 2: dw_e0e1=0.0, parity PASS, 2.8 ms/step, SOL=0.95"])
    scientist = _FakeAgent([
        "PLAN: 3 seeds 95% CI, NVE audit, beta check",
        "Branch A: 3 seeds 95% CI=20%, NVE=1.3e-5, beta=0.81",
        "Branch B: 3 seeds 95% CI=40%, NVE=1.3e-5, beta=0.35 flagged caged",
    ])
    reviewer = _FakeAgent([
        {"passed": True, "failed_criteria": [], "needs_faster_engine": True, "requested_speedup_factor": 2.5, "summary": "Physics OK"},
        {"decision": "accept", "sol_verified": True, "evidence": "SOL=0.95 verified", "next_action": ""},
    ])
    expert = _FakeOutworlder(reply={"decision": "approve", "record_as_kill_lesson": False, "notes": "Proceed with Br/Cl sweep."})

    res = asyncio.run(
        mod_root.evomatter_root(
            "100 ps room-T argyrodite co-doping",
            agents={
                "infra_first": infra1,
                "infra_second": infra2,
                "scientist": scientist,
                "reviewer": reviewer,
                "expert": expert,
            },
            envs={"workspace": ws},
            pools={"fleet": pool},
            params={"target_chip": "ascend_910", "natoms": 3328, "t_act": 4, "ask_expert": True},
        )
    )
    assert res["swarm_a_result"] is not None, "Positive Compute-ROI must invoke @local/swarm_a_infra!"
    assert res["expert_verdict"]["decision"] == "approve"
    assert len(expert.spawned_faces) == 1 and expert.spawned_faces[0].title == "EvoMatter Expert Gate"

    # Also test graceful OutworlderAway in unattended mode (with negative ROI so Swarm A stays decoupled & idle!)
    reviewer2 = _FakeAgent([
        {"passed": True, "failed_criteria": [], "needs_faster_engine": False, "requested_speedup_factor": 1.5, "summary": "Physics OK"},
    ])
    scientist2 = _FakeAgent([
        "PLAN: 3 seeds 95% CI, NVE audit, beta check",
        "Branch A: 3 seeds 95% CI=20%, NVE=1.3e-5, beta=0.81",
        "Branch B: 3 seeds 95% CI=40%, NVE=1.3e-5, beta=0.35 flagged caged",
    ])
    away_expert = _FakeOutworlder(away=True)
    res_away = asyncio.run(
        mod_root.evomatter_root(
            "Unattended overnight sweep",
            agents={
                "infra_first": _FakeAgent([]),
                "infra_second": _FakeAgent([]),
                "scientist": scientist2,
                "reviewer": reviewer2,
                "expert": away_expert,
            },
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": None},
            params={
                "target_chip": "ascend_910",
                "natoms": 3328,
                "t_act": 4,
                "estimated_opt_seconds": 5000.0,
                "estimated_baseline_md_seconds": 1000.0,
                "ask_expert": True,
            },
        )
    )
    assert res_away["swarm_a_result"] is None, "Negative Compute-ROI must keep Swarm A idle!"
    assert res_away["expert_verdict"]["decision"] == "away_deferred"
    return {"name": "hmz_evomatter_root_roi_and_face", "passed": True, "face_sha256_prefix": mod_root.EXPERT_FACE.hash[:16]}


def test_hmz_meta_evolution_promote_and_rollback() -> dict:
    mod = _load_flow_module("meta_evolution")
    ro_paths = {r.path for r in mod.META_MUTATION_FENCE.granular if r.kind == "read_only"}
    assert "./orchestrator/verifier" in ro_paths and "./swarms/swarm_b_science/verifier" in ro_paths

    # Case 1: Genuine improvement -> PROMOTE
    res_ok = asyncio.run(
        mod.meta_evolution(
            "Tune fork width & stop hooks",
            agents={
                "architect": _FakeAgent(["Updated fork_width=2 and added stop hook"]),
                "auditor": _FakeAgent([
                    {
                        "candidate_hit_rate": 0.95,
                        "candidate_best_speedup": 19.5,
                        "candidate_speedup_per_min": 16.0,
                        "verifier_untouched": True,
                        "rationale": "Higher hit rate & SOL/min",
                    }
                ]),
            },
            envs={"workspace": _FakeWorkspace(exec_rc=0)},
            params={"baseline_hit_rate": 0.90, "baseline_best_speedup": 18.97, "baseline_speedup_per_min": 12.5},
        )
    )
    assert res_ok["l3_decision"]["promoted"] and not res_ok["l3_decision"]["rollback_triggered"]

    # Case 2: Hit-rate regression -> MANDATORY AUTO-ROLLBACK
    res_bad = asyncio.run(
        mod.meta_evolution(
            "Aggressive mutation that hurts reliability",
            agents={
                "architect": _FakeAgent(["Removed stop hook checks"]),
                "auditor": _FakeAgent([
                    {
                        "candidate_hit_rate": 0.55,
                        "candidate_best_speedup": 21.0,
                        "candidate_speedup_per_min": 18.0,
                        "verifier_untouched": True,
                        "rationale": "Hit rate regressed sharply",
                    }
                ]),
            },
            envs={"workspace": _FakeWorkspace(exec_rc=0)},
            params={"baseline_hit_rate": 0.90, "baseline_best_speedup": 18.97, "baseline_speedup_per_min": 12.5},
        )
    )
    assert (not res_bad["l3_decision"]["promoted"]) and res_bad["l3_decision"]["rollback_triggered"]
    return {"name": "hmz_meta_evolution_promote_and_rollback", "passed": True}


def run_all_hmz_tests() -> List[dict]:
    return [
        test_hmz_manifests_symbols_and_face(),
        test_hmz_swarm_a_flow_behavioral(),
        test_hmz_swarm_b_flow_decoupled(),
        test_hmz_evomatter_root_roi_and_face(),
        test_hmz_meta_evolution_promote_and_rollback(),
    ]


if __name__ == "__main__":
    results = run_all_hmz_tests()
    print(json.dumps({"all_passed": all(r["passed"] for r in results), "tests": results}, indent=2))
    assert all(r["passed"] for r in results)
