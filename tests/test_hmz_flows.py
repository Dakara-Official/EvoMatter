"""Protocol & Behavioral Verification Suite for EvoMatter v3.0 Unified Humanize Flowverse (`workflows/`),
KDA Launcher (`launcher/`), and Unified `evomatter` CLI (`src/evomatter/`).

Verifies:
  1. Official `workflows/hmz.toml` Flowverse manifest (`format="0"`, `type="flowverse"`, `flows="."`) +
     ALL 9 flow `hmz.toml` manifests + AST check of EVERY `hmz.flows` import against `humanfia/humanize`
     official exports + zero-network `workflows/dual_swarm_root/review_face.html`.
  2. Live async execution of ALL 5 Swarm A flows (`swarm_a_whole_engine_diagnosis`, `swarm_a_daily_meeting`,
     `swarm_a_flame_chase`, `swarm_a_ralph_loop`, `swarm_a_cleanroom_release`), including `on_stop`
     parity/SOL blocking gate, `KILL-*` veto, `fork` + `derive_worktree`, `EnvPool`, and `NEXT_STEPS.md`.
  3. Live async execution of BOTH Swarm B flows (`swarm_b_science_discovery`, `swarm_b_autoskill_distill`),
     verifying physical `read_only("./engines")` decoupling lock, anti-hallucination `on_stop` CI/beta gate,
     `DecoupledEngineRegistry`, and async `ComputeDemandSignal` emission.
  4. Live async execution of `dual_swarm_root` (Compute-ROI positive/negative gating, hierarchical `load()`,
     `Outworlder` + `Face.file("review_face.html")`, and `OutworlderAway` graceful fallback) and
     `meta_evolution` (L3 promotion + mandatory AUTO-ROLLBACK).
  5. KDA `launcher/stage_cells.py` (isolated cell + Phase-0 OCI baseline + `.skills/`), `launcher/launch.py`
     (`tightened()` fence stripping judge/holdout paths), and `evomatter` CLI (`tasks`, `sol`, `registry`,
     `submit`, `roi`, `audit`).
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
import tempfile
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
FLOWS_DIR = REPO_ROOT / "workflows"
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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

ALL_FLOW_IDS = (
    "swarm_a_whole_engine_diagnosis",
    "swarm_a_daily_meeting",
    "swarm_a_flame_chase",
    "swarm_a_ralph_loop",
    "swarm_a_cleanroom_release",
    "swarm_b_science_discovery",
    "swarm_b_potential_calibration",
    "swarm_b_autoskill_distill",
    "dual_swarm_root",
    "meta_evolution",
)


class _ShimFlowRegistry:
    loaders: Dict[str, Any] = {}


def _install_hmz_protocol_shim() -> types.ModuleType:
    existing = sys.modules.get("hmz.flows")
    if existing is not None and getattr(existing, "_is_evomatter_test_shim", False):
        return existing

    hmz_pkg = types.ModuleType("hmz")
    flows_mod = types.ModuleType("hmz.flows")
    flows_mod._is_evomatter_test_shim = True  # type: ignore[attr-defined]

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

    class _Collection:
        def __init__(self, items: Dict[str, Any]):
            self._items = dict(items)

        def get(self, key: str, default: Any = None) -> Any:
            return self._items.get(key, default)

        def __getitem__(self, key: str) -> Any:
            return self._items[key]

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

    from pydantic import BaseModel

    class FlowParams(BaseModel):
        pass

    class FlowState:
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
            p_obj = params if isinstance(params, FlowParams) else (self.expected_params or FlowParams)(**(params or {}))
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

    @dataclasses.dataclass
    class ReflectiveTool:
        name: str
        description: str
        fn: Any
        input_schema: Any = None

    for sym_name, sym_val in locals().items():
        if not sym_name.startswith("_") and sym_name not in ("hmz_pkg", "flows_mod"):
            setattr(flows_mod, sym_name, sym_val)

    # Save any real installed `hmz*` modules so other tests can restore them cleanly if needed
    saved_real = {k: v for k, v in sys.modules.items() if k == "hmz" or k.startswith("hmz.")}
    if saved_real and not getattr(saved_real.get("hmz.flows"), "_is_evomatter_test_shim", False):
        flows_mod._saved_real_hmz = saved_real  # type: ignore[attr-defined]
    for k in list(sys.modules):
        if k == "hmz" or k.startswith("hmz."):
            del sys.modules[k]
    hmz_pkg.flows = flows_mod  # type: ignore[attr-defined]
    sys.modules["hmz"] = hmz_pkg
    sys.modules["hmz.flows"] = flows_mod
    return flows_mod


def _restore_real_hmz() -> None:
    cur = sys.modules.get("hmz.flows")
    saved = getattr(cur, "_saved_real_hmz", None)
    if saved:
        for k in list(sys.modules):
            if k == "hmz" or k.startswith("hmz.") or k.startswith("evomatter_wf_"):
                del sys.modules[k]
        sys.modules.update(saved)


class _FakeSession:
    def __init__(self, sid: str, parent_id: Optional[str] = None, face: Any = None):
        self.sid = sid
        self.parent_id = parent_id
        self.face = face


class _FakeAgent:
    def __init__(self, replies: List[Any]):
        self._replies = list(replies)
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
        from hmz.flows import SessionStartHookParams, StopHookParams

        if self._start_hook is not None and not self.start_contexts:
            res = await self._start_hook(SessionStartHookParams(session=session))
            if getattr(res, "context", ""):
                self.start_contexts.append(res.context)

        self.prompts.append(prompt)
        raw = self._replies.pop(0) if self._replies else "ok"
        if output_schema is not None:
            return output_schema(**raw) if isinstance(raw, dict) else raw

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
    mod_name = f"evomatter_wf_{flow_id}"
    spec = importlib.util.spec_from_file_location(mod_name, init_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_hmz_flowverse_manifests_symbols_and_face() -> dict:
    fv = tomllib.loads((FLOWS_DIR / "hmz.toml").read_text(encoding="utf-8"))
    assert fv["format"] == "0" and fv["type"] == "flowverse" and fv["flows"] == "."

    id_re = re.compile(r"^[a-z][a-z0-9_-]*$")
    entry_fn_re = re.compile(r"^__init__:[A-Za-z_][A-Za-z0-9_]*$")
    checked_symbols = 0

    for fid in ALL_FLOW_IDS:
        fdir = FLOWS_DIR / fid
        cfg = tomllib.loads((fdir / "hmz.toml").read_text(encoding="utf-8"))
        assert cfg["format"] == "0" and cfg["type"] == "flow"
        assert cfg["id"] == fid and id_re.match(fid)
        assert fid in cfg["entries"] and entry_fn_re.match(cfg["entries"][fid]["function"])
        tree = ast.parse((fdir / "__init__.py").read_text(encoding="utf-8"), filename=str(fdir / "__init__.py"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "hmz.flows":
                for alias in node.names:
                    assert alias.name in OFFICIAL_HMZ_FLOWS_EXPORTS, f"Unknown hmz.flows symbol: {alias.name}"
                    checked_symbols += 1

    face_html = (FLOWS_DIR / "dual_swarm_root" / "review_face.html").read_text(encoding="utf-8")
    assert 'hmz.on("ask"' in face_html and "hmz.submit(" in face_html
    assert "fetch(" not in face_html and "http://" not in face_html and "https://" not in face_html
    return {"name": "hmz_flowverse_manifests_and_face", "passed": True, "flows": len(ALL_FLOW_IDS), "symbols_checked": checked_symbols}


def _check_hmz_swarm_a_all_5_flows() -> dict:
    # 1. whole_engine_diagnosis (Profile -> D1-D5 SOL/Roofline Scan -> Freeze, incl. repair retry)
    m_diag = _load_flow_module("swarm_a_whole_engine_diagnosis")
    ws_diag = _FakeWorkspace()
    res_diag = asyncio.run(
        m_diag.swarm_a_whole_engine_diagnosis(
            "Diagnose DPA4C MLIP whole-engine bottlenecks on RTX PRO 6000",
            agents={
                "engineer": _FakeAgent([
                    "PROFILE flamegraph + ABBA floor ok",
                    "SCAN initial draft",
                    "SCAN D1-D5 SOL headroom table complete",
                    "FREEZE task.toml + stress probes + private holdout locked",
                ]),
                "reviewer": _FakeAgent([
                    {"decision": "pass", "evidence": "profile verified", "action": ""},
                    {"decision": "fix", "evidence": "missing D4 SRAM roof", "action": "add D4/D5 breakdown"},
                    {"decision": "pass", "evidence": "scan D1-D5 verified", "action": ""},
                    {"decision": "pass", "evidence": "freeze verified", "action": ""},
                ]),
            },
            envs={"workspace": ws_diag},
            params={"target_chip": "nvidia_cuda", "domain": "train"},
        )
    )
    assert res_diag["flow"] == "swarm_a_whole_engine_diagnosis"
    assert res_diag["status"] == "approved" and len(res_diag["approved"]) == 3
    assert ".runs/whole_engine_diagnosis/PROFILE.md" in ws_diag.written_files
    assert ".runs/whole_engine_diagnosis/SCAN.md" in ws_diag.written_files
    assert ".runs/whole_engine_diagnosis/FREEZE.md" in ws_diag.written_files

    # 2. daily_meeting (must veto KILL-008!)
    m_dm = _load_flow_module("swarm_a_daily_meeting")
    res_dm = asyncio.run(
        m_dm.swarm_a_daily_meeting(
            "Brainstorm Ascend 910 improvements",
            agents={
                "ideator_a": _FakeAgent([{
                    "ideas": [
                        {"idea_id": "I1", "title": "v8 UB fusion", "dimension": "D4", "expected_sol_gain": 0.3, "confidence": 0.9, "risk": 0.2, "referenced_kb_ids": ["OPT-INF-007"], "first_check": "6-gate"},
                        {"idea_id": "I2", "title": "vrec hack", "dimension": "D4", "expected_sol_gain": 0.1, "confidence": 0.5, "risk": 0.5, "referenced_kb_ids": ["KILL-008"], "first_check": "vetoed"},
                    ]
                }]),
                "ideator_b": _FakeAgent([{"ideas": []}]),
                "synthesizer": _FakeAgent(["# Overview\nSelect I1"]),
            },
            envs={"workspace": _FakeWorkspace()},
            params={"target_chip": "ascend_910"},
        )
    )
    assert len(res_dm["vetoed"]) == 1 and len(res_dm["selected_cells"]) == 1

    # 3. flame_chase (verifies immutable judge fence, on_stop block, fork, EnvPool)
    m_fc = _load_flow_module("swarm_a_flame_chase")
    ro = {r.path for r in m_fc.IMMUTABLE_JUDGE_FENCE.granular if r.kind == "read_only"}
    assert "./src/evomatter/judge" in ro and "./tasks" in ro
    first = _FakeAgent([
        "Profiled parity + SOL=0.846 ms/step",
        "No metrics here.",  # triggers on_stop block!
        "Fork A: dw_e0e1=0.0, parity PASS, 1.08 ms/step, SOL=0.9522",
        "Fork B: dw_e0e1=0.0, parity PASS, 1.09 ms/step, SOL=0.948",
        "Chase 1: dw_e0e1=0.0, parity PASS, 1.08 ms/step, SOL=0.9522",
    ])
    res_fc = asyncio.run(
        m_fc.swarm_a_flame_chase(
            "Accelerate Li6PS5Cl_416",
            agents={
                "first_chaser": first,
                "second_chaser": _FakeAgent(["Chase 2: dw_e0e1=0.0, parity PASS, 1.07 ms/step, SOL=0.955"]),
                "reviewer": _FakeAgent([{"decision": "accept", "sol_verified": True, "evidence": "SOL=0.955", "next_action": ""}]),
            },
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": _FakeEnvPool()},
            params={"chip": "ascend_910", "fork_width": 2, "chase_rounds": 2},
        )
    )
    assert res_fc["reviewer_verdict"]["decision"] == "accept" and first.stop_blocks >= 1 and len(first.forks) == 2

    # 4. ralph_loop
    m_rl = _load_flow_module("swarm_a_ralph_loop")
    res_rl = asyncio.run(
        m_rl.swarm_a_ralph_loop(
            "Deep tune A08-S",
            agents={"agent": _FakeAgent(["R1 parity PASS 0.74 ms/step", "R2 parity PASS 0.72 ms/step"])},
            envs={"workspace": _FakeWorkspace()},
            params={"rounds": 2},
        )
    )
    assert res_rl["rounds_completed"] == 2

    # 5. cleanroom_release (OCI Intake -> Certify -> Promote; NEXT_STEPS.md written strictly post-approval)
    m_rel = _load_flow_module("swarm_a_cleanroom_release")
    ws_rel = _FakeWorkspace()
    res_rel = asyncio.run(
        m_rel.swarm_a_cleanroom_release(
            "Release cuda_v22_train clean-room OCI layer",
            agents={
                "engineer": _FakeAgent([
                    "Intake: SHA-256 + Stage-0 GRM + standalone ABI verified",
                    "Certify: clean-room 6-Gate parity + NVE < 1e-5 + R=1.00 PASS",
                    "# REPORT\n149.28x B=8 PASS -> promote to DecoupledEngineRegistry",
                ]),
                "reviewer": _FakeAgent([
                    {"decision": "pass", "evidence": "intake verified", "action": "", "registry_engine_id": "", "next_steps": []},
                    {"decision": "pass", "evidence": "certify parity/NVE/R verified", "action": "", "registry_engine_id": "", "next_steps": []},
                    {
                        "decision": "pass",
                        "evidence": "promote verified",
                        "action": "",
                        "registry_engine_id": "nvidia_v22_train_4lane_robwd_lowsmem_edge",
                        "next_steps": ["Promote nvidia_v22_train_4lane_robwd_lowsmem_edge to active registry"],
                    },
                ]),
            },
            envs={"workspace": ws_rel},
            params={"submission_id": "sub-v22", "target_chip": "nvidia_cuda"},
        )
    )
    assert res_rel["flow"] == "swarm_a_cleanroom_release"
    assert res_rel["decision"] == "accept"
    assert res_rel["promoted_engine_id"] == "nvidia_v22_train_4lane_robwd_lowsmem_edge"
    assert ".runs/cleanroom_release/REPORT.md" in ws_rel.written_files
    assert ".runs/cleanroom_release/NEXT_STEPS.md" in ws_rel.written_files

    # Also verify rejected cleanroom_release NEVER writes NEXT_STEPS.md
    ws_rej = _FakeWorkspace()
    res_rej = asyncio.run(
        m_rel.swarm_a_cleanroom_release(
            "Rejected bad candidate",
            agents={
                "engineer": _FakeAgent(["Intake failed parity ledger"]),
                "reviewer": _FakeAgent([{"decision": "blocked", "evidence": "missing ledger row", "action": "", "registry_engine_id": "", "next_steps": []}]),
            },
            envs={"workspace": ws_rej},
            params={"submission_id": "sub-bad", "target_chip": "nvidia_cuda"},
        )
    )
    assert res_rej["decision"] == "reject" and ".runs/cleanroom_release/NEXT_STEPS.md" not in ws_rej.written_files
    return {"name": "hmz_swarm_a_all_5_flows", "passed": True, "stop_blocks": first.stop_blocks}


def _check_hmz_swarm_b_both_flows() -> dict:
    m_sb = _load_flow_module("swarm_b_science_discovery")
    m_cal = _load_flow_module("swarm_b_potential_calibration")
    _ShimFlowRegistry.loaders["swarm_b_potential_calibration"] = m_cal.swarm_b_potential_calibration

    ro = {r.path for r in m_sb.SCIENCE_DECOUPLED_FENCE.granular if r.kind == "read_only"}
    assert "./engines" in ro and "./src/evomatter/judge" in ro
    cal_ro = {r.path for r in m_cal.CALIBRATION_FENCE.granular if r.kind == "read_only"}
    assert "./engines" in cal_ro and "./src/evomatter/judge" in cal_ro

    # Case 1: Outer loop triggers Stop Hook on vague prose, then passes directly
    sci = _FakeAgent([
        "PLAN: 3 seeds 95% CI, NVE drift, beta check",
        "Great conductivity at 300 K!",  # triggers anti-hallucination Stop Hook!
        "Branch A: 3 seeds 95% CI=28%, NVE=1.3e-5, beta=0.74",
        "Branch B: 3 seeds 95% CI=88%, NVE=1.3e-5, beta=0.27 caged flagged",
    ])
    ws = _FakeWorkspace()
    res_sb = asyncio.run(
        m_sb.swarm_b_science_discovery(
            "100 ps argyrodite co-doping",
            agents={
                "scientist": sci,
                "physics_grader": _FakeAgent([{
                    "passed": True, "failed_criteria": [], "needs_faster_engine": True,
                    "requested_speedup_factor": 2.5, "summary": "6/6 PASS",
                }]),
            },
            envs={"workspace": ws},
            pools={"fleet": None},
            params={"target_chip": "ascend_910", "natoms": 3328, "t_act": 4},
        )
    )
    assert res_sb["resolved_engine"] == "ascend_v6_half_edge_cube_npugraph"
    assert res_sb["resolved_train_engine"]
    assert "swarm-b-scientific-planning" in res_sb["skills_loaded"]
    assert sci.stop_blocks >= 1 and len(res_sb["emitted_demand_signals"]) == 1
    assert res_sb["calibration_runs_triggered"] == 0

    # Case 2 (Option C Nested Loop): Outer Round 1 fails model reliability -> dispatches Inner Calibration Sub-Loop!
    sci_nested = _FakeAgent([
        "PLAN Round 1: H2O 512 molecules, dt=0.5 fs, 3 seeds 95% CI, NVE, intact H2O",
        "Round 1 Iter 0: 3 seeds 95% CI, F_RMSE=466.9, intact=81.25%, NVE=1.5e-4",
        "Cal Iter 1: Bootstrap QBC +60 frames, CUDA v22 FT, F_RMSE=62, sigma_f=37.3, NVE=8e-6, intact=100%",
        "Cal Iter 2: Bootstrap QBC +108 frames, CUDA v22 FT, F_RMSE=42.9, sigma_f=15.9, NVE=5.96e-6, intact=100%",
    ])
    grader_nested = _FakeAgent([
        {
            "passed": False,
            "triage_decision": "CALIBRATE_POTENTIAL",
            "failed_criteria": ["W1_F_RMSE", "W2_INTACT_H2O"],
            "needs_faster_engine": False,
            "requested_speedup_factor": 1.0,
            "summary": "Zero-shot water potential broke O-H bonds; dispatch inner calibration.",
        },
        {
            "all_gates_passed": False,
            "triage_decision": "CALIBRATE_POTENTIAL",
            "failed_gates": ["W4_SIGMA_F_MD"],
            "checkpoint_id": "water_cal_iter1.pt",
            "retention_r": 1.005,
            "frames_used": 132,
            "summary": "Intact 100% restored but sigma_F=37.3 >= 32; continue.",
        },
        {
            "all_gates_passed": True,
            "triage_decision": "CONVERGED_VERIFIED",
            "failed_gates": [],
            "checkpoint_id": "water_cal_iter2.pt",
            "retention_r": 1.011,
            "frames_used": 240,
            "summary": "ALL 4/4 liquid water gates GREEN; auto-early-stop.",
        },
    ])
    res_nested = asyncio.run(
        m_sb.swarm_b_science_discovery(
            "Verify 300 K liquid water hydrogen-bond network",
            agents={"scientist": sci_nested, "physics_grader": grader_nested},
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": None},
            params={
                "target_chip": "nvidia_cuda",
                "material_class": "molecular_liquid",
                "natoms": 1536,
                "t_act": 2,
                "hypothesis_branches": 1,
                "max_rounds": 3,
                "max_calibration_iters": 4,
            },
        )
    )
    assert res_nested["calibration_runs_triggered"] == 1
    assert res_nested["final_checkpoint"] == "water_cal_iter2.pt"
    assert res_nested["physics_grade"]["passed"] is True
    assert res_nested["physics_grade"]["triage_decision"] == "CONVERGED_VERIFIED"

    # Case 3 (Option C Outer Revision without wasteful calibration): caged beta < 0.75 -> Outer Round 2
    sci_rev = _FakeAgent([
        "PLAN Round 1: Li6PS5Cl 300 K 400 ps, 3 seeds 95% CI, NVE, beta",
        "Round 1: 3 seeds 95% CI, F_RMSE=62, sigma_f=12, NVE=8e-6, beta=0.54 caged",
        "PLAN Round 2: extend MD horizon to 750 ps, 3 seeds 95% CI, NVE, beta",
        "Round 2: 3 seeds 95% CI, F_RMSE=62, sigma_f=12, NVE=8e-6, beta=0.81 diffusive",
    ])
    grader_rev = _FakeAgent([
        {
            "passed": False,
            "triage_decision": "REVISE_EXPERIMENT_OR_HYPOTHESIS",
            "failed_criteria": ["G4_BETA_300K"],
            "revision_action": "EXTEND_MD_HORIZON",
            "summary": "Potential is accurate; extend 300 K MD horizon to 750 ps.",
        },
        {
            "passed": True,
            "triage_decision": "CONVERGED_VERIFIED",
            "failed_criteria": [],
            "summary": "300 K beta=0.81 PASS with 0 extra fine-tuning.",
        },
    ])
    res_rev = asyncio.run(
        m_sb.swarm_b_science_discovery(
            "300 K Li6PS5Cl diffusive convergence",
            agents={"scientist": sci_rev, "physics_grader": grader_rev},
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": None},
            params={"target_chip": "nvidia_cuda", "hypothesis_branches": 1, "max_rounds": 3},
        )
    )
    assert res_rev["outer_rounds_executed"] == 2
    assert res_rev["calibration_runs_triggered"] == 0
    assert res_rev["physics_grade"]["passed"] is True

    # Case 4 (Iter-2 Fix): Inference-only chip (`ascend_910b4`, UNCOVERED_TRAIN) needing calibration
    # must halt gracefully and emit a `ComputeDemandSignal(domain="train")` for Swarm A!
    sci_b4 = _FakeAgent([
        "PLAN Round 1: Ascend 910B4 Na-NASICON, 3 seeds 95% CI, NVE, FW MSD",
        "Round 1: 3 seeds 95% CI, NVE=1.9e-7, FW_MSD=27.25 untrained weights",
    ])
    grader_b4 = _FakeAgent([
        {
            "passed": False,
            "triage_decision": "CALIBRATE_POTENTIAL",
            "failed_criteria": ["A3_FW"],
            "summary": "Untrained weights caused framework collapse; calibration required.",
        }
    ])
    res_b4 = asyncio.run(
        m_sb.swarm_b_science_discovery(
            "Verify Ascend 910B4 calibration demand signal",
            agents={"scientist": sci_b4, "physics_grader": grader_b4},
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": None},
            params={"target_chip": "ascend_910b4", "natoms": 444, "t_act": 5, "hypothesis_branches": 1, "max_rounds": 2},
        )
    )
    assert res_b4["calibration_runs_triggered"] == 0
    assert len(res_b4["emitted_demand_signals"]) == 1
    assert res_b4["emitted_demand_signals"][0]["domain"] == "train"

    m_as = _load_flow_module("swarm_b_autoskill_distill")
    res_as = asyncio.run(
        m_as.swarm_b_autoskill_distill(
            "Distill science skills",
            agents={
                "distiller": _FakeAgent(["Distilled 2 SKILL.md files with kill_guards"]),
                "reviewer": _FakeAgent([{"approved": True, "skills_checked": ["science-argyrodite-ion-transport"], "kill_guards_present": True, "notes": "OK"}]),
            },
            envs={"workspace": _FakeWorkspace()},
        )
    )
    assert res_as["audit"]["approved"] and res_as["audit"]["kill_guards_present"]
    return {"name": "hmz_swarm_b_both_flows", "passed": True, "stop_blocks": sci.stop_blocks}


def _check_hmz_root_and_meta_flows() -> dict:
    m_fc = _load_flow_module("swarm_a_flame_chase")
    m_sb = _load_flow_module("swarm_b_science_discovery")
    m_root = _load_flow_module("dual_swarm_root")
    m_meta = _load_flow_module("meta_evolution")

    _ShimFlowRegistry.loaders["swarm_a_flame_chase"] = m_fc.swarm_a_flame_chase
    _ShimFlowRegistry.loaders["swarm_b_science_discovery"] = m_sb.swarm_b_science_discovery

    # Positive ROI -> triggers Swarm A + Outworlder Face
    expert = _FakeOutworlder(reply={"decision": "approve", "record_as_kill_lesson": False, "notes": "Ship it."})
    res_root = asyncio.run(
        m_root.dual_swarm_root(
            "100 ps argyrodite",
            agents={
                "infra_first": _FakeAgent([
                    "Scan parity + SOL=0.846 ms/step",
                    "F1 dw_e0e1=0.0 parity 3.0 ms/step SOL=0.93",
                    "F2 dw_e0e1=0.0 parity 2.9 ms/step SOL=0.94",
                    "C1 dw_e0e1=0.0 parity 2.8 ms/step SOL=0.95",
                ]),
                "infra_second": _FakeAgent(["C2 dw_e0e1=0.0 parity 2.8 ms/step SOL=0.95"]),
                "scientist": _FakeAgent([
                    "PLAN: 3 seeds 95% CI, NVE, beta",
                    "B1: 3 seeds 95% CI=20%, NVE=1.3e-5, beta=0.81",
                    "B2: 3 seeds 95% CI=40%, NVE=1.3e-5, beta=0.35 caged",
                ]),
                "reviewer": _FakeAgent([
                    {"passed": True, "failed_criteria": [], "needs_faster_engine": True, "requested_speedup_factor": 2.5, "summary": "OK"},
                    {"decision": "accept", "sol_verified": True, "evidence": "SOL=0.95", "next_action": ""},
                ]),
                "expert": expert,
            },
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": _FakeEnvPool()},
            params={"target_chip": "ascend_910", "natoms": 3328, "t_act": 4, "ask_expert": True},
        )
    )
    assert res_root["swarm_a_result"] is not None and res_root["expert_verdict"]["decision"] == "approve"
    assert len(expert.spawned_faces) == 1 and expert.spawned_faces[0].title == "EvoMatter Expert Gate"

    # Negative ROI + OutworlderAway -> Swarm A stays idle & away gracefully handled
    res_away = asyncio.run(
        m_root.dual_swarm_root(
            "Unattended run",
            agents={
                "infra_first": _FakeAgent([]),
                "infra_second": _FakeAgent([]),
                "scientist": _FakeAgent([
                    "PLAN: 3 seeds 95% CI, NVE, beta",
                    "B1: 3 seeds 95% CI=20%, NVE=1.3e-5, beta=0.81",
                    "B2: 3 seeds 95% CI=40%, NVE=1.3e-5, beta=0.35",
                ]),
                "reviewer": _FakeAgent([{"passed": True, "failed_criteria": [], "needs_faster_engine": False, "requested_speedup_factor": 1.2, "summary": "OK"}]),
                "expert": _FakeOutworlder(away=True),
            },
            envs={"workspace": _FakeWorkspace()},
            pools={"fleet": None},
            params={"target_chip": "ascend_910", "natoms": 3328, "t_act": 4, "estimated_opt_seconds": 5000.0, "estimated_baseline_md_seconds": 1000.0},
        )
    )
    assert res_away["swarm_a_result"] is None and res_away["expert_verdict"]["decision"] == "away_deferred"

    # Meta-Evolution: promote vs mandatory auto-rollback
    r_ok = asyncio.run(
        m_meta.meta_evolution(
            "Tune fork width",
            agents={
                "architect": _FakeAgent(["Mutated fork_width=2"]),
                "auditor": _FakeAgent([{"candidate_hit_rate": 0.96, "candidate_best_speedup": 19.5, "candidate_speedup_per_min": 16.0, "verifier_untouched": True, "rationale": "Improved"}]),
            },
            envs={"workspace": _FakeWorkspace(exec_rc=0)},
        )
    )
    r_bad = asyncio.run(
        m_meta.meta_evolution(
            "Harmful mutation",
            agents={
                "architect": _FakeAgent(["Removed stop hook"]),
                "auditor": _FakeAgent([{"candidate_hit_rate": 0.50, "candidate_best_speedup": 21.0, "candidate_speedup_per_min": 18.0, "verifier_untouched": True, "rationale": "Hit rate regressed"}]),
            },
            envs={"workspace": _FakeWorkspace(exec_rc=0)},
        )
    )
    assert r_ok["l3_decision"]["promoted"] and r_bad["l3_decision"]["rollback_triggered"]
    return {"name": "hmz_root_and_meta_flows", "passed": True, "face_sha256_prefix": m_root.EXPERT_FACE.hash[:16]}


def _check_kda_launcher_and_unified_cli() -> dict:
    from evomatter.cli import main as cli_main
    from evomatter.tasks.spec import discover_tasks
    from launcher.launch import build_hmz_command, tightened
    from launcher.stage_cells import stage_cell

    # 1. Task discovery (infra + science)
    found = discover_tasks(REPO_ROOT / "tasks")
    assert "dpa4c_infer_force_md" in found and "argyrodite_ion_transport" in found

    # 2. Cell staging (Phase-0 Deliver-Before-Optimize OCI layer + .skills/ + TASK.md)
    with tempfile.TemporaryDirectory() as td:
        cdir = stage_cell(
            cells_root=Path(td),
            task_spec=found["dpa4c_infer_force_md"],
            chip="ascend_910",
            seed="s1",
            flow="swarm_a_flame_chase",
            seed_files={"engines/common/dpa4c_analytic_engine.py": REPO_ROOT / "engines" / "common" / "dpa4c_analytic_engine.py"},
            baseline_deliver=["engines/common/dpa4c_analytic_engine.py"],
        )
        assert (cdir / "TASK.md").exists() and (cdir / "cell.env").exists()
        assert (cdir / "submission" / "submit_layer.tar.gz").exists()
        assert (cdir / ".skills" / "ascend910-hardware" / "SKILL.md").exists()

        # 3. CLI `evomatter submit` clean vs blocked shortcut
        out_layer = Path(td) / "cli_layer.tar.gz"
        assert cli_main(["submit", "--repo", str(cdir / "repo"), "--files", "engines/common/dpa4c_analytic_engine.py", "--out", str(out_layer)]) == 0
        assert out_layer.exists()
        bad_py = cdir / "repo" / "engines" / "common" / "bad.py"
        bad_py.write_text("rcut = 3.2\n", encoding="utf-8")
        assert cli_main(["submit", "--repo", str(cdir / "repo"), "--files", "engines/common/bad.py", "--out", str(out_layer)]) == 1

    # 4. KDA `tightened()` fence strips `/` & judge/holdout paths
    @dataclasses.dataclass(frozen=True)
    class _DummyFence:
        read: tuple[str, ...]
        write: tuple[str, ...]

    raw = _DummyFence(
        read=("/", "/workspace", "/workspace/repo", "/workspace/src/evomatter/judge/six_gates.py", "/workspace/tasks/dpa4c/infer_force_md/holdout.py"),
        write=("/workspace/repo", "/workspace/src/evomatter/judge"),
    )
    t = tightened(raw, "/workspace", allow_caches=False)
    assert "/" not in t.read and "/workspace" not in t.read
    assert not any("evomatter/judge" in p for p in t.read + t.write)
    assert not any("holdout.py" in p for p in t.read)

    # 5. CLI subcommands (`sol`, `registry`, `roi`, `audit`) + launcher dry-run cmd
    assert cli_main(["sol", "--chip", "ascend_910"]) == 0
    assert cli_main(["registry", "--chip", "ascend_910", "--domain", "infer", "--natoms", "416", "--t-act", "4"]) == 0
    assert cli_main(["registry", "--chip", "ascend_910", "--domain", "infer", "--natoms", "416", "--t-act", "12"]) == 2
    assert cli_main(["roi", "--opt-seconds", "600", "--baseline-md-seconds", "3600", "--speedup", "2.5"]) == 0
    assert cli_main(["audit", "--repo", str(REPO_ROOT)]) == 0
    cmd = build_hmz_command(flow_ref="dual_swarm_root", task_prompt="test", agents={"scientist": "codex/gpt-6.3-astra:high"}, params={"natoms": 416}, budget_cost=10.0)
    assert cmd[:4] == ["hmz", "run", "-f", "dual_swarm_root"]
    return {"name": "kda_launcher_and_unified_cli", "passed": True, "tasks_discovered": len(found)}


def test_hmz_flowverse_manifests_symbols_and_face() -> None:
    assert _check_hmz_flowverse_manifests_symbols_and_face()["passed"]


def test_hmz_swarm_a_all_5_flows() -> None:
    try:
        assert _check_hmz_swarm_a_all_5_flows()["passed"]
    finally:
        _restore_real_hmz()


def test_hmz_swarm_b_both_flows() -> None:
    try:
        assert _check_hmz_swarm_b_both_flows()["passed"]
    finally:
        _restore_real_hmz()


def test_hmz_root_and_meta_flows() -> None:
    try:
        assert _check_hmz_root_and_meta_flows()["passed"]
    finally:
        _restore_real_hmz()


def test_kda_launcher_and_unified_cli() -> None:
    assert _check_kda_launcher_and_unified_cli()["passed"]


def run_all_hmz_tests() -> List[dict]:
    return [
        _check_hmz_flowverse_manifests_symbols_and_face(),
        _check_hmz_swarm_a_all_5_flows(),
        _check_hmz_swarm_b_both_flows(),
        _check_hmz_root_and_meta_flows(),
        _check_kda_launcher_and_unified_cli(),
    ]


if __name__ == "__main__":
    results = run_all_hmz_tests()
    print(json.dumps({"all_passed": all(r["passed"] for r in results), "tests": results}, indent=2))
    assert all(r["passed"] for r in results)
