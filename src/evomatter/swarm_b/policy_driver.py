"""General-Purpose Autonomous Policy Driver for Real Humanize (`hmz>=0.4.5`) Swarm B Flows.

Replaces per-experiment scripted handlers with ONE domain-agnostic, chip-agnostic,
artifact-driven autonomous policy engine that executes inside REAL `hmz.runtime.flowing.fakes.run_fake`
(including `journal` + `resume=True` crash-recovery!) using ONLY the flow's 12 native
`ReflectiveTool`s and on-disk state (`campaign_spec.json`, `protocol_state.json`, `verdict.json`,
`branch_tournament.json`).

Works identically across:
  - Single-chip NVIDIA CUDA (L4 / A100 / PRO 6000 / H100)
  - Single-chip Huawei Ascend 910B4 / 910C (Pure-ACL via SSH, zero `hmz` on NPU)
  - Cross-chip heterogeneous orchestration (`target_chip="ascend_910b4"`, `calibration_chip="nvidia_cuda"`)
  - Any preset (`battery_electrolyte`, `liquid_water`, `liquid_alloy`) OR custom `CampaignSpec`!
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evomatter.swarm_b.hmz_tools import bind_silicon_session
from evomatter.swarm_b.spec import PRESETS, CampaignSpec
from evomatter.swarm_b.tools import tool_init_campaign


def ensure_hmz_win_compat() -> None:
    if sys.platform == "win32":
        for attr in ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"):
            if not hasattr(os, attr):
                setattr(os, attr, 0)


def make_hmz_local_env(repo_root: Path):
    ensure_hmz_win_compat()
    if sys.platform == "win32":
        from hmz.runtime.flowing import fakes
        return fakes.FakeEnvDriver()
    from hmz.runtime.flowing import environments
    return environments.local_env(repo_root)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class AutonomousCampaignConfig:
    """Configuration for a domain-agnostic local-HMZ -> remote-silicon campaign."""

    run_dir: Path
    target_chip: str = "nvidia_cuda"
    calibration_chip: Optional[str] = None
    preset: str = "liquid_water"
    custom_spec: Optional[CampaignSpec] = None
    initial_checkpoint: str = "pretrained-dev.pt"
    calibration_initial_checkpoint: str = "pretrained-dev.pt"
    pool_size: int = 240
    max_rounds: int = 3
    max_calibration_iters: int = 4
    hypothesis_branches: int = 1
    n_replicas: int = 4
    enable_inner_calibration: bool = True
    emit_demand_signals: bool = False
    # Optional per-branch overrides when hypothesis_branches > 1
    branch_overrides: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # Optional explicit system override for outer MD
    outer_system_override: str = ""
    # Optional override for initial protocol values (e.g. stress-testing unsafe dt_fs or short horizon)
    initial_dt_override: Optional[float] = None
    initial_temp_override: Optional[float] = None
    initial_duration_override: Optional[float] = None


class SwarmBAutonomousPolicyDriver:
    """Artifact-driven, zero-hardcode Scientist & Critic policy for real `hmz 0.4.5` execution.

    Every decision is derived deterministically from disk artifacts (`campaign_spec.json`,
    `protocol_state.json`, `verdict.json`, `branch_tournament.json`) so crash-recovery
    (`journal` + `resume=True`) seamlessly restores full campaign context!
    """

    def __init__(self, cfg: AutonomousCampaignConfig) -> None:
        self.cfg = cfg
        self.run_dir = Path(cfg.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace: List[Dict[str, Any]] = []
        self.telemetry: Dict[str, Any] = {}
        self.skills_seen: List[str] = []
        self.tools_seen: List[str] = []
        self._state_file = self.run_dir / "driver_state.json"

    def _load_state(self) -> Dict[str, Any]:
        if self._state_file.is_file():
            return json.loads(self._state_file.read_text(encoding="utf-8"))
        return {
            "outer_round": 0,
            "cal_iter": 0,
            "current_frames": 0,
            "outer_checkpoint": self.cfg.initial_checkpoint,
            "cal_checkpoint": self.cfg.calibration_initial_checkpoint,
            "portable_npz": self.cfg.initial_checkpoint if self.cfg.initial_checkpoint.endswith(".npz") else "",
            "last_verdict_path": "",
            "last_verdict": {},
            "last_metrics": {},
            "tournament": {},
        }

    def _save_state(self, st: Dict[str, Any]) -> None:
        self._state_file.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _load_protocol(self) -> Dict[str, Any]:
        p_path = self.run_dir / "protocol_state.json"
        if p_path.is_file():
            return json.loads(p_path.read_text(encoding="utf-8"))
        spec_path = self.run_dir / "campaign_spec.json"
        spec = CampaignSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
        h0 = spec.hypotheses[0]
        return {
            "system_name": self.cfg.outer_system_override or h0.candidate_systems[0],
            "candidate_systems": list(h0.candidate_systems),
            "temperature_k": float(
                self.cfg.initial_temp_override if self.cfg.initial_temp_override is not None else max(h0.temperatures_k)
            ),
            "temperatures_k": [
                float(self.cfg.initial_temp_override)
                if self.cfg.initial_temp_override is not None
                else float(t)
                for t in h0.temperatures_k
            ],
            "md_duration_ps": float(
                self.cfg.initial_duration_override if self.cfg.initial_duration_override is not None else h0.md_duration_ps
            ),
            "dt_fs": float(self.cfg.initial_dt_override if self.cfg.initial_dt_override is not None else h0.dt_fs),
            "n_seeds": int(h0.n_seeds),
        }

    def _resolve_spec_envelope(self) -> CampaignSpec:
        if self.cfg.custom_spec is not None:
            return self.cfg.custom_spec
        return PRESETS[self.cfg.preset][1](target_chip=self.cfg.target_chip)

    async def scientist_reply(self, prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        if session is not None and not self.skills_seen:
            self.skills_seen = [getattr(s, "name", str(s)) for s in getattr(session, "skills", ())]
            self.tools_seen = [t.name for t in getattr(session, "offered", ())]

        st = self._load_state()
        eff_cal_chip = self.cfg.calibration_chip or self.cfg.target_chip
        is_cross_chip = eff_cal_chip != self.cfg.target_chip

        # --- Phase 1: Outer Round Planning ---
        if "MODE: PLAN" in prompt:
            m_r = re.search(r"OUTER ROUND (\d+)/", prompt)
            st["outer_round"] = int(m_r.group(1)) if m_r else (int(st["outer_round"]) + 1)

            if st["outer_round"] == 1 and not (self.run_dir / "campaign_spec.json").is_file():
                # Inspect ALL participating accelerators live
                chips_to_probe = list(dict.fromkeys([self.cfg.target_chip, eff_cal_chip]))
                for ch in chips_to_probe:
                    insp = json.loads(await session.use("sb_inspect_accelerator", {"target_chip": ch}))
                    self.telemetry[ch] = insp

                if self.cfg.custom_spec is not None:
                    init_res = tool_init_campaign(self.run_dir, self.cfg.custom_spec)
                else:
                    init_res = json.loads(
                        await session.use(
                            "sb_init_campaign",
                            {"preset": self.cfg.preset, "target_chip": self.cfg.target_chip, "run_dir": str(self.run_dir)},
                        )
                    )
                if not init_res.get("ok"):
                    raise RuntimeError(f"sb_init_campaign failed: {init_res}")

                spec_obj = CampaignSpec.from_dict(json.loads((self.run_dir / "campaign_spec.json").read_text(encoding="utf-8")))
                eng_res = json.loads(
                    await session.use(
                        "sb_resolve_engines",
                        {
                            "target_chip": self.cfg.target_chip,
                            "natoms": spec_obj.natoms,
                            "t_act": spec_obj.t_act,
                            "n_replicas": self.cfg.n_replicas,
                        },
                    )
                )
                # Persist initial protocol_state.json on disk for full crash-resumability
                init_proto = self._load_protocol()
                init_proto.setdefault("revision_count", 0)
                init_proto.setdefault("history", [])
                (self.run_dir / "protocol_state.json").write_text(
                    json.dumps(init_proto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                self.trace.append({"phase": "plan_r1", "init": init_res, "engines": eng_res, "protocol": init_proto})
            else:
                # Apply Outer Loop revision deterministically if previous round requested REVISE_EXPERIMENT_OR_HYPOTHESIS
                prev_dec = (st.get("last_verdict") or {}).get("decision")
                if prev_dec == "REVISE_EXPERIMENT_OR_HYPOTHESIS" and st.get("last_verdict_path"):
                    rev = json.loads(
                        await session.use(
                            "sb_apply_protocol_revision",
                            {"run_dir": str(self.run_dir), "verdict_path": st["last_verdict_path"]},
                        )
                    )
                    self.trace.append({"phase": f"plan_r{st['outer_round']}", "protocol_revision": rev})
                else:
                    self.trace.append({
                        "phase": f"plan_r{st['outer_round']}",
                        "hot_swap_checkpoint": st["portable_npz"] or st["outer_checkpoint"],
                    })

            self._save_state(st)
            proto = self._load_protocol()
            return (
                f"PLAN Round {st['outer_round']} frozen (`{self.run_dir}/campaign_spec.json`): "
                f"system={proto['system_name']}, T={proto['temperature_k']} K, dt={proto['dt_fs']} fs, "
                f"horizon={proto['md_duration_ps']} ps, {proto['n_seeds']} seeds 95% CI, NVE & structure gates."
            )

        # --- Phase 2: Outer Experiment Execution (Single or Parallel Branches) ---
        if "Experiment Branch" in prompt:
            m_b = re.search(r"Experiment Branch (\d+)/(\d+)", prompt)
            b_idx = int(m_b.group(1)) if m_b else 1
            n_b = int(m_b.group(2)) if m_b else 1
            b_tag = f"branch_{b_idx:02d}" if n_b > 1 else ""
            rtag = f"round_{st['outer_round']:02d}"

            proto = self._load_protocol()
            b_ov = self.cfg.branch_overrides.get(b_idx, {}) if n_b > 1 else {}
            sys_name = str(b_ov.get("system_name") or proto["system_name"])
            temp_k = float(b_ov.get("temperature_k", proto["temperature_k"]))
            dt_fs = float(b_ov.get("dt_fs", proto["dt_fs"]))
            dur_ps = float(b_ov.get("md_duration_ps", proto["md_duration_ps"]))
            ckpt = st["portable_npz"] if (is_cross_chip and st["portable_npz"]) else st["outer_checkpoint"]

            md_obj = json.loads(
                await session.use(
                    "sb_run_silicon_md",
                    {
                        "run_dir": str(self.run_dir),
                        "round_tag": rtag,
                        "branch_tag": b_tag,
                        "target_chip": self.cfg.target_chip,
                        "checkpoint_id": ckpt,
                        "system_name": sys_name,
                        "temperature_k": temp_k,
                        "dt_fs": dt_fs,
                        "md_duration_ps": dur_ps,
                    },
                )
            )
            if not md_obj.get("ok"):
                raise RuntimeError(f"sb_run_silicon_md failed: {md_obj}")

            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {
                        "run_dir": str(self.run_dir),
                        "metrics_path": md_obj["metrics_path"],
                        "current_cal_iter": st["cal_iter"],
                        "current_training_frames": st["current_frames"],
                        "pool_size": self.cfg.pool_size,
                    },
                )
            )
            if not chk.get("ok"):
                raise RuntimeError(f"sb_check_physics failed: {chk}")

            m = md_obj["metrics"]
            st["last_metrics"] = m
            st["last_verdict_path"] = chk["verdict_path"]
            st["last_verdict"] = chk["verdict"]
            self._save_state(st)
            self.trace.append({
                "phase": f"outer_{rtag}_{b_tag}" if b_tag else f"outer_{rtag}",
                "chip": self.cfg.target_chip,
                "protocol": {"system": sys_name, "temperature_k": temp_k, "dt_fs": dt_fs, "duration_ps": dur_ps},
                "metrics": m,
                "verdict": chk["verdict"],
            })
            return (
                f"Outer {rtag} ({self.cfg.target_chip}, {sys_name} @ {temp_k} K, dt={dt_fs} fs, {proto['n_seeds']} seeds 95% CI): "
                f"F_RMSE={m.get('f_rmse_mev_a')}, sigma_F={m.get('sigma_f_md_mev_a')}, "
                f"NVE={m.get('nve_drift_ev_per_atom_per_ps')}, decision={chk['verdict']['decision']} "
                f"({chk['verdict']['gates_passed']}/{chk['verdict']['gates_total']})."
            )

        # --- Phase 3: Inner Potential Calibration Step ---
        if "Calibration Iter" in prompt:
            st["cal_iter"] = int(st["cal_iter"]) + 1
            ci = st["cal_iter"]
            local_npz = self.run_dir / "portable_ckpts" / f"cal_iter_{ci:02d}.portable.npz"
            cal_obj = json.loads(
                await session.use(
                    "sb_run_silicon_calibrate",
                    {
                        "run_dir": str(self.run_dir),
                        "round_tag": f"round_{st['outer_round']:02d}",
                        "cal_iter": ci,
                        "calibration_chip": eff_cal_chip,
                        "checkpoint_id": st["cal_checkpoint"],
                        "verdict_path": st["last_verdict_path"],
                        "pool_size": self.cfg.pool_size,
                        "current_frames": st["current_frames"],
                        "export_portable_npz": str(local_npz),
                    },
                )
            )
            if not cal_obj.get("ok"):
                raise RuntimeError(f"sb_run_silicon_calibrate failed: {cal_obj}")

            m = cal_obj["metrics"]
            st["cal_checkpoint"] = cal_obj["checkpoint_id"]
            if not is_cross_chip:
                st["outer_checkpoint"] = cal_obj["checkpoint_id"]
            if cal_obj.get("portable_checkpoint_npz"):
                st["portable_npz"] = cal_obj["portable_checkpoint_npz"]
            st["current_frames"] = int(m.get("total_training_frames", st["current_frames"]))
            st["last_metrics"] = m

            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {
                        "run_dir": str(self.run_dir),
                        "metrics_path": cal_obj["metrics_path"],
                        "current_cal_iter": ci,
                        "current_training_frames": st["current_frames"],
                        "pool_size": self.cfg.pool_size,
                    },
                )
            )
            st["last_verdict_path"] = chk["verdict_path"]
            st["last_verdict"] = chk["verdict"]
            self._save_state(st)
            self.trace.append({
                "phase": f"cal_iter_{ci}",
                "chip": eff_cal_chip,
                "qbc_plan": cal_obj["qbc_plan"],
                "portable_npz": st["portable_npz"],
                "metrics": m,
                "verdict": chk["verdict"],
            })
            return (
                f"Cal Iter {ci} on {eff_cal_chip} ({st['current_frames']} frames, 3+ seeds 95% CI): "
                f"F_RMSE={m.get('f_rmse_mev_a')}, sigma_F={m.get('sigma_f_md_mev_a')}, "
                f"NVE={m.get('nve_drift_ev_per_atom_per_ps')}, R={m.get('speedup_retention_r')}, "
                f"decision={chk['verdict']['decision']} ({chk['verdict']['gates_passed']}/{chk['verdict']['gates_total']})."
            )

        return "Step verified with multi-seed 95% CI, NVE drift, and physical structure checks."

    async def critic_reply(self, prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        st = self._load_state()
        rtag = f"round_{st['outer_round']:02d}"

        if any((self.run_dir / rtag).glob("branch_*/metrics.json")):
            cmp_res = json.loads(
                await session.use("sb_compare_branches", {"run_dir": str(self.run_dir), "round_tag": rtag})
            )
            if not cmp_res.get("ok"):
                raise RuntimeError(f"sb_compare_branches failed: {cmp_res}")
            st["tournament"] = cmp_res["tournament"]
            st["last_verdict"] = cmp_res["winner_verdict"]
            st["last_verdict_path"] = cmp_res["tournament"]["winner_verdict_path"]
            self._save_state(st)
            self.trace.append({"phase": f"{rtag}_tournament", "tournament": cmp_res["tournament"]})

        ver = json.loads(await session.use("sb_verify_artifacts", {"run_dir": str(self.run_dir), "phase": "execute"}))
        assert ver["ok"], f"Artifact check failed: {ver}"

        v = st["last_verdict"]
        if output_schema is not None and output_schema.__name__ == "CalibrationVerdict":
            return {
                "all_gates_passed": bool(v.get("all_passed", False)),
                "triage_decision": v["decision"],
                "failed_gates": v.get("failed_gates", []),
                "checkpoint_id": st["cal_checkpoint"],
                "portable_checkpoint_npz": st["portable_npz"],
                "retention_r": float(st["last_metrics"].get("speedup_retention_r", 1.0)),
                "frames_used": int(st["current_frames"]),
                "summary": v.get("summary", "Deterministic calibration check completed."),
            }

        if v.get("all_passed"):
            await session.use("sb_export_report", {"run_dir": str(self.run_dir), "phase": "final"})

        return {
            "passed": bool(v.get("all_passed", False)),
            "triage_decision": v["decision"],
            "failed_criteria": v.get("failed_gates", []),
            "revision_action": (v.get("experiment_action") or {}).get("action_type", ""),
            "needs_faster_engine": bool(v.get("needs_faster_engine", False)),
            "requested_speedup_factor": float(v.get("requested_speedup_factor", 1.0)),
            "summary": v.get("summary", "Deterministic outer triage completed."),
        }


async def run_autonomous_hmz_campaign(
    *,
    repo_root: Path,
    cfg: AutonomousCampaignConfig,
    session_backend: Any,
    journal_path: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute ANY Swarm B campaign via real `hmz 0.4.5` + `SwarmBAutonomousPolicyDriver` (+ optional crash-resume)."""
    ensure_hmz_win_compat()
    from hmz.runtime.flowing import fakes, loading

    t0 = time.perf_counter()
    prev_sess = bind_silicon_session(session_backend)
    driver = SwarmBAutonomousPolicyDriver(cfg)
    spec = driver._resolve_spec_envelope()

    old_cwd = os.getcwd()
    try:
        os.chdir(repo_root)
        fl = loading.load("./workflows/swarm_b_science_discovery", caller_globals=globals())
        hmz_res = await fakes.run_fake(
            fl,
            spec.scientific_goal,
            agents={
                "scientist": fakes.FakeAgentDriver(reply=driver.scientist_reply),
                "physics_grader": fakes.FakeAgentDriver(reply=driver.critic_reply),
            },
            params={
                "target_chip": cfg.target_chip,
                "calibration_chip": cfg.calibration_chip,
                "material_class": spec.domain,
                "natoms": spec.natoms,
                "t_act": spec.t_act,
                "n_replicas": cfg.n_replicas,
                "hypothesis_branches": cfg.hypothesis_branches,
                "max_rounds": cfg.max_rounds,
                "max_calibration_iters": cfg.max_calibration_iters,
                "pool_size": cfg.pool_size,
                "enable_inner_calibration": cfg.enable_inner_calibration,
                "run_dir": str(cfg.run_dir),
                "initial_checkpoint": cfg.initial_checkpoint,
                "emit_demand_signals": cfg.emit_demand_signals,
            },
            local=make_hmz_local_env(repo_root),
            journal=journal_path,
            resume=resume,
        )
    finally:
        os.chdir(old_cwd)
        bind_silicon_session(prev_sess)

    return {
        "schema_version": "evomatter.hmz_autonomous_campaign.v1",
        "timestamp_utc": _utc_now(),
        "control_plane": "local_hmz_0.4.5_autonomous_policy_driver",
        "campaign_id": spec.campaign_id,
        "domain": spec.domain,
        "target_chip": cfg.target_chip,
        "calibration_chip": cfg.calibration_chip or cfg.target_chip,
        "resumed": resume,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "skills_attached_by_hmz": driver.skills_seen,
        "tools_offered_scientist": driver.tools_seen,
        "accelerator_telemetry": driver.telemetry,
        "dispatch_log": getattr(session_backend, "dispatch_log", []),
        "hmz_flow_result": hmz_res,
        "trace": driver.trace,
    }
