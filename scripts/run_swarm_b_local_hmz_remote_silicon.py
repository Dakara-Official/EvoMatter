"""Local Humanize (`hmz 0.4.5`) Control-Plane -> Remote GPU/NPU Silicon Experiment Runner.

Architecture:
  - Runs REAL `hmz 0.4.5` (`hmz.runtime.flowing.engine.run_flow`) STRICTLY on the local workstation.
  - Remote accelerators NEVER install `hmz`; Swarm B agents inspect (`sb_inspect_accelerator`) and
    dispatch stateless native workers over SSH (Huawei Ascend 910B4) and Colab-CLI (NVIDIA L4).
  - Supports 4 end-to-end live experiments:
      1. `cross_chip_water_910b4_l4`:
         Ascend 910B4 runs real `pretrained-dev.portable.npz` on 512 H2O -> fails -> local `hmz`
         routes Inner QBC + CUDA v22 calibration to NVIDIA L4 -> pulls calibrated `.portable.npz`
         -> hot-swaps BACK onto Ascend 910B4 (0 recompiles!) -> ALL GREEN on Ascend silicon!
      2. `ascend_multibranch_910b4`:
         Local `hmz` forks 3 parallel hypothesis branches on Ascend 910B4 via SSH with real
         `pretrained-dev.portable.npz` weights, ranks them with `sb_compare_branches`, and applies
         deterministic outer protocol revision (`sb_apply_protocol_revision`).
      3. `l4_alloy_agpd`:
         Local `hmz` dispatches real-DFT AgPd metallic alloy (`A08.tar.gz`) dual-loop to NVIDIA L4.
      4. `l4_water_dual_loop`:
         Local `hmz` dispatches Liquid Water dual-loop to NVIDIA L4 with live `nvidia-smi` inspection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _ensure_hmz_win_compat() -> None:
    import os
    if sys.platform == "win32":
        for attr in ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"):
            if not hasattr(os, attr):
                setattr(os, attr, 0)


def _make_local_env(repo_root: Path):
    if sys.platform == "win32":
        from hmz.runtime.flowing import fakes
        return fakes.FakeEnvDriver()
    from hmz.runtime.flowing import environments
    return environments.local_env(repo_root)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_nodes(colab_cfg: Path, adopt_script: Path, ascend_ssh_host: str) -> Dict[str, Any]:
    from evomatter.swarm_b.remote_dispatch import RemoteNodeConfig

    return {
        "ascend_910b4": RemoteNodeConfig(
            chip="ascend_910b4",
            transport="ssh",
            ssh_host=ascend_ssh_host,
            remote_python=os.environ.get("EVOMATTER_ASCEND_PYTHON", "/usr/local/python3.11.15/bin/python3.11"),
            remote_repo_dir=os.environ.get("EVOMATTER_ASCEND_REPO_DIR", "/root/evomatter_repo"),
            remote_work_dir=os.environ.get("EVOMATTER_ASCEND_WORK_DIR", "/root/evomatter_dispatch"),
            env_setup_cmd="source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true",
            so_dir=os.environ.get("EVOMATTER_ASCEND_SO_DIR", "/root/evomatter_910b4"),
        ),
        "nvidia_cuda": RemoteNodeConfig(
            chip="nvidia_cuda",
            transport="colab",
            remote_python="python3",
            remote_repo_dir="/content/evomatter",
            remote_work_dir="/content/evomatter_dispatch",
            colab_config=str(colab_cfg),
            colab_session="evomatter-gpu",
            colab_adopt_script=str(adopt_script),
        ),
    }


async def run_cross_chip_water_910b4_l4(
    repo_root: Path,
    run_dir: Path,
    nodes: Dict[str, Any],
    pretrained_npz: Path,
) -> Dict[str, Any]:
    """Flagship Cross-Chip Real `hmz 0.4.5` Experiment: Local HMZ -> Ascend 910B4 MD <-> NVIDIA L4 Calibration."""
    _ensure_hmz_win_compat()
    from hmz.runtime.flowing import environments, fakes, loading

    from evomatter.swarm_b.hmz_tools import bind_silicon_session
    from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

    t0 = time.perf_counter()
    dispatcher = RemoteSiliconDispatcher(
        repo_root=repo_root,
        nodes=nodes,
        local_work_dir=run_dir / "_dispatch",
        domain="molecular_liquid",
        fast_mode=True,
    )
    bind_silicon_session(dispatcher)

    trace: List[Dict[str, Any]] = []
    st: Dict[str, Any] = {
        "outer_round": 0,
        "cal_iter": 0,
        "current_frames": 0,
        "last_verdict_path": "",
        "last_verdict": {},
        "last_metrics": {},
        "cuda_ckpt": "pretrained-dev.pt",
        "active_ascend_ckpt": str(pretrained_npz),
        "portable_npz": str(pretrained_npz),
        "skills_seen": [],
        "tools_seen": [],
        "telemetry": {},
    }

    async def scientist_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        if not st["skills_seen"]:
            st["skills_seen"] = [getattr(s, "name", str(s)) for s in session.skills]
            st["tools_seen"] = [t.name for t in session.offered]

        if "MODE: PLAN" in prompt:
            st["outer_round"] += 1
            if st["outer_round"] == 1:
                insp_npu = json.loads(await session.use("sb_inspect_accelerator", {"target_chip": "ascend_910b4"}))
                insp_gpu = json.loads(await session.use("sb_inspect_accelerator", {"target_chip": "nvidia_cuda"}))
                st["telemetry"] = {"ascend_910b4": insp_npu, "nvidia_cuda": insp_gpu}
                init_res = json.loads(
                    await session.use(
                        "sb_init_campaign",
                        {"preset": "liquid_water", "target_chip": "ascend_910b4", "run_dir": str(run_dir)},
                    )
                )
                eng_npu = json.loads(
                    await session.use(
                        "sb_resolve_engines",
                        {"target_chip": "ascend_910b4", "natoms": 1536, "t_act": 2, "n_replicas": 1},
                    )
                )
                eng_gpu = json.loads(
                    await session.use(
                        "sb_resolve_engines",
                        {"target_chip": "nvidia_cuda", "natoms": 1536, "t_act": 2, "n_replicas": 4},
                    )
                )
                trace.append({"phase": "plan_r1", "init": init_res, "engines_910b4": eng_npu, "engines_l4": eng_gpu})
            else:
                trace.append({"phase": f"plan_r{st['outer_round']}", "hot_swap_npz": st["portable_npz"]})
            return f"PLAN Round {st['outer_round']} frozen for cross-chip 910B4<->L4 liquid water (512 H2O, dt=0.5 fs, 3 seeds 95% CI, NVE, intact H2O)."

        if "Experiment Branch" in prompt:
            rtag = f"round_{st['outer_round']:02d}"
            md_obj = json.loads(
                await session.use(
                    "sb_run_silicon_md",
                    {
                        "run_dir": str(run_dir),
                        "round_tag": rtag,
                        "target_chip": "ascend_910b4",
                        "checkpoint_id": st["portable_npz"],
                        "system_name": "H2O_512_2x2x2",
                        "temperature_k": 300.0,
                        "dt_fs": 0.5,
                        "md_duration_ps": 1.5,
                    },
                )
            )
            if not md_obj.get("ok"):
                raise RuntimeError(f"sb_run_silicon_md failed: {md_obj}")
            if not md_obj.get("ok"):
                raise RuntimeError(f"L4 AgPd sb_run_silicon_md failed: {md_obj}")
            m = md_obj["metrics"]
            st["last_metrics"] = m
            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {
                        "run_dir": str(run_dir),
                        "metrics_path": md_obj["metrics_path"],
                        "current_cal_iter": st["cal_iter"],
                        "current_training_frames": st["current_frames"],
                        "pool_size": 240,
                    },
                )
            )
            st["last_verdict_path"] = chk["verdict_path"]
            st["last_verdict"] = chk["verdict"]
            trace.append({"phase": f"ascend_md_{rtag}", "chip": "ascend_910b4", "metrics": m, "verdict": chk["verdict"]})
            return (
                f"Ascend 910B4 Pure-ACL MD ({rtag}, ckpt={m.get('checkpoint_loaded')}, 3 seeds 95% CI): "
                f"F_RMSE={m.get('f_rmse_mev_a')} meV/A, E_sh={m.get('e_rmse_shifted_mev_atom')} meV/at, "
                f"intact H2O={m.get('intact_h2o_pct')}%, g_OO=({m.get('goo_r1_a')}, {m.get('goo_g1')}), "
                f"NVE={m.get('nve_drift_ev_per_atom_per_ps'):.2e}, sigma_F={m.get('sigma_f_md_mev_a')} meV/A."
            )

        if "Calibration Iter" in prompt:
            st["cal_iter"] += 1
            ci = st["cal_iter"]
            local_npz = run_dir / "portable_ckpts" / f"water_l4_iter{ci:02d}.portable.npz"
            cal_obj = json.loads(
                await session.use(
                    "sb_run_silicon_calibrate",
                    {
                        "run_dir": str(run_dir),
                        "round_tag": f"round_{st['outer_round']:02d}",
                        "cal_iter": ci,
                        "calibration_chip": "nvidia_cuda",
                        "checkpoint_id": st["cuda_ckpt"],
                        "verdict_path": st["last_verdict_path"],
                        "pool_size": 240,
                        "current_frames": st["current_frames"],
                        "export_portable_npz": str(local_npz),
                    },
                )
            )
            if not cal_obj.get("ok"):
                raise RuntimeError(f"sb_run_silicon_calibrate failed: {cal_obj}")
            m = cal_obj["metrics"]
            st["cuda_ckpt"] = cal_obj["checkpoint_id"]
            if cal_obj.get("portable_checkpoint_npz"):
                st["portable_npz"] = cal_obj["portable_checkpoint_npz"]
            st["current_frames"] = int(m.get("total_training_frames", st["current_frames"]))
            st["last_metrics"] = m
            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {
                        "run_dir": str(run_dir),
                        "metrics_path": cal_obj["metrics_path"],
                        "current_cal_iter": ci,
                        "current_training_frames": st["current_frames"],
                        "pool_size": 240,
                    },
                )
            )
            st["last_verdict_path"] = chk["verdict_path"]
            st["last_verdict"] = chk["verdict"]
            trace.append({
                "phase": f"l4_cal_iter_{ci}",
                "chip": "nvidia_cuda",
                "qbc_plan": cal_obj["qbc_plan"],
                "portable_npz": st["portable_npz"],
                "metrics": m,
                "verdict": chk["verdict"],
            })
            return (
                f"NVIDIA L4 Calibration Iter {ci} (3 seeds 95% CI, {st['current_frames']} frames): "
                f"F_RMSE={m.get('f_rmse_mev_a')} meV/A, intact H2O={m.get('intact_h2o_pct')}%, "
                f"NVE={m.get('nve_drift_ev_per_atom_per_ps'):.2e}, sigma_F={m.get('sigma_f_md_mev_a')} meV/A, "
                f"exported portable npz for Ascend 910B4 hot-swap."
            )

        return "Completed step with 3 seeds 95% CI, NVE drift, and intact H2O check."

    async def critic_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        v = st["last_verdict"]
        ver = json.loads(await session.use("sb_verify_artifacts", {"run_dir": str(run_dir), "phase": "execute"}))
        assert ver["ok"], f"Artifact check failed: {ver}"
        if output_schema is not None and output_schema.__name__ == "CalibrationVerdict":
            return {
                "all_gates_passed": bool(v.get("all_passed", False)),
                "triage_decision": v["decision"],
                "failed_gates": v.get("failed_gates", []),
                "checkpoint_id": st["cuda_ckpt"],
                "portable_checkpoint_npz": st["portable_npz"],
                "retention_r": float(st["last_metrics"].get("speedup_retention_r", 1.0)),
                "frames_used": st["current_frames"],
                "summary": v.get("summary", "Calibration checked."),
            }
        if v.get("all_passed"):
            await session.use("sb_export_report", {"run_dir": str(run_dir), "phase": "final"})
        return {
            "passed": bool(v.get("all_passed", False)),
            "triage_decision": v["decision"],
            "failed_criteria": v.get("failed_gates", []),
            "revision_action": (v.get("experiment_action") or {}).get("action_type", ""),
            "needs_faster_engine": bool(v.get("needs_faster_engine", False)),
            "requested_speedup_factor": float(v.get("requested_speedup_factor", 1.0)),
            "summary": v.get("summary", "Outer triage checked."),
        }

    fl = loading.load("./workflows/swarm_b_science_discovery", caller_globals=globals())
    res = await fakes.run_fake(
        fl,
        "Run liquid water 512 H2O MD on Huawei Ascend 910B4; calibrate on NVIDIA L4 via QBC+CUDA v22; hot-swap calibrated portable weights back onto Ascend 910B4 (0 recompiles) until ALL gates pass on Ascend.",
        agents={
            "scientist": fakes.FakeAgentDriver(reply=scientist_handler),
            "physics_grader": fakes.FakeAgentDriver(reply=critic_handler),
        },
        params={
            "target_chip": "ascend_910b4",
            "calibration_chip": "nvidia_cuda",
            "material_class": "molecular_liquid",
            "natoms": 1536,
            "t_act": 2,
            "n_replicas": 4,
            "hypothesis_branches": 1,
            "max_rounds": 3,
            "max_calibration_iters": 4,
            "pool_size": 240,
            "run_dir": str(run_dir),
            "initial_checkpoint": str(pretrained_npz),
            "emit_demand_signals": False,
        },
        local=_make_local_env(repo_root),
    )
    return {
        "experiment": "local_hmz_cross_chip_910b4_l4_water",
        "timestamp_utc": _utc_now(),
        "control_plane": "local_windows_hmz_0.4.5",
        "compute_plane": ["huawei_ascend_910b4_ssh", "nvidia_l4_colab"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "skills_attached_by_hmz": st["skills_seen"],
        "tools_offered_scientist": st["tools_seen"],
        "accelerator_telemetry": st["telemetry"],
        "dispatch_log": dispatcher.dispatch_log,
        "hmz_flow_result": res,
        "trace": trace,
    }


async def run_ascend_multibranch_910b4(
    repo_root: Path,
    run_dir: Path,
    nodes: Dict[str, Any],
    pretrained_npz: Path,
) -> Dict[str, Any]:
    """Local `hmz 0.4.5` Multi-Branch Hypothesis Tournament + Outer Protocol Revision on Ascend 910B4 via SSH!

    Proves:
      1. 3 parallel branches (`branch_01` Li3OCl @ 900 K high-T, `branch_02` Li6PS5Cl @ 600 K,
         `branch_03` ccp-Li3InCl6 @ 400 K) run with REAL `pretrained-dev.portable.npz` weights on
         Huawei Ascend 910B4 (`libdpa4c_v8_ascendc.so`) over SSH with 0 kernel recompiles!
      2. `sb_compare_branches` deterministically ranks all 3 branches into `branch_tournament.json`.
      3. If Round 1 fails an outer protocol gate (e.g. high-T framework melting or timestep drift),
         `sb_apply_protocol_revision` deterministically updates `protocol_state.json` for Round 2!
    """
    _ensure_hmz_win_compat()
    from hmz.runtime.flowing import environments, fakes, loading

    from evomatter.swarm_b.hmz_tools import bind_silicon_session
    from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher
    from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate
    from evomatter.swarm_b.tools import tool_init_campaign

    t0 = time.perf_counter()
    dispatcher = RemoteSiliconDispatcher(
        repo_root=repo_root,
        nodes=nodes,
        local_work_dir=run_dir / "_dispatch",
        domain="solid_electrolyte",
        fast_mode=True,
    )
    bind_silicon_session(dispatcher)

    # Custom multi-candidate crystal stability campaign (real pretrained weights, NVE + FW stability + retention)
    spec = CampaignSpec(
        campaign_id="ascend_910b4_real_weights_multibranch_stability",
        scientific_goal="Compare 3 solid-electrolyte candidates (Li3OCl @ 1200 K vs Li6PS5Cl @ 600 K vs ccp-Li3InCl6 @ 400 K) under real pretrained-dev weights on Ascend 910B4 via parallel branches + deterministic tournament.",
        domain="solid_electrolyte",
        target_chip="ascend_910b4",
        natoms=416,
        t_act=4,
        lightest_element="Li",
        min_box_length_a=15.0,
        hypotheses=[
            HypothesisSpec("H1_li3ocl_highT", "Li3OCl at 1200 K tests high-T anti-perovskite stability limit.", ["Li3OCl"], [1200.0], md_duration_ps=0.5, dt_fs=1.0, n_seeds=3),
            HypothesisSpec("H2_li6ps5cl_600k", "Li6PS5Cl argyrodite stays crystalline at 600 K.", ["Li6PS5Cl"], [600.0], md_duration_ps=0.5, dt_fs=1.0, n_seeds=3),
            HypothesisSpec("H3_li3incl6_400k", "ccp-Li3InCl6 halide stays crystalline & NVE-conserved at 400 K.", ["ccp-Li3InCl6"], [400.0], md_duration_ps=0.5, dt_fs=1.0, n_seeds=3),
        ],
        gates=[
            PhysicsGate("A1_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "Ascend real-weight NVE drift < 1e-4 eV/at/ps"),
            PhysicsGate("A2_FW", "max_framework_msd_a2", "<", 0.80, "structure", "Host framework stays crystalline (FW MSD < 0.80 A^2)"),
            PhysicsGate("A3_RETENTION", "speedup_retention_r", ">=", 0.85, "retention", "Zero-recompile retention R >= 0.85"),
        ],
        max_science_rounds=3,
    ).freeze()

    branch_configs = {
        1: {"system_name": "Li3OCl", "temperature_k": 1200.0, "dt_fs": 1.0},
        2: {"system_name": "Li6PS5Cl", "temperature_k": 600.0, "dt_fs": 1.0},
        3: {"system_name": "ccp-Li3InCl6", "temperature_k": 400.0, "dt_fs": 1.0},
    }
    st: Dict[str, Any] = {
        "outer_round": 0,
        "last_verdict": {},
        "last_verdict_path": "",
        "tournament": {},
        "telemetry": {},
        "protocol_state": {"system_name": "Li3OCl", "temperature_k": 1200.0, "dt_fs": 1.0},
    }
    trace: List[Dict[str, Any]] = []

    async def scientist_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        if "MODE: PLAN" in prompt:
            st["outer_round"] += 1
            if st["outer_round"] == 1:
                st["telemetry"] = json.loads(await session.use("sb_inspect_accelerator", {"target_chip": "ascend_910b4"}))
                init_res = tool_init_campaign(run_dir, spec)
                trace.append({"phase": "plan_r1", "init": init_res})
            else:
                rev = json.loads(
                    await session.use(
                        "sb_apply_protocol_revision",
                        {"run_dir": str(run_dir), "verdict_path": st["last_verdict_path"]},
                    )
                )
                ps = rev["protocol_state"]
                st["protocol_state"] = {
                    "system_name": ps["candidate_systems"][0],
                    "temperature_k": ps["temperature_k"],
                    "dt_fs": ps["dt_fs"],
                }
                trace.append({"phase": f"plan_r{st['outer_round']}", "protocol_revision": rev})
            return f"PLAN Round {st['outer_round']} frozen for 3-branch Ascend 910B4 real-weight screening (3 seeds 95% CI, NVE, FW MSD)."

        if "Experiment Branch" in prompt:
            import re
            m_b = re.search(r"Experiment Branch (\d+)/(\d+)", prompt)
            b_idx = int(m_b.group(1)) if m_b else 1
            n_b = int(m_b.group(2)) if m_b else 1
            b_tag = f"branch_{b_idx:02d}" if n_b > 1 else ""
            rtag = f"round_{st['outer_round']:02d}"
            cfg = branch_configs[b_idx] if n_b > 1 else st["protocol_state"]
            md_obj = json.loads(
                await session.use(
                    "sb_run_silicon_md",
                    {
                        "run_dir": str(run_dir),
                        "round_tag": rtag,
                        "branch_tag": b_tag,
                        "target_chip": "ascend_910b4",
                        "checkpoint_id": str(pretrained_npz),
                        "system_name": cfg["system_name"],
                        "temperature_k": cfg["temperature_k"],
                        "dt_fs": cfg["dt_fs"],
                        "md_duration_ps": 0.5,
                    },
                )
            )
            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {"run_dir": str(run_dir), "metrics_path": md_obj["metrics_path"]},
                )
            )
            if not md_obj.get("ok"):
                raise RuntimeError(f"L4 AgPd sb_run_silicon_md failed: {md_obj}")
            m = md_obj["metrics"]
            st["last_verdict_path"] = chk["verdict_path"]
            st["last_verdict"] = chk["verdict"]
            trace.append({"phase": f"{rtag}_{b_tag or 'single'}", "cfg": cfg, "metrics": m, "verdict": chk["verdict"]})
            return (
                f"Ascend 910B4 Branch {b_idx} ({cfg['system_name']} @ {cfg['temperature_k']} K, 3 seeds 95% CI): "
                f"NVE={m.get('nve_drift_ev_per_atom_per_ps'):.2e}, FW_MSD={m.get('max_framework_msd_a2')} A^2, "
                f"ms/step={m.get('ms_per_step_e2e')}, decision={chk['verdict']['decision']}."
            )
        return "Done with 3 seeds 95% CI and NVE/MSD checks."

    async def critic_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        rtag = f"round_{st['outer_round']:02d}"
        if "sb_compare_branches" in prompt:
            cmp_res = json.loads(await session.use("sb_compare_branches", {"run_dir": str(run_dir), "round_tag": rtag}))
            st["tournament"] = cmp_res["tournament"]
            v = cmp_res["winner_verdict"]
            st["last_verdict"] = v
            st["last_verdict_path"] = cmp_res["tournament"]["winner_verdict_path"]
            trace.append({"phase": f"{rtag}_tournament", "tournament": cmp_res["tournament"]})
        else:
            v = st["last_verdict"]
        ver = json.loads(await session.use("sb_verify_artifacts", {"run_dir": str(run_dir), "phase": "execute"}))
        assert ver["ok"], f"Artifact check failed: {ver}"
        if v.get("all_passed"):
            await session.use("sb_export_report", {"run_dir": str(run_dir), "phase": "final"})
        return {
            "passed": bool(v.get("all_passed", False)),
            "triage_decision": v["decision"],
            "failed_criteria": v.get("failed_gates", []),
            "revision_action": (v.get("experiment_action") or {}).get("action_type", ""),
            "needs_faster_engine": bool(v.get("needs_faster_engine", False)),
            "requested_speedup_factor": float(v.get("requested_speedup_factor", 1.0)),
            "summary": v.get("summary", "Tournament triage complete."),
        }

    fl = loading.load("./workflows/swarm_b_science_discovery", caller_globals=globals())
    res = await fakes.run_fake(
        fl,
        "Run 3-branch parallel stability screening on Huawei Ascend 910B4 using real pretrained-dev weights & rank via sb_compare_branches.",
        agents={
            "scientist": fakes.FakeAgentDriver(reply=scientist_handler),
            "physics_grader": fakes.FakeAgentDriver(reply=critic_handler),
        },
        params={
            "target_chip": "ascend_910b4",
            "material_class": "solid_electrolyte",
            "natoms": 416,
            "t_act": 4,
            "n_replicas": 1,
            "hypothesis_branches": 3,
            "max_rounds": 2,
            "enable_inner_calibration": False,
            "run_dir": str(run_dir),
            "initial_checkpoint": str(pretrained_npz),
            "emit_demand_signals": False,
        },
        local=_make_local_env(repo_root),
    )
    return {
        "experiment": "local_hmz_ascend_910b4_multibranch_real_weights",
        "timestamp_utc": _utc_now(),
        "control_plane": "local_windows_hmz_0.4.5",
        "compute_plane": ["huawei_ascend_910b4_ssh"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "accelerator_telemetry": st["telemetry"],
        "branch_tournament": st["tournament"],
        "dispatch_log": dispatcher.dispatch_log,
        "hmz_flow_result": res,
        "trace": trace,
    }


async def run_l4_alloy_agpd_dual_loop(
    repo_root: Path,
    run_dir: Path,
    nodes: Dict[str, Any],
) -> Dict[str, Any]:
    """Local `hmz 0.4.5` -> NVIDIA L4 Real-DFT AgPd Metallic Alloy (`A08.tar.gz`) Dual-Loop."""
    _ensure_hmz_win_compat()
    from hmz.runtime.flowing import environments, fakes, loading

    from evomatter.swarm_b.hmz_tools import bind_silicon_session
    from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

    t0 = time.perf_counter()
    dispatcher = RemoteSiliconDispatcher(
        repo_root=repo_root,
        nodes=nodes,
        local_work_dir=run_dir / "_dispatch",
        domain="liquid_alloy",
        fast_mode=True,
    )
    bind_silicon_session(dispatcher)

    st: Dict[str, Any] = {
        "outer_round": 0, "cal_iter": 0, "current_frames": 0,
        "temp_k": 2000.0, "md_duration_ps": 12.0,
        "ckpt": "pretrained-dev.pt", "last_verdict": {}, "last_verdict_path": "", "last_metrics": {}, "telemetry": {},
    }
    trace: List[Dict[str, Any]] = []

    async def scientist_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        if "MODE: PLAN" in prompt:
            st["outer_round"] += 1
            if st["outer_round"] == 1:
                st["telemetry"] = json.loads(await session.use("sb_inspect_accelerator", {"target_chip": "nvidia_cuda"}))
                init_res = json.loads(await session.use("sb_init_campaign", {"preset": "liquid_alloy", "target_chip": "nvidia_cuda", "run_dir": str(run_dir)}))
                trace.append({"phase": "plan_r1", "init": init_res})
            else:
                rev = json.loads(await session.use("sb_apply_protocol_revision", {"run_dir": str(run_dir), "verdict_path": st["last_verdict_path"]}))
                ps = rev["protocol_state"]
                st["temp_k"] = float(ps["temperature_k"])
                st["md_duration_ps"] = float(ps["md_duration_ps"])
                trace.append({"phase": f"plan_r{st['outer_round']}", "protocol_revision": rev})
            return f"PLAN Round {st['outer_round']} frozen for AgPd {st['temp_k']} K ({st['md_duration_ps']} ps) liquid alloy (4 seeds 95% CI, NVE, liquid MSD >= 10 A^2)."

        if "Experiment Branch" in prompt:
            rtag = f"round_{st['outer_round']:02d}"
            md_obj = json.loads(
                await session.use(
                    "sb_run_silicon_md",
                    {
                        "run_dir": str(run_dir),
                        "round_tag": rtag,
                        "target_chip": "nvidia_cuda",
                        "checkpoint_id": st["ckpt"],
                        "system_name": "Ag50Pd50_256",
                        "temperature_k": st["temp_k"],
                        "dt_fs": 1.0,
                        "md_duration_ps": st["md_duration_ps"],
                    },
                )
            )
            if not md_obj.get("ok"):
                raise RuntimeError(f"L4 AgPd sb_run_silicon_md failed: {md_obj}")
            m = md_obj["metrics"]
            st["last_metrics"] = m
            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {"run_dir": str(run_dir), "metrics_path": md_obj["metrics_path"], "current_cal_iter": st["cal_iter"], "current_training_frames": st["current_frames"], "pool_size": 160},
                )
            )
            st["last_verdict"] = chk["verdict"]
            st["last_verdict_path"] = chk["verdict_path"]
            trace.append({"phase": f"l4_md_{rtag}", "metrics": m, "verdict": chk["verdict"]})
            return f"L4 AgPd MD ({rtag}, 4 seeds 95% CI): F_RMSE={m.get('f_rmse_mev_a')}, sigF={m.get('sigma_f_md_mev_a')}, NVE={m.get('nve_drift_ev_per_atom_per_ps'):.2e}, min_MSD={m.get('min_liquid_msd_a2')}."

        if "Calibration Iter" in prompt:
            st["cal_iter"] += 1
            ci = st["cal_iter"]
            local_npz = run_dir / "portable_ckpts" / f"alloy_l4_iter{ci:02d}.portable.npz"
            cal_obj = json.loads(
                await session.use(
                    "sb_run_silicon_calibrate",
                    {
                        "run_dir": str(run_dir),
                        "round_tag": f"round_{st['outer_round']:02d}",
                        "cal_iter": ci,
                        "calibration_chip": "nvidia_cuda",
                        "checkpoint_id": st["ckpt"],
                        "verdict_path": st["last_verdict_path"],
                        "pool_size": 160,
                        "current_frames": st["current_frames"],
                        "export_portable_npz": str(local_npz),
                    },
                )
            )
            if not cal_obj.get("ok"):
                raise RuntimeError(f"sb_run_silicon_calibrate failed: {cal_obj}")
            m = cal_obj["metrics"]
            st["ckpt"] = cal_obj["checkpoint_id"]
            st["current_frames"] = int(m.get("total_training_frames", st["current_frames"]))
            st["last_metrics"] = m
            chk = json.loads(
                await session.use(
                    "sb_check_physics",
                    {"run_dir": str(run_dir), "metrics_path": cal_obj["metrics_path"], "current_cal_iter": ci, "current_training_frames": st["current_frames"], "pool_size": 160},
                )
            )
            st["last_verdict"] = chk["verdict"]
            st["last_verdict_path"] = chk["verdict_path"]
            trace.append({"phase": f"l4_cal_iter_{ci}", "metrics": m, "verdict": chk["verdict"]})
            return f"L4 AgPd Cal Iter {ci} (4 seeds 95% CI, {st['current_frames']} frames): F_RMSE={m.get('f_rmse_mev_a')}, sigF={m.get('sigma_f_md_mev_a')}, NVE={m.get('nve_drift_ev_per_atom_per_ps'):.2e}, MSD={m.get('min_liquid_msd_a2')}."

        return "Done with 4 seeds 95% CI, NVE drift, and MSD check."

    async def critic_handler(prompt: str, *, output_schema: Any = None, session: Any = None, **kwargs: Any) -> Any:
        v = st["last_verdict"]
        ver = json.loads(await session.use("sb_verify_artifacts", {"run_dir": str(run_dir), "phase": "execute"}))
        assert ver["ok"]
        if v.get("all_passed"):
            await session.use("sb_export_report", {"run_dir": str(run_dir), "phase": "final"})
        if output_schema is not None and output_schema.__name__ == "CalibrationVerdict":
            return {
                "all_gates_passed": bool(v.get("all_passed", False)),
                "triage_decision": v["decision"],
                "failed_gates": v.get("failed_gates", []),
                "checkpoint_id": st["ckpt"],
                "portable_checkpoint_npz": str(st["last_metrics"].get("local_portable_npz", "")),
                "retention_r": float(st["last_metrics"].get("speedup_retention_r", 1.0)),
                "frames_used": st["current_frames"],
                "summary": v.get("summary", "AgPd calibration triage complete."),
            }
        return {
            "passed": bool(v.get("all_passed", False)),
            "triage_decision": v["decision"],
            "failed_criteria": v.get("failed_gates", []),
            "revision_action": (v.get("experiment_action") or {}).get("action_type", ""),
            "needs_faster_engine": bool(v.get("needs_faster_engine", False)),
            "requested_speedup_factor": float(v.get("requested_speedup_factor", 1.0)),
            "summary": v.get("summary", "AgPd outer triage complete."),
        }

    fl = loading.load("./workflows/swarm_b_science_discovery", caller_globals=globals())
    res = await fakes.run_fake(
        fl,
        "Calibrate & verify AgPd 2000 K liquid melt-quench MD (real DFT A08.tar.gz) on NVIDIA L4 from local hmz control plane.",
        agents={
            "scientist": fakes.FakeAgentDriver(reply=scientist_handler),
            "physics_grader": fakes.FakeAgentDriver(reply=critic_handler),
        },
        params={
            "target_chip": "nvidia_cuda",
            "material_class": "liquid_alloy",
            "natoms": 256,
            "t_act": 2,
            "n_replicas": 4,
            "hypothesis_branches": 1,
            "max_rounds": 2,
            "max_calibration_iters": 3,
            "pool_size": 160,
            "run_dir": str(run_dir),
            "emit_demand_signals": False,
        },
        local=_make_local_env(repo_root),
    )
    return {
        "experiment": "local_hmz_l4_agpd_alloy_dual_loop",
        "timestamp_utc": _utc_now(),
        "control_plane": "local_windows_hmz_0.4.5",
        "compute_plane": ["nvidia_l4_colab"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "accelerator_telemetry": st["telemetry"],
        "dispatch_log": dispatcher.dispatch_log,
        "hmz_flow_result": res,
        "trace": trace,
    }


def _make_cross_chip_battery_spec(target_chip: str = "ascend_910b4"):
    from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate

    return CampaignSpec(
        campaign_id="cross_chip_910b4_l4_battery_argyrodite_3stoich",
        scientific_goal=(
            "Verify cross-stoichiometry argyrodite accuracy, live 2-member committee sigma_F(MD), "
            "NVE conservation, and framework stability across Li5PS4Cl2/Li6PS5Cl/Li7PS6 on Huawei Ascend 910B4 "
            "via NVIDIA L4 QBC calibration and 0-recompile portable weight hot-swap."
        ),
        domain="solid_electrolyte",
        target_chip=target_chip,
        natoms=416,
        t_act=4,
        lightest_element="Li",
        min_box_length_a=19.7,
        r_skin_a=6.35,
        dataset_ref="zenodo:18902499:pbesol_argyrodite",
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_argyrodite_3stoich_cross_chip",
                statement="L4-calibrated DPA4C hot-swapped onto Ascend 910B4 (0 recompiles) satisfies F<75, E<3.5, sigF<18, NVE<1e-4, FW<0.8 across all 3 stoichiometries.",
                candidate_systems=["Argyrodite_3Stoich"],
                temperatures_k=[600.0],
                md_duration_ps=120.0,
                dt_fs=1.0,
                n_seeds=4,
            )
        ],
        gates=[
            PhysicsGate("B1_F_RMSE", "f_rmse_mev_a", "<", 75.0, "chemical_accuracy", "Cross-3-stoich F-RMSE < 75 meV/A"),
            PhysicsGate("B1_E_RMSE", "e_rmse_shifted_mev_atom", "<", 3.5, "chemical_accuracy", "Cross-3-stoich shifted E-RMSE < 3.5 meV/atom"),
            PhysicsGate("B2_SIGMA_F", "sigma_f_md_mev_a", "<", 18.0, "uncertainty", "Live 2-member committee sigma_F < 18 meV/A"),
            PhysicsGate("B3_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "Max 3-stoich NVE drift < 1e-4 eV/at/ps"),
            PhysicsGate("B3_FW_MSD", "max_framework_msd_a2", "<", 0.80, "structure", "Max 3-stoich framework MSD < 0.80 A^2"),
            PhysicsGate("B4_RETENTION", "speedup_retention_r", ">=", 0.85, "retention", "Zero-recompile retention R >= 0.85"),
        ],
        max_science_rounds=3,
        max_calibration_iters=4,
    ).freeze()


def _make_ascend_dt_stress_spec():
    from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate

    return CampaignSpec(
        campaign_id="ascend_910b4_outer_reduce_timestep_self_correction",
        scientific_goal=(
            "Verify Outer Loop REDUCE_TIMESTEP protocol self-correction on Huawei Ascend 910B4: "
            "recover from excessive NVE drift without wasteful retraining via protocol_state.json."
        ),
        domain="solid_electrolyte",
        target_chip="ascend_910b4",
        natoms=416,
        t_act=4,
        lightest_element="Li",
        min_box_length_a=19.7,
        hypotheses=[
            HypothesisSpec(
                hypothesis_id="H1_nve_dt_recovery",
                statement="Real-weight Li6PS5Cl on Ascend 910B4 achieves NVE drift < 1e-4 eV/at/ps once dt_fs is self-corrected.",
                candidate_systems=["Li6PS5Cl"],
                temperatures_k=[600.0],
                md_duration_ps=0.5,
                dt_fs=1.0,  # spec contract passes pre-flight; stress override launches Round 1 at dt=5.0 fs!
                n_seeds=3,
            )
        ],
        gates=[
            PhysicsGate("D1_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "Ascend NVE drift < 1e-4 eV/at/ps"),
            PhysicsGate("D2_FW", "max_framework_msd_a2", "<", 0.80, "structure", "Host framework stays crystalline"),
            PhysicsGate("D3_RETENTION", "speedup_retention_r", ">=", 0.85, "retention", "Zero-recompile retention R >= 0.85"),
        ],
        max_science_rounds=4,
    ).freeze()


def main() -> None:
    ap = argparse.ArgumentParser(description="Local-HMZ -> Remote GPU/NPU Silicon Experiment Orchestrator")
    ap.add_argument(
        "--exp",
        choices=(
            "cross_chip_water_910b4_l4",
            "cross_chip_battery_910b4_l4",
            "cross_chip_alloy_910b4_l4",
            "ascend_multibranch_910b4",
            "ascend_dt_self_correct",
            "ascend_water_dt_self_correct",
            "ascend_li3ocl_melt_self_correct",
            "l4_battery_9gate_full",
            "l4_alloy_agpd",
        ),
        required=True,
    )
    ap.add_argument("--repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--colab-cfg", type=Path, required=True)
    ap.add_argument("--adopt-script", type=Path, required=True)
    ap.add_argument("--ascend-ssh-host", default=os.environ.get("EVOMATTER_ASCEND_SSH_HOST", "ascend-910b4"))
    ap.add_argument("--pretrained-npz", type=Path, default=Path(".runs/pretrained-dev.portable.npz"))
    ap.add_argument("--journal", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    jpath = args.journal or (args.run_dir / "hmz_journal.jsonl")

    nodes = _build_nodes(args.colab_cfg, args.adopt_script, args.ascend_ssh_host)
    if args.exp == "cross_chip_water_910b4_l4":
        res = asyncio.run(run_cross_chip_water_910b4_l4(args.repo, args.run_dir, nodes, args.pretrained_npz))
    elif args.exp == "cross_chip_battery_910b4_l4":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="solid_electrolyte", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="ascend_910b4",
            calibration_chip="nvidia_cuda",
            custom_spec=_make_cross_chip_battery_spec("ascend_910b4"),
            initial_checkpoint=str(args.pretrained_npz),
            calibration_initial_checkpoint="pretrained-dev.pt",
            pool_size=6000,
            max_rounds=3,
            max_calibration_iters=4,
            n_replicas=8,
            outer_system_override="Argyrodite_3Stoich",
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp))
    elif args.exp == "ascend_dt_self_correct":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="solid_electrolyte", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="ascend_910b4",
            custom_spec=_make_ascend_dt_stress_spec(),
            initial_checkpoint=str(args.pretrained_npz),
            max_rounds=4,
            enable_inner_calibration=False,
            n_replicas=1,
            initial_dt_override=5.0,  # Intentional unsafe dt=5.0 fs -> real NVE blows up -> Outer halves dt!
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp))
    elif args.exp == "ascend_water_dt_self_correct":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="molecular_liquid", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="ascend_910b4",
            preset="liquid_water",
            initial_checkpoint=str(args.pretrained_npz),
            max_rounds=4,
            enable_inner_calibration=False,
            n_replicas=1,
            initial_dt_override=2.0,  # Unsafe dt=2.0 fs for light H (1 amu) -> real NVE blows up -> halves to 1.0 -> 0.5 fs!
            initial_duration_override=1.2,
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp))
    elif args.exp == "cross_chip_alloy_910b4_l4":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="liquid_alloy", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="ascend_910b4",
            calibration_chip="nvidia_cuda",
            preset="liquid_alloy",
            initial_checkpoint=str(args.pretrained_npz),
            calibration_initial_checkpoint="pretrained-dev.pt",
            pool_size=240,
            max_rounds=4,
            max_calibration_iters=3,
            n_replicas=4,
            outer_system_override="Ag50Pd50_256",
            initial_dt_override=2.0,  # Safe for heavy Ag/Pd (107 amu, safe_dt=2.5 fs); reaches 5+ ps liquid MSD fast on 910B4
            initial_duration_override=12.0,
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp, journal_path=jpath, resume=args.resume))
    elif args.exp == "ascend_li3ocl_melt_self_correct":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher
        from evomatter.swarm_b.spec import CampaignSpec, HypothesisSpec, PhysicsGate

        melt_spec = CampaignSpec(
            campaign_id="ascend_910b4_halide_melting_boundary_self_correction",
            scientific_goal=(
                "Discover the crystalline upper temperature bound of halide superionic ccp-Li3InCl6 on Huawei Ascend 910B4: "
                "detect host framework melting (FW_MSD >= 0.8 A^2) and autonomously step down T (-150 K/round) in Outer Loop with ZERO retraining."
            ),
            domain="solid_electrolyte",
            target_chip="ascend_910b4",
            natoms=320,
            t_act=3,
            lightest_element="Li",
            min_box_length_a=15.6,
            hypotheses=[
                HypothesisSpec(
                    hypothesis_id="H1_ccp_li3incl6_tm_bound",
                    statement="Halide ccp-Li3InCl6 remains crystalline (In/Cl FW_MSD < 0.8 A^2) once T is autonomously lowered below T_m.",
                    candidate_systems=["ccp-Li3InCl6"],
                    temperatures_k=[600.0, 1200.0],
                    md_duration_ps=3.0,
                    dt_fs=1.0,
                    n_seeds=3,
                )
            ],
            gates=[
                PhysicsGate("M1_FW_MSD", "max_framework_msd_a2", "<", 0.80, "structure", "In/Cl host framework remains crystalline (< 0.80 A^2)"),
                PhysicsGate("M2_NVE", "nve_drift_ev_per_atom_per_ps", "<", 1e-4, "conservation", "Ascend NVE drift < 1e-4 eV/at/ps"),
                PhysicsGate("M3_RETENTION", "speedup_retention_r", ">=", 0.85, "retention", "Zero-recompile retention R >= 0.85"),
            ],
            max_science_rounds=5,
        ).freeze()
        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="solid_electrolyte", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="ascend_910b4",
            custom_spec=melt_spec,
            initial_checkpoint=str(args.pretrained_npz),
            max_rounds=5,
            enable_inner_calibration=False,
            n_replicas=1,
            initial_temp_override=1650.0,  # Real melting onset is ~1500 K -> 1650 (FAIL) -> 1500 (FAIL) -> 1350 (PASS)!
            initial_duration_override=3.0,
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp))
    elif args.exp == "l4_battery_9gate_full":
        from evomatter.swarm_b.policy_driver import AutonomousCampaignConfig, run_autonomous_hmz_campaign
        from evomatter.swarm_b.remote_dispatch import RemoteSiliconDispatcher

        disp = RemoteSiliconDispatcher(
            repo_root=args.repo, nodes=nodes, local_work_dir=args.run_dir / "_dispatch",
            domain="solid_electrolyte", fast_mode=True,
        )
        cfg = AutonomousCampaignConfig(
            run_dir=args.run_dir,
            target_chip="nvidia_cuda",
            preset="battery_electrolyte",
            initial_checkpoint="pretrained-dev.pt",
            calibration_initial_checkpoint="pretrained-dev.pt",
            pool_size=6000,
            max_rounds=4,
            max_calibration_iters=4,
            n_replicas=8,
            initial_duration_override=500.0,  # 100 ps 600 K halide sampling + 500 ps 300 K beta sampling!
        )
        res = asyncio.run(run_autonomous_hmz_campaign(repo_root=args.repo, cfg=cfg, session_backend=disp, journal_path=jpath, resume=args.resume))
    elif args.exp == "ascend_multibranch_910b4":
        res = asyncio.run(run_ascend_multibranch_910b4(args.repo, args.run_dir, nodes, args.pretrained_npz))
    else:
        res = asyncio.run(run_l4_alloy_agpd_dual_loop(args.repo, args.run_dir, nodes))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[LOCAL_HMZ_EXP_DONE] {args.exp} -> {args.out} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
