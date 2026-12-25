"""Stateless NVIDIA CUDA Compute Worker (ZERO `hmz` required on GPU node!).

Dispatched from the local Humanize (`hmz`) Swarm B control plane over Colab-CLI or SSH.
Supports three independent real-DFT domains on any NVIDIA GPU (L4 / A100 / PRO 6000 / H100):
  - `molecular_liquid`  (Liquid Water H2O-PBE0TS-MD, 512 H2O, H Z=1)
  - `solid_electrolyte` (Argyrodite Li7PS6/Li6PS5Cl/Li5PS4Cl2, Zenodo 18902499 PBEsol)
  - `liquid_alloy`      (AgPd metallic alloy, local real DFT `A08.tar.gz`)

Persists active-learning pool indices & checkpoints inside `--state-dir` across stateless
worker invocations and exports compact ~220 KB portable `.npz` weights (`--export-portable-npz`)
that Huawei Ascend 910B4 (`libdpa4c_v8_ascendc.so`) can hot-swap with ZERO kernel recompilations!
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _bootstrap(repo_root: Path) -> None:
    for rel in ("src", "", "engines/common", "engines/nvidia_cuda", "science/analysis", "science/experiments", "scripts"):
        p = str((repo_root / rel).resolve()) if rel else str(repo_root.resolve())
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)


def _save_state_meta(state_dir: Path, selected_ids: List[List[int]], unlabeled_ids: List[List[int]], baseline_md_ms: Optional[float], last_sigma_per_tag: Dict[str, float]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "selected_ids": selected_ids,
        "unlabeled_ids": unlabeled_ids,
        "baseline_md_ms": baseline_md_ms,
        "last_sigma_per_tag": last_sigma_per_tag,
    }
    (state_dir / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _load_state_meta(state_dir: Path, sess: Any) -> None:
    mp = state_dir / "session_meta.json"
    if not mp.is_file():
        return
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if "selected_ids" in meta:
        sess.selected_ids = meta["selected_ids"]
    if "unlabeled_ids" in meta:
        sess.unlabeled_ids = meta["unlabeled_ids"]
    if meta.get("baseline_md_ms") is not None:
        sess.baseline_md_ms = float(meta["baseline_md_ms"])
    if hasattr(sess, "last_sigma_per_tag") and isinstance(meta.get("last_sigma_per_tag"), dict):
        sess.last_sigma_per_tag = meta["last_sigma_per_tag"]


def _save_ckpt_pair(state_dir: Path, ckpt_id: str, pa: Dict[str, Any], pb: Optional[Dict[str, Any]], out_bias_act: Any) -> Path:
    import torch

    cdir = state_dir / "ckpts"
    cdir.mkdir(parents=True, exist_ok=True)
    safe = ckpt_id.replace("/", "_").replace("\\", "_")
    p = cdir / f"{safe}.pair.pt"
    payload = {
        "pa": {k: v.detach().cpu() for k, v in pa.items()},
        "pb": ({k: v.detach().cpu() for k, v in pb.items()} if pb is not None else None),
        "out_bias_act": out_bias_act.detach().cpu(),
    }
    torch.save(payload, str(p))
    return p


def _load_ckpt_pair_if_exists(state_dir: Path, ckpt_id: str, sess: Any) -> None:
    import torch

    if ckpt_id in sess.checkpoints:
        return
    safe = ckpt_id.replace("/", "_").replace("\\", "_")
    p = state_dir / "ckpts" / f"{safe}.pair.pt"
    if not p.is_file():
        return
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    pa = {k: v.to(device=sess.dev, dtype=torch.float32) for k, v in obj["pa"].items()}
    pb = ({k: v.to(device=sess.dev, dtype=torch.float32) for k, v in obj["pb"].items()} if obj["pb"] is not None else None)
    sess.state.out_bias_act = obj["out_bias_act"].to(device="cpu", dtype=torch.float64)
    sess.checkpoints[ckpt_id] = (pa, pb)


def _ensure_a08_extracted(repo_root: Path, state_dir: Path) -> Path:
    """Extract local real-DFT AgPd `A08.tar.gz` once into state_dir/a08_data."""
    dst = state_dir / "a08_data"
    if (dst / "data" / "train").is_dir():
        return dst / "data"
    src = repo_root / "models" / "A08.tar.gz"
    if not src.is_file():
        src = repo_root / "data" / "colab_stage" / "models" / "A08.tar.gz"
    if not src.is_file():
        raise FileNotFoundError(f"Missing A08.tar.gz under {repo_root}")
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src, "r:gz") as tf:
        tf.extractall(dst)
    return dst / "data"


class CudaLiquidAlloySession:
    """Real-DFT Metallic Alloy (AgPd `A08.tar.gz`) CUDA v14_batch_md + v22_train session."""

    def __init__(self, repo_root: Path, state_dir: Path, *, fast_mode: bool = True) -> None:
        import torch
        from dataset import GPUStaticDataset
        from dpa4c_v14_batch_md_engine import BatchedCUDAv14MDSimulator
        from model import DPA4CModelState, load_model_type_map
        from run_swarm_b_iterative_md_convergence_battery import (
            calibrate_bias_selected,
            eval_on_trajectory_committee_sigma,
            score_pool_unsupervised_qbc,
            train_subset_v22,
        )

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.dev = torch.device("cuda:0")
        self.gpu_name = torch.cuda.get_device_name(0)
        self.fast_mode = fast_mode
        self._calibrate_bias = calibrate_bias_selected
        self._score_qbc = score_pool_unsupervised_qbc
        self._train_subset_v22 = train_subset_v22
        self._eval_sigma = eval_on_trajectory_committee_sigma

        pretrained = repo_root / "models" / "pretrained-dev.pt"
        if not pretrained.is_file():
            pretrained = repo_root / "data" / "colab_stage" / "models" / "pretrained-dev.pt"
        a08_root = _ensure_a08_extracted(repo_root, state_dir)
        sys_dirs = sorted([str(p) for p in (a08_root / "train").glob("system_*") if p.is_dir()])
        assert len(sys_dirs) >= 4, f"Expected >=4 A08 systems, found {len(sys_dirs)}"
        # Leak-free split: first ~75% systems as unlabeled pool, last ~25% held-out test
        n_test = max(1, len(sys_dirs) // 4)
        pool_dirs = sys_dirs[:-n_test]
        test_dirs = sys_dirs[-n_test:]

        tmap = load_model_type_map(str(pretrained))
        self.ds_pool = GPUStaticDataset(pool_dirs, pool_dirs, batch_size_trn=4, batch_size_val=16, device=self.dev, model_type_map=tmap)
        self.ds_test = GPUStaticDataset(test_dirs, test_dirs, batch_size_trn=16, batch_size_val=16, device=self.dev, model_type_map=tmap)
        self.state = DPA4CModelState(str(pretrained), self.ds_pool.unique_type_ids, self.dev)
        g2a = {int(g): i for i, g in enumerate(self.ds_pool.unique_type_ids)}
        for s in self.ds_test.val_systems:
            s.atype_act = torch.tensor([g2a[int(g)] for g in s.atype_global], dtype=torch.int32, device=self.dev)
            s.pid = (s.atype_act[s.dst.to(torch.long)] * self.state.t_act + s.atype_act[s.src.to(torch.long)]).to(torch.int32)

        self.base_bias = self.state.out_bias_act.detach().clone().to(torch.float64)
        self.base_params = {k: t.detach().clone().to(device=self.dev, dtype=torch.float32) for k, t in self.state.init_param_specs}

        # Build 2x2x2 FCC-like Ag50Pd50 256-atom box (L = 16.0 A >= 12.7 A minimum-image safe!)
        a_lat = 4.0
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=np.float64) * a_lat
        pts, syms = [], []
        idx = 0
        for ix in range(4):
            for iy in range(4):
                for iz in range(4):
                    for b in basis:
                        pts.append(b + np.array([ix * a_lat, iy * a_lat, iz * a_lat]))
                        syms.append("Ag" if (idx % 2 == 0) else "Pd")
                        idx += 1
        self.coords_init = np.asarray(pts, dtype=np.float32)
        self.box_a = np.diag([16.0, 16.0, 16.0]).astype(np.float64)
        self.symbols = syms
        tmap_idx = {s: i for i, s in enumerate(tmap)}
        self.atype_act = torch.tensor([g2a[tmap_idx[s]] for s in syms], dtype=torch.long, device=self.dev)
        self.sim = BatchedCUDAv14MDSimulator(
            symbols=self.symbols, n_replicas=4, box_a=self.box_a,
            params=self.base_params, state=self.state, atype_act=self.atype_act, device=self.dev, r_skin=6.5,
        )

        self.pool_total = sum(int(s.nf) for s in self.ds_pool.train_systems)
        self.unlabeled_ids = [list(range(int(s.nf))) for s in self.ds_pool.train_systems]
        self.selected_ids = [[] for _ in self.ds_pool.train_systems]
        self.checkpoints: Dict[str, Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = {"pretrained-dev.pt": (self.base_params, None)}
        self.baseline_md_ms: Optional[float] = None

    def _eval_test(self, params: Dict[str, Any]) -> Tuple[float, float]:
        from dpa4c_analytic_engine import forward_ef_analytic_edges
        from run_swarm_b_science import prep_batch

        f_sq, e_diffs = [], []
        with self.torch.no_grad():
            for sys_obj in self.ds_test.val_systems:
                for i0 in range(0, sys_obj.nf, 16):
                    i1 = min(sys_obj.nf, i0 + 16)
                    f_ids = self.torch.arange(i0, i1, dtype=self.torch.long, device=self.dev)
                    b = prep_batch(sys_obj, f_ids, self.dev)
                    E_p, F_p = forward_ef_analytic_edges(
                        b[0], b[1], b[2], b[3], b[4], b[5], params, self.state, B=b[8], nat=b[9], eflag=True
                    )
                    df = (F_p.float() - b[7].float()).cpu().numpy().reshape(-1).astype(np.float64)
                    f_sq.append(df * df)
                    de = ((E_p.float() - b[6].float()) / float(sys_obj.nat)).cpu().numpy().astype(np.float64)
                    e_diffs.append(de)
        f_all = np.concatenate(f_sq)
        e_arr = np.concatenate(e_diffs)
        return round(float(np.sqrt(np.mean(f_all)) * 1000.0), 3), round(float(np.sqrt(np.mean((e_arr - np.mean(e_arr)) ** 2)) * 1000.0), 3)

    def _eval_md(self, pa: Dict[str, Any], pb: Optional[Dict[str, Any]], *, temp_k: float = 2000.0, dt_fs: float = 1.0, duration_ps: float = 12.0, seed_offset: int = 0) -> Dict[str, Any]:
        t0 = time.perf_counter()
        f_rmse, e_sh = self._eval_test(pa)
        self.sim.update_weights(pa)
        # Melt at temp_k + 2200 K (e.g. 4200 K -> 4600 K) so superheated defect-free FCC AgPd genuinely melts!
        melt_temp = max(4200.0, float(temp_k) + 2200.0)
        melt_steps = 4000 if self.fast_mode else 6000
        nvt_steps = max(12000, int(round(min(duration_ps, 40.0) * 1000.0))) if duration_ps > 12.0 else (12000 if self.fast_mode else 25000)
        nve_steps = 1500 if self.fast_mode else 4000
        res_melt = self.sim.run_ensemble(
            init_coords_a=self.coords_init, n_steps=melt_steps, equil_steps=500, dt_fs=dt_fs,
            temperatures_k=melt_temp, ensemble="nvt", dump_interval=500, check_skin_interval=20,
            seeds=[61 + seed_offset, 62 + seed_offset, 63 + seed_offset, 64 + seed_offset],
        )
        melted_xyz = np.mod(res_melt[0].unwrapped_coords_a[-1], np.diag(self.box_a)[None, :]).astype(np.float32)
        res_nvt = self.sim.run_ensemble(
            init_coords_a=melted_xyz, n_steps=nvt_steps, equil_steps=2000, dt_fs=dt_fs,
            temperatures_k=temp_k, ensemble="nvt", dump_interval=200, check_skin_interval=20,
            seeds=[71 + seed_offset, 72 + seed_offset, 73 + seed_offset, 74 + seed_offset],
        )
        res_nve = self.sim.run_ensemble(
            init_coords_a=melted_xyz, n_steps=nve_steps, equil_steps=500, dt_fs=dt_fs,
            temperatures_k=temp_k, ensemble="nve", dump_interval=100, check_skin_interval=20,
            seeds=[81 + seed_offset, 82 + seed_offset, 83 + seed_offset, 84 + seed_offset],
        )
        msds = []
        snaps = []
        for r in res_nvt:
            u = r.unwrapped_coords_a
            disp = u[-1] - u[0]
            msds.append(float(np.mean(np.sum(disp * disp, axis=-1))))
            for idx in np.linspace(max(1, len(u) // 3), len(u) - 1, 4, dtype=int):
                snaps.append(u[idx])
        sig = self._eval_sigma({"AgPd_liquid": (np.stack(snaps, axis=0), self.box_a, self.atype_act)}, pa, pb, self.state, self.dev)
        sig_val = float(sig["mean_mev_a"]) if sig.get("available") else 999.0
        cur_ms = float(np.mean([r.ms_per_step for r in res_nvt]))
        if self.baseline_md_ms is None:
            self.baseline_md_ms = cur_ms
        return {
            "hardware": f"nvidia_{self.gpu_name}",
            "engine_md": "nvidia_v14_batch_md",
            "engine_train": "nvidia_v22_train",
            "system": "Ag50Pd50_256",
            "temperature_k": float(temp_k),
            "dt_fs": float(dt_fs),
            "zero_recompiles": True,
            "f_rmse_mev_a": f_rmse,
            "e_rmse_shifted_mev_atom": e_sh,
            "sigma_f_md_mev_a": round(sig_val, 3),
            "nve_drift_ev_per_atom_per_ps": round(float(np.mean([r.nve_drift_ev_per_atom_per_ps for r in res_nve])), 8),
            "min_liquid_msd_a2": round(float(np.min(msds)), 3),
            "mean_liquid_msd_a2": round(float(np.mean(msds)), 3),
            "speedup_retention_r": round(self.baseline_md_ms / max(1e-6, cur_ms), 4),
            "md_wall_seconds": round(time.perf_counter() - t0, 2),
        }

    def run_md(self, checkpoint_id: str, *, temperature_k: float = 2000.0, dt_fs: float = 1.0, md_duration_ps: float = 12.0) -> Dict[str, Any]:
        pa, pb = self.checkpoints[checkpoint_id]
        return self._eval_md(pa, pb, temp_k=temperature_k, dt_fs=dt_fs, duration_ps=md_duration_ps)

    def run_calibration_step(self, cal_iter: int, checkpoint_id: str, qbc_plan: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        pa_prev, pb_prev = self.checkpoints[checkpoint_id]
        add_n = max(24, int(qbc_plan.get("frames_to_add", 32)))
        add_idx: Dict[int, List[int]] = {i: [] for i in range(len(self.ds_pool.train_systems))}
        if sum(len(x) for x in self.selected_ids) == 0 or pb_prev is None:
            per = max(2, add_n // max(1, len(self.ds_pool.train_systems)))
            for si, avail in enumerate(self.unlabeled_ids):
                if avail:
                    idxs = np.linspace(0, len(avail) - 1, min(per, len(avail)), dtype=int)
                    add_idx[si] = [avail[int(k)] for k in idxs]
        else:
            qbc = self._score_qbc(self.ds_pool.train_systems, self.unlabeled_ids, pa_prev, pb_prev, self.state, self.dev, batch_size=16)
            flat = sorted([(float(sc), si, int(fi)) for si, lst in qbc.items() for sc, fi in lst], key=lambda x: -x[0])
            for _sc, si, fi in flat[: min(add_n, len(flat))]:
                add_idx[si].append(fi)
        for si in range(len(self.selected_ids)):
            pset = set(add_idx[si])
            self.selected_ids[si].extend(add_idx[si])
            self.unlabeled_ids[si] = [fi for fi in self.unlabeled_ids[si] if fi not in pset]

        n_tot = max(1, sum(len(x) for x in self.selected_ids))
        # Dataset-proportional step cap & gentle metallic lr0 (prevents small-pool overfitting/MD explosions!)
        lr_scale = float(qbc_plan.get("lr_scale", 1.0))
        n_steps = min(int(qbc_plan.get("train_steps", 3000)), max(1500, min(3500, 35 * n_tot)))
        lr0 = (8.0e-4 if cal_iter == 1 else 6.0e-4) * lr_scale
        bag_b = float(qbc_plan.get("bootstrap_bag_fraction", 0.85))
        head_std_b = min(0.025, float(qbc_plan.get("head_prior_std", 0.025)))
        self._calibrate_bias(self.ds_pool.train_systems, self.selected_ids, self.base_params, self.state, self.base_bias, self.dev)
        pa_cal, sa, sta = self._train_subset_v22(
            self.ds_pool.train_systems, self.selected_ids, self.base_params, self.state, self.dev,
            n_steps=n_steps, seed=4027 + 100 * cal_iter, lr0=lr0, pe0=0.02, pe1=2.0, pf0=1000.0, pf1=100.0,
            batch_size=4, bootstrap_frac=1.0, head_perturb_std=0.015,
        )
        pb_cal, sb, stb = self._train_subset_v22(
            self.ds_pool.train_systems, self.selected_ids, self.base_params, self.state, self.dev,
            n_steps=n_steps, seed=8001 + 100 * cal_iter, lr0=lr0, pe0=0.02, pe1=2.0, pf0=1000.0, pf1=100.0,
            batch_size=4, bootstrap_frac=bag_b, head_perturb_std=head_std_b,
        )
        self._calibrate_bias(self.ds_pool.train_systems, self.selected_ids, pa_cal, self.state, self.base_bias, self.dev)
        new_ckpt = f"alloy_cuda_v22_iter{cal_iter}.pt"
        self.checkpoints[new_ckpt] = (pa_cal, pb_cal)
        m = self._eval_md(pa_cal, pb_cal, temp_k=2000.0, dt_fs=1.0, seed_offset=cal_iter)
        m["calibration_iter"] = cal_iter
        m["total_training_frames"] = sum(len(x) for x in self.selected_ids)
        m["ft_committee_wall_s"] = round(sa + sta + sb + stb, 3)
        return new_ckpt, m


def main() -> None:
    ap = argparse.ArgumentParser(description="Stateless NVIDIA CUDA Worker (no hmz required on GPU)")
    ap.add_argument("--action", choices=("md", "calibrate", "export_pretrained"), required=True)
    ap.add_argument("--domain", choices=("molecular_liquid", "solid_electrolyte", "liquid_alloy"), default="molecular_liquid")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--state-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", default="pretrained-dev.pt")
    ap.add_argument("--system", default="H2O_512_2x2x2")
    ap.add_argument("--temp-k", type=float, default=300.0)
    ap.add_argument("--dt-fs", type=float, default=0.5)
    ap.add_argument("--duration-ps", type=float, default=120.0)
    ap.add_argument("--cal-iter", type=int, default=1)
    ap.add_argument("--qbc-plan-b64", default="")
    ap.add_argument("--export-portable-npz", type=Path, default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    _bootstrap(args.repo)
    from evomatter.swarm_b.ascend_weights import (
        export_portable_dpa4c_npz,
        extract_pretrained_pt_to_portable_npz,
    )
    from evomatter.swarm_b.silicon_runner import (
        CudaBatteryElectrolyteSession,
        CudaLiquidWaterSession,
    )

    if args.action == "export_pretrained":
        pt = args.repo / "models" / "pretrained-dev.pt"
        if not pt.is_file():
            pt = args.repo / "data" / "colab_stage" / "models" / "pretrained-dev.pt"
        out_npz = args.export_portable_npz or args.out
        extract_pretrained_pt_to_portable_npz(pt, out_npz)
        print(f"[CUDA_WORKER_OK] Exported universal portable pretrained npz -> {out_npz}", flush=True)
        return

    if args.domain == "molecular_liquid":
        sess: Any = CudaLiquidWaterSession(args.repo, fast_mode=args.fast)
    elif args.domain == "solid_electrolyte":
        sess = CudaBatteryElectrolyteSession(args.repo, fast_mode=args.fast)
    else:
        sess = CudaLiquidAlloySession(args.repo, args.state_dir, fast_mode=args.fast)

    _load_state_meta(args.state_dir, sess)
    _load_ckpt_pair_if_exists(args.state_dir, args.checkpoint, sess)

    if args.action == "md":
        if args.domain == "solid_electrolyte":
            # When duration_ps >= 500, also expand 600 K halide sampling to 100 ps for tight statistical CI!
            md_600_ps = 100.0 if args.duration_ps >= 500.0 else (80.0 if args.duration_ps >= 400.0 else None)
            metrics = sess.run_md(args.checkpoint, dt_fs=args.dt_fs, md_duration_ps=args.duration_ps, md_600k_ps=md_600_ps)
        elif args.domain == "liquid_alloy":
            metrics = sess.run_md(args.checkpoint, temperature_k=args.temp_k, dt_fs=args.dt_fs, md_duration_ps=args.duration_ps)
        else:
            metrics = sess.run_md(args.checkpoint, dt_fs=args.dt_fs)
        _save_state_meta(
            args.state_dir,
            sess.selected_ids,
            sess.unlabeled_ids,
            sess.baseline_md_ms,
            getattr(sess, "last_sigma_per_tag", {}),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[CUDA_WORKER_OK] action=md domain={args.domain} ckpt={args.checkpoint}", flush=True)
        return

    qbc_plan = json.loads(base64.b64decode(args.qbc_plan_b64).decode("utf-8")) if args.qbc_plan_b64 else {}
    new_ckpt, metrics = sess.run_calibration_step(args.cal_iter, args.checkpoint, qbc_plan)
    pa_new, pb_new = sess.checkpoints[new_ckpt]
    _save_ckpt_pair(args.state_dir, new_ckpt, pa_new, pb_new, sess.state.out_bias_act)
    _save_state_meta(
        args.state_dir,
        sess.selected_ids,
        sess.unlabeled_ids,
        sess.baseline_md_ms,
        getattr(sess, "last_sigma_per_tag", {}),
    )
    exported = False
    if args.export_portable_npz is not None:
        export_portable_dpa4c_npz(
            args.export_portable_npz,
            pa_new,
            sess.state,
            extra_meta={
                "domain": args.domain,
                "cal_iter": args.cal_iter,
                "checkpoint_id": new_ckpt,
                "member": "A",
                "trained_on_gpu": sess.gpu_name,
                "total_training_frames": metrics.get("total_training_frames"),
                "f_rmse_mev_a": metrics.get("f_rmse_mev_a"),
            },
        )
        if pb_new is not None:
            out_b = Path(str(args.export_portable_npz).replace(".portable.npz", ".memberB.portable.npz"))
            if out_b != args.export_portable_npz:
                export_portable_dpa4c_npz(
                    out_b,
                    pb_new,
                    sess.state,
                    extra_meta={
                        "domain": args.domain,
                        "cal_iter": args.cal_iter,
                        "checkpoint_id": new_ckpt,
                        "member": "B",
                        "trained_on_gpu": sess.gpu_name,
                    },
                )
        exported = True
    payload = {
        "ok": True,
        "checkpoint_id": new_ckpt,
        "portable_npz_exported": exported,
        "metrics": metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[CUDA_WORKER_OK] action=calibrate iter={args.cal_iter} ckpt={new_ckpt} portable={exported}", flush=True)


if __name__ == "__main__":
    main()
