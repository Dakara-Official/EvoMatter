"""Local-Control-Plane -> Remote-Compute-Plane Accelerator Dispatcher for Swarm B.

Architecture (Control Plane / Compute Plane Separation):
  - Humanize (`hmz>=0.4.5`) runs STRICTLY on the local workstation control plane.
  - Remote GPU/NPU compute nodes NEVER need `hmz` installed — they only run lightweight,
    stateless native physics workers (`cuda_worker.py`, `ascend_910b4_worker.py`).
  - Swarm B agents inspect remote accelerators (`nvidia-smi` / `npu-smi`), dispatch MD &
    QBC calibration jobs, and transfer compact ~220 KB portable `.npz` weights across
    heterogeneous chips (`nvidia_cuda` <-> `ascend_910b4`) cleanly via SSH or `colab-cli`.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RemoteNodeConfig:
    """Connection config for a remote GPU or NPU compute node."""

    chip: str  # "ascend_910b4" | "nvidia_cuda"
    transport: str  # "ssh" | "colab"
    # SSH fields
    ssh_host: str = ""
    remote_python: str = "python3"
    remote_repo_dir: str = ""
    remote_work_dir: str = ""
    env_setup_cmd: str = ""
    # Colab-CLI fields
    colab_exe: str = ""
    colab_config: str = ""
    colab_session: str = "evomatter-gpu"
    colab_adopt_script: str = ""
    colab_python_exe: str = ""
    so_dir: str = ""


class RemoteComputeError(RuntimeError):
    """Raised when a remote SSH/Colab inspection or dispatch job fails."""


def _ssh_run(
    host: str,
    bash_script: str,
    *,
    timeout_s: float = 300.0,
    stdin_bytes: Optional[bytes] = None,
) -> Tuple[int, str, str]:
    """Run a bash script cleanly over SSH with zero Windows quoting hazards."""
    cmd = [
        "ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
        "-o", "LogLevel=ERROR", host, "tr -d '\\r' | bash -s",
    ]
    payload = bash_script.encode("utf-8") if stdin_bytes is None else stdin_bytes
    res = subprocess.run(cmd, input=payload, capture_output=True, timeout=timeout_s)
    return res.returncode, res.stdout.decode("utf-8", errors="replace"), res.stderr.decode("utf-8", errors="replace")


def _ssh_upload_file(host: str, local_path: Path, remote_path: str, timeout_s: float = 120.0) -> None:
    """Upload a file over SSH stdin base64 (immune to jump-host SFTP/SCP channel resets)."""
    b64 = base64.b64encode(Path(local_path).read_bytes()).decode("ascii")
    rdir = str(Path(remote_path).parent).replace("\\", "/")
    rfile = remote_path.replace("\\", "/")
    script = f"set -e\nmkdir -p {shlex.quote(rdir)}\nbase64 -d > {shlex.quote(rfile)} <<'__EVOMATTER_B64__'\n{b64}\n__EVOMATTER_B64__\n"
    rc, _out, err = _ssh_run(host, script, timeout_s=timeout_s)
    if rc != 0:
        raise RemoteComputeError(f"SSH upload to {host}:{remote_path} failed (rc={rc}): {err.strip()}")


def _ssh_download_file(host: str, remote_path: str, local_path: Path, timeout_s: float = 120.0) -> Path:
    """Download a file over SSH stdout base64."""
    rfile = remote_path.replace("\\", "/")
    script = f"set -e\nbase64 -w 0 {shlex.quote(rfile)}\n"
    rc, out, err = _ssh_run(host, script, timeout_s=timeout_s)
    if rc != 0:
        raise RemoteComputeError(f"SSH download from {host}:{remote_path} failed (rc={rc}): {err.strip()}")
    raw = base64.b64decode(out.strip().encode("ascii"))
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return dst


class ColabTransport:
    """Safe, WebSocket-collision-resistant Colab-CLI transport (`nohup` launch + short polls)."""

    def __init__(self, cfg: RemoteNodeConfig, scratch_dir: Path) -> None:
        self.cfg = cfg
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.colab_exe = cfg.colab_exe or str(Path.home() / ".local" / "bin" / "colab.exe")
        self.colab_py = cfg.colab_python_exe or str(
            Path.home() / "AppData" / "Roaming" / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe"
        )

    def refresh_token(self) -> None:
        if not (self.cfg.colab_adopt_script and Path(self.cfg.colab_adopt_script).is_file()):
            return
        for attempt in range(2):
            try:
                res = subprocess.run(
                    [self.colab_py, self.cfg.colab_adopt_script],
                    capture_output=True,
                    timeout=60,
                )
                if res.returncode == 0:
                    return
            except (subprocess.TimeoutExpired, OSError):
                if attempt == 0:
                    time.sleep(3.0)

    def exec_short_py(self, py_code: str, *, tag: str = "cmd", timeout_s: float = 45.0) -> str:
        """Execute a short (<10s) Python snippet on Colab with 3x retry + automatic token refresh."""
        f = self.scratch_dir / f"_colab_{tag}.py"
        f.write_text(py_code, encoding="utf-8")
        env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT=str(int(timeout_s)))
        cmd = [self.colab_exe, "--config", self.cfg.colab_config, "exec", "-s", self.cfg.colab_session, "-f", str(f)]
        last_err = ""
        for attempt in range(3):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15, env=env)
                if res.returncode == 0:
                    return res.stdout
                last_err = res.stderr.strip() or res.stdout.strip()
            except subprocess.TimeoutExpired as exc:
                last_err = f"TimeoutExpired: {exc}"
            if attempt < 2:
                self.refresh_token()
                time.sleep(2.5 * (attempt + 1))
        raise RemoteComputeError(f"colab exec ({tag}) failed after 3 attempts: {last_err}")

    def upload(self, local_path: Path, remote_path: str, timeout_s: float = 120.0) -> None:
        env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT=str(int(timeout_s)))
        cmd = [
            self.colab_exe, "--config", self.cfg.colab_config,
            "upload", "-s", self.cfg.colab_session, str(local_path), remote_path,
        ]
        last_err = ""
        for attempt in range(3):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15, env=env)
                if res.returncode == 0:
                    return
                last_err = res.stderr.strip() or res.stdout.strip()
            except subprocess.TimeoutExpired as exc:
                last_err = f"TimeoutExpired: {exc}"
            if attempt < 2:
                self.refresh_token()
                time.sleep(2.5 * (attempt + 1))
        raise RemoteComputeError(f"colab upload {local_path} -> {remote_path} failed after 3 attempts: {last_err}")

    def download(self, remote_path: str, local_path: Path, timeout_s: float = 120.0) -> Path:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT=str(int(timeout_s)))
        cmd = [
            self.colab_exe, "--config", self.cfg.colab_config,
            "download", "-s", self.cfg.colab_session, remote_path, str(dst),
        ]
        last_err = ""
        for attempt in range(3):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15, env=env)
                if res.returncode == 0:
                    return dst
                last_err = res.stderr.strip() or res.stdout.strip()
            except subprocess.TimeoutExpired as exc:
                last_err = f"TimeoutExpired: {exc}"
            if attempt < 2:
                self.refresh_token()
                time.sleep(2.5 * (attempt + 1))
        raise RemoteComputeError(f"colab download {remote_path} failed after 3 attempts: {last_err}")

    def run_detached_bash(
        self,
        bash_script: str,
        *,
        job_id: str,
        poll_interval_s: float = 12.0,
        max_wait_s: float = 900.0,
    ) -> Tuple[int, str]:
        """Launch a long GPU job via `nohup` and poll cleanly with <5s status checks (zero WS hang)."""
        r_sh = f"/content/evomatter_jobs/{job_id}.sh"
        r_log = f"/content/evomatter_jobs/{job_id}.log"
        r_rc = f"/content/evomatter_jobs/{job_id}.rc"
        r_pid = f"/content/evomatter_jobs/{job_id}.pid"
        wrapped = (
            "#!/usr/bin/env bash\n"
            "set -o pipefail\n"
            'export LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"\n'
            f"rm -f {shlex.quote(r_rc)}\n"
            "(\n"
            f"{bash_script}\n"
            ") ; rc=$?\n"
            f"echo $rc > {shlex.quote(r_rc)}\n"
            "exit $rc\n"
        )
        launch_py = f"""
import subprocess
from pathlib import Path
Path("/content/evomatter_jobs").mkdir(parents=True, exist_ok=True)
sh = Path({r_sh!r})
sh.write_text({wrapped!r}, encoding="utf-8")
sh.chmod(0o755)
Path({r_rc!r}).unlink(missing_ok=True)
proc = subprocess.Popen(
    ["nohup", "bash", str(sh)],
    stdout=open({r_log!r}, "w"),
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
Path({r_pid!r}).write_text(str(proc.pid))
print("STARTED_PID", proc.pid)
"""
        self.exec_short_py(launch_py, tag=f"launch_{job_id}")
        t0 = time.monotonic()
        poll_py = f"""
import json, subprocess
from pathlib import Path
rc_p = Path({r_rc!r})
pid_p = Path({r_pid!r})
log_p = Path({r_log!r})
pid = pid_p.read_text().strip() if pid_p.is_file() else ""
alive = subprocess.run(["ps", "-p", pid], capture_output=True).returncode == 0 if pid else False
rc = int(rc_p.read_text().strip()) if rc_p.is_file() else None
tail = "\\n".join(log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]) if log_p.is_file() else ""
print(json.dumps({{"done": rc is not None, "rc": rc, "alive": alive, "tail": tail}}))
"""
        consecutive_poll_errs = 0
        while True:
            time.sleep(poll_interval_s)
            try:
                out = self.exec_short_py(poll_py, tag=f"poll_{job_id}")
                consecutive_poll_errs = 0
            except RemoteComputeError:
                consecutive_poll_errs += 1
                if consecutive_poll_errs >= 4 or (time.monotonic() - t0 > max_wait_s):
                    raise
                self.refresh_token()
                continue
            lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")]
            if not lines:
                continue
            st = json.loads(lines[-1])
            if st["done"]:
                return int(st["rc"]), str(st["tail"])
            if not st["alive"]:
                return 1, f"Job exited without writing rc file.\n{st['tail']}"
            if time.monotonic() - t0 > max_wait_s:
                raise RemoteComputeError(f"Colab job {job_id} timed out after {max_wait_s:.0f}s.\n{st['tail']}")


class RemoteSiliconDispatcher:
    """Unified Local-HMZ -> Multi-Chip Remote Silicon Session (NVIDIA L4 + Huawei Ascend 910B4).

    Implements the exact tool interface expected by `evomatter.swarm_b.hmz_tools` so local
    Humanize flows (`swarm_b_science_discovery` & `swarm_b_potential_calibration`) dispatch
    real MD, live telemetry inspection, and cross-chip QBC calibration seamlessly across chips!
    """

    def __init__(
        self,
        *,
        repo_root: Path,
        nodes: Dict[str, RemoteNodeConfig],
        local_work_dir: Path,
        domain: str = "solid_electrolyte",
        fast_mode: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.nodes = dict(nodes)
        self.local_work_dir = Path(local_work_dir).resolve()
        self.local_work_dir.mkdir(parents=True, exist_ok=True)
        self.domain = domain
        self.fast_mode = fast_mode
        self.run_tag_id = f"{domain}_{int(time.time())}"
        self._colab_transports: Dict[str, ColabTransport] = {}
        self._uploaded_cache: Dict[Tuple[str, str], int] = {}
        self._job_seq = 0
        self.dispatch_log: List[Dict[str, Any]] = []

    def _get_node(self, chip: str) -> RemoteNodeConfig:
        if chip in self.nodes:
            return self.nodes[chip]
        # Friendly alias lookup
        if chip in ("ascend_910", "ascend_910b4") and "ascend_910b4" in self.nodes:
            return self.nodes["ascend_910b4"]
        raise RemoteComputeError(f"No remote compute node configured for chip '{chip}'; available={sorted(self.nodes)}")

    def _colab(self, chip: str) -> ColabTransport:
        if chip not in self._colab_transports:
            self._colab_transports[chip] = ColabTransport(
                self._get_node(chip),
                self.local_work_dir / "_colab_transport",
            )
        return self._colab_transports[chip]

    def inspect_accelerator(self, chip: str) -> Dict[str, Any]:
        """Inspect live remote GPU/NPU telemetry (`nvidia-smi` / `npu-smi`) from local control plane."""
        t0 = time.perf_counter()
        node = self._get_node(chip)
        if node.transport == "ssh":
            probe_cmd = (
                "set -e\n"
                + (node.env_setup_cmd + "\n" if node.env_setup_cmd else "")
                + "hostname\n"
                + "if command -v npu-smi >/dev/null 2>&1; then npu-smi info; "
                + "elif command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu --format=csv; "
                + "else echo 'NO_SMI_FOUND'; fi\n"
            )
            rc, out, err = _ssh_run(node.ssh_host, probe_cmd, timeout_s=30.0)
            info = {
                "ok": rc == 0,
                "chip": chip,
                "transport": "ssh",
                "host": node.ssh_host,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "telemetry": out.strip()[:2000],
                "stderr": err.strip()[:400],
            }
        else:
            py = """
import json, subprocess, torch
smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu", "--format=csv"],
    text=True,
).strip()
print(json.dumps({
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
    "smi": smi,
}))
"""
            out = self._colab(chip).exec_short_py(py, tag="inspect_gpu")
            lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")]
            parsed = json.loads(lines[-1]) if lines else {"raw": out.strip()[:1000]}
            info = {
                "ok": True,
                "chip": chip,
                "transport": "colab",
                "session": node.colab_session,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "telemetry": parsed,
            }
        self.dispatch_log.append({"action": "inspect_accelerator", "chip": chip, "ok": info["ok"], "elapsed_s": info["elapsed_s"]})
        return info

    def remote_exec(self, chip: str, command: str, *, timeout_s: float = 120.0) -> Dict[str, Any]:
        """Run a bounded diagnostic/operational command on the remote GPU/NPU node (guarded against destructive ops)."""
        blocked = ("rm -rf /", "pkill -f python", "shutdown", "reboot", "mkfs")
        low = command.lower()
        for pat in blocked:
            if pat in low:
                return {"ok": False, "chip": chip, "error": f"Blocked unsafe command pattern: {pat!r}"}
        t0 = time.perf_counter()
        node = self._get_node(chip)
        if node.transport == "ssh":
            script = (node.env_setup_cmd + "\n" if node.env_setup_cmd else "") + command + "\n"
            rc, out, err = _ssh_run(node.ssh_host, script, timeout_s=timeout_s)
            return {
                "ok": rc == 0,
                "chip": chip,
                "returncode": rc,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "stdout": out.strip()[-2000:],
                "stderr": err.strip()[-1000:],
            }
        py = f"""
import json, subprocess
p = subprocess.run(["bash", "-lc", {command!r}], capture_output=True, text=True, timeout={int(min(timeout_s, 30))})
print(json.dumps({{"rc": p.returncode, "stdout": p.stdout[-2000:], "stderr": p.stderr[-1000:]}}))
"""
        out = self._colab(chip).exec_short_py(py, tag="remote_exec", timeout_s=max(45.0, min(timeout_s, 60.0)))
        lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")]
        parsed = json.loads(lines[-1]) if lines else {"rc": 1, "stdout": out[-1000:], "stderr": ""}
        return {
            "ok": parsed["rc"] == 0,
            "chip": chip,
            "returncode": parsed["rc"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": parsed["stdout"],
            "stderr": parsed["stderr"],
        }

    def sync_worker_files(self, chip: str, files: List[Tuple[Path, str]]) -> None:
        """Upload lightweight worker scripts or portable `.npz` checkpoints to the remote node."""
        node = self._get_node(chip)
        if node.transport == "ssh":
            for lp, rp in files:
                _ssh_upload_file(node.ssh_host, lp, rp)
        else:
            tr = self._colab(chip)
            for lp, rp in files:
                tr.upload(lp, rp)

    def run_md(
        self,
        checkpoint_id: str,
        *,
        target_chip: Optional[str] = None,
        system_name: str = "Li6PS5Cl",
        temperature_k: float = 600.0,
        dt_fs: float = 1.0,
        md_duration_ps: float = 120.0,
    ) -> Dict[str, Any]:
        """Dispatch real MD execution to the requested remote accelerator (910B4 via SSH or L4 via Colab)."""
        chip = target_chip or ("ascend_910b4" if "ascend_910b4" in self.nodes else next(iter(self.nodes)))
        node = self._get_node(chip)
        self._job_seq += 1
        job_id = f"md_{chip}_{self._job_seq:03d}"
        t0 = time.perf_counter()

        # If checkpoint_id is a local portable `.npz` path, stage it (+ optional sibling memberB!) once per size
        remote_ckpt = checkpoint_id
        local_ckpt_path = Path(checkpoint_id)
        if local_ckpt_path.is_file() and local_ckpt_path.suffix == ".npz":
            remote_ckpt = f"{node.remote_work_dir}/ckpts/{local_ckpt_path.name}"
            to_sync: List[Tuple[Path, str]] = []
            sz = local_ckpt_path.stat().st_size
            if self._uploaded_cache.get((chip, remote_ckpt)) != sz:
                to_sync.append((local_ckpt_path, remote_ckpt))
                self._uploaded_cache[(chip, remote_ckpt)] = sz
            sib_b = Path(str(local_ckpt_path).replace(".portable.npz", ".memberB.portable.npz"))
            if sib_b.is_file() and sib_b.resolve() != local_ckpt_path.resolve():
                remote_b = f"{node.remote_work_dir}/ckpts/{sib_b.name}"
                sz_b = sib_b.stat().st_size
                if self._uploaded_cache.get((chip, remote_b)) != sz_b:
                    to_sync.append((sib_b, remote_b))
                    self._uploaded_cache[(chip, remote_b)] = sz_b
            if to_sync:
                self.sync_worker_files(chip, to_sync)

        remote_out = f"{node.remote_work_dir}/{job_id}_metrics.json"
        local_out = self.local_work_dir / f"{job_id}_metrics.json"

        if chip.startswith("ascend"):
            cmd = (
                f"set -e\n"
                f"{node.env_setup_cmd}\n"
                f"mkdir -p {shlex.quote(node.remote_work_dir)}\n"
                f"{shlex.quote(node.remote_python)} {shlex.quote(node.remote_repo_dir + '/scripts/remote_workers/ascend_910b4_worker.py')} "
                f"--so-dir {shlex.quote(node.so_dir)} "
                f"--repo {shlex.quote(node.remote_repo_dir)} "
                f"--system {shlex.quote(system_name)} "
                f"--temp-k {temperature_k} "
                f"--dt-fs {dt_fs} "
                f"--duration-ps {md_duration_ps} "
                f"--checkpoint {shlex.quote(remote_ckpt)} "
                f"--out {shlex.quote(remote_out)}\n"
            )
            rc, out, err = _ssh_run(node.ssh_host, cmd, timeout_s=300.0)
            if rc != 0:
                raise RemoteComputeError(f"Ascend 910B4 MD job {job_id} failed (rc={rc}):\nSTDOUT:{out[-1000:]}\nSTDERR:{err[-1000:]}")
            _ssh_download_file(node.ssh_host, remote_out, local_out)
        else:
            cmd = (
                f"cd {shlex.quote(node.remote_repo_dir)}\n"
                f"mkdir -p {shlex.quote(node.remote_work_dir)}\n"
                f"{shlex.quote(node.remote_python)} scripts/remote_workers/cuda_worker.py "
                f"--action md "
                f"--domain {shlex.quote(self.domain)} "
                f"--repo {shlex.quote(node.remote_repo_dir)} "
                f"--state-dir {shlex.quote(node.remote_work_dir + '/state_' + self.run_tag_id)} "
                f"--checkpoint {shlex.quote(remote_ckpt)} "
                f"--system {shlex.quote(system_name)} "
                f"--temp-k {temperature_k} "
                f"--dt-fs {dt_fs} "
                f"--duration-ps {md_duration_ps} "
                f"{'--fast' if self.fast_mode else ''} "
                f"--out {shlex.quote(remote_out)}\n"
            )
            if node.transport == "ssh":
                rc, out, err = _ssh_run(node.ssh_host, cmd, timeout_s=900.0)
                if rc != 0:
                    raise RemoteComputeError(f"CUDA SSH MD job {job_id} failed (rc={rc}): {err[-1000:]}")
                _ssh_download_file(node.ssh_host, remote_out, local_out)
            else:
                rc, tail = self._colab(chip).run_detached_bash(cmd, job_id=job_id, poll_interval_s=10.0, max_wait_s=900.0)
                if rc != 0:
                    raise RemoteComputeError(f"Colab CUDA MD job {job_id} failed (rc={rc}):\n{tail}")
                self._colab(chip).download(remote_out, local_out)

        metrics = json.loads(local_out.read_text(encoding="utf-8"))
        metrics["dispatched_from_local_hmz"] = True
        metrics["remote_dispatch_wall_s"] = round(time.perf_counter() - t0, 2)
        self.dispatch_log.append(
            {"action": "run_md", "job_id": job_id, "chip": chip, "system": system_name, "wall_s": metrics["remote_dispatch_wall_s"]}
        )
        return metrics

    def run_calibration_step(
        self,
        cal_iter: int,
        checkpoint_id: str,
        qbc_plan: Dict[str, Any],
        *,
        calibration_chip: str = "nvidia_cuda",
        export_local_npz: Optional[Path] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Dispatch QBC + native CUDA v22 calibration remotely and optionally pull portable `.npz` back."""
        node = self._get_node(calibration_chip)
        self._job_seq += 1
        job_id = f"cal_{calibration_chip}_iter{cal_iter:02d}_{self._job_seq:03d}"
        t0 = time.perf_counter()

        remote_out = f"{node.remote_work_dir}/{job_id}_result.json"
        remote_npz = f"{node.remote_work_dir}/ckpts/{self.domain}_cal_iter{cal_iter:02d}.portable.npz"
        local_out = self.local_work_dir / f"{job_id}_result.json"
        plan_json_b64 = base64.b64encode(json.dumps(qbc_plan).encode("utf-8")).decode("ascii")

        cmd = (
            f"cd {shlex.quote(node.remote_repo_dir)}\n"
            f"mkdir -p {shlex.quote(node.remote_work_dir + '/ckpts')}\n"
            f"{shlex.quote(node.remote_python)} scripts/remote_workers/cuda_worker.py "
            f"--action calibrate "
            f"--domain {shlex.quote(self.domain)} "
            f"--repo {shlex.quote(node.remote_repo_dir)} "
            f"--state-dir {shlex.quote(node.remote_work_dir + '/state_' + self.run_tag_id)} "
            f"--cal-iter {cal_iter} "
            f"--checkpoint {shlex.quote(checkpoint_id)} "
            f"--qbc-plan-b64 {shlex.quote(plan_json_b64)} "
            f"--export-portable-npz {shlex.quote(remote_npz)} "
            f"{'--fast' if self.fast_mode else ''} "
            f"--out {shlex.quote(remote_out)}\n"
        )
        if node.transport == "ssh":
            rc, _out, err = _ssh_run(node.ssh_host, cmd, timeout_s=900.0)
            if rc != 0:
                raise RemoteComputeError(f"CUDA SSH calibration {job_id} failed: {err[-1000:]}")
            _ssh_download_file(node.ssh_host, remote_out, local_out)
        else:
            rc, tail = self._colab(calibration_chip).run_detached_bash(cmd, job_id=job_id, poll_interval_s=10.0, max_wait_s=900.0)
            if rc != 0:
                raise RemoteComputeError(f"Colab CUDA calibration {job_id} failed (rc={rc}):\n{tail}")
            self._colab(calibration_chip).download(remote_out, local_out)

        res = json.loads(local_out.read_text(encoding="utf-8"))
        new_ckpt = str(res["checkpoint_id"])
        metrics = dict(res["metrics"])
        metrics["dispatched_from_local_hmz"] = True
        metrics["remote_dispatch_wall_s"] = round(time.perf_counter() - t0, 2)

        # Download portable `.npz` (+ sibling memberB for real cross-chip sigma_F!) back to local host!
        local_npz_dst = export_local_npz or (self.local_work_dir / "portable_ckpts" / f"{self.domain}_cal_iter{cal_iter:02d}.portable.npz")
        if res.get("portable_npz_exported"):
            remote_npz_b = remote_npz.replace(".portable.npz", ".memberB.portable.npz")
            local_npz_b = Path(str(local_npz_dst).replace(".portable.npz", ".memberB.portable.npz"))
            if node.transport == "ssh":
                _ssh_download_file(node.ssh_host, remote_npz, local_npz_dst)
                try:
                    _ssh_download_file(node.ssh_host, remote_npz_b, local_npz_b)
                except Exception:
                    pass
            else:
                self._colab(calibration_chip).download(remote_npz, local_npz_dst)
                try:
                    self._colab(calibration_chip).download(remote_npz_b, local_npz_b)
                except Exception:
                    pass
            metrics["local_portable_npz"] = str(local_npz_dst)

        self.dispatch_log.append(
            {"action": "run_calibration_step", "job_id": job_id, "chip": calibration_chip, "cal_iter": cal_iter, "wall_s": metrics["remote_dispatch_wall_s"]}
        )
        return new_ckpt, metrics
