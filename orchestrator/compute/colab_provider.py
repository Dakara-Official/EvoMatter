"""Official Google Colab Headless Compute Provider (via googlecolab/google-colab-cli).

Supports zero-browser programmatic execution on Google AI Ultra accelerators:
  - GPU: H100 (80 GB), G4 (RTX PRO 6000 95.6 GB), A100, L4, T4
  - Lifecycle: `colab new`, `colab exec`, `colab ssh -- CMD`, `colab upload/download`, `colab run`, `colab stop`

Safety Contract:
  - Auto-locates native `C:\\Users\\dakara\\.local\\bin\\colab.exe` (or `colab` on PATH).
  - Enforces a strict session-prefix guard (`evomatter-`) on mutating actions (`new`, `exec`, `ssh`,
    `upload`, `download`, `stop`) so concurrent user sessions (such as `infini-g4`) can NEVER be touched.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

ColabGPU = Literal["H100", "G4", "A100", "L4", "T4"]
ALLOWED_SESSION_PREFIX = "evomatter-"


def find_colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    win_default = Path.home() / ".local" / "bin" / "colab.exe"
    if win_default.exists():
        return str(win_default)
    return "colab"


@dataclass
class ColabRunReceipt:
    gpu: str
    session: Optional[str]
    returncode: int
    stdout: str
    stderr: str
    command: List[str]


class ColabCLIProvider:
    """Safe wrapper over Google's official `google-colab-cli` with hard session isolation."""

    def __init__(
        self,
        *,
        colab_bin: Optional[str] = None,
        auth_mode: Optional[str] = None,  # None uses colab-cli default (saved oauth2/adc)
    ) -> None:
        self.colab_bin = colab_bin or find_colab_bin()
        self.auth_mode = auth_mode

    @staticmethod
    def _assert_owned_session(session: str) -> None:
        if not session.startswith(ALLOWED_SESSION_PREFIX):
            raise ValueError(
                f"Refusing to operate on external Colab session '{session}'. "
                f"EvoMatter may only manage sessions prefixed with '{ALLOWED_SESSION_PREFIX}'."
            )

    def _exec(self, args: List[str], timeout_s: int = 1800) -> ColabRunReceipt:
        cmd = [self.colab_bin]
        if self.auth_mode:
            cmd.extend(["--auth", self.auth_mode])
        cmd.extend(args)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return ColabRunReceipt(
            gpu="",
            session=None,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            command=cmd,
        )

    def usage(self) -> ColabRunReceipt:
        return self._exec(["usage"], timeout_s=60)

    def sessions(self) -> ColabRunReceipt:
        return self._exec(["sessions"], timeout_s=60)

    def new_session(self, name: str, gpu: ColabGPU = "H100", high_mem: bool = False) -> ColabRunReceipt:
        self._assert_owned_session(name)
        args = ["new", "-s", name, "--gpu", gpu]
        if high_mem and gpu in ("A100", "T4"):
            args.append("--high-mem")
        r = self._exec(args, timeout_s=240)
        r.gpu = gpu
        r.session = name
        return r

    def exec_file(self, session: str, script_path: Path, timeout_s: int = 1800) -> ColabRunReceipt:
        self._assert_owned_session(session)
        r = self._exec(["exec", "-s", session, "-f", str(script_path)], timeout_s=timeout_s)
        r.session = session
        return r

    def ssh_cmd(self, session: str, remote_cmd: str, timeout_s: int = 1800) -> ColabRunReceipt:
        self._assert_owned_session(session)
        r = self._exec(["ssh", "-s", session, "--", remote_cmd], timeout_s=timeout_s)
        r.session = session
        return r

    def upload(self, session: str, local_path: Path, remote_path: str) -> ColabRunReceipt:
        self._assert_owned_session(session)
        r = self._exec(["upload", "-s", session, str(local_path), remote_path], timeout_s=300)
        r.session = session
        return r

    def download(self, session: str, remote_path: str, local_path: Path) -> ColabRunReceipt:
        self._assert_owned_session(session)
        r = self._exec(["download", "-s", session, remote_path, str(local_path)], timeout_s=300)
        r.session = session
        return r

    def stop_session(self, session: str) -> ColabRunReceipt:
        self._assert_owned_session(session)
        r = self._exec(["stop", "-s", session], timeout_s=90)
        r.session = session
        return r
