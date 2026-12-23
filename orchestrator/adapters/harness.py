"""Native Harness Adapter layer: schedule Codex CLI, Claude Code, and Antigravity without re-inventing model runtimes."""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..core.schemas import HarnessKind


@dataclass
class HarnessResult:
    harness: HarnessKind
    returncode: int
    stdout: str
    stderr: str
    command: List[str]
    workdir: str


class BaseHarnessAdapter(ABC):
    """Uniform dispatch interface over native AI coding harnesses."""

    harness_kind: HarnessKind

    @abstractmethod
    def build_command(self, prompt_file: Path, workdir: Path, *, read_only: bool = False) -> List[str]:
        """Build the non-interactive CLI invocation for this native harness."""

    def run(
        self,
        prompt_text: str,
        workdir: Path,
        *,
        read_only: bool = False,
        timeout_s: int = 1800,
        env: Optional[Dict[str, str]] = None,
        dry_run: bool = False,
    ) -> HarnessResult:
        workdir = Path(workdir).resolve()
        prompt_dir = workdir / ".evomatter_prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = prompt_dir / f"prompt_{self.harness_kind}.md"
        prompt_file.write_text(prompt_text, encoding="utf-8")
        cmd = self.build_command(prompt_file, workdir, read_only=read_only)
        if dry_run:
            return HarnessResult(
                harness=self.harness_kind,
                returncode=0,
                stdout="[dry_run] command prepared",
                stderr="",
                command=cmd,
                workdir=str(workdir),
            )
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        return HarnessResult(
            harness=self.harness_kind,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            command=cmd,
            workdir=str(workdir),
        )


class CodexCLIAdapter(BaseHarnessAdapter):
    harness_kind: HarnessKind = "codex_cli"

    def __init__(self, executable: str = "codex") -> None:
        self.executable = executable

    def build_command(self, prompt_file: Path, workdir: Path, *, read_only: bool = False) -> List[str]:
        sandbox = "read-only" if read_only else "workspace-write"
        return [
            self.executable,
            "exec",
            "--sandbox",
            sandbox,
            "-C",
            str(workdir),
            prompt_file.read_text(encoding="utf-8"),
        ]


class ClaudeCodeAdapter(BaseHarnessAdapter):
    harness_kind: HarnessKind = "claude_code"

    def __init__(self, executable: str = "claude") -> None:
        self.executable = executable

    def build_command(self, prompt_file: Path, workdir: Path, *, read_only: bool = False) -> List[str]:
        cmd = [self.executable, "-p", prompt_file.read_text(encoding="utf-8"), "--output-format", "json"]
        if read_only:
            cmd.extend(["--permission-mode", "plan"])
        return cmd


class AntigravityAdapter(BaseHarnessAdapter):
    """Adapter bridging Antigravity local conversation/swarm runtime."""

    harness_kind: HarnessKind = "antigravity"

    def __init__(self, executable: str = "agy") -> None:
        self.executable = executable

    def build_command(self, prompt_file: Path, workdir: Path, *, read_only: bool = False) -> List[str]:
        # Placeholder CLI bridge; verified per local Antigravity CLI version
        return [self.executable, "run", "--cwd", str(workdir), "--prompt-file", str(prompt_file)]
