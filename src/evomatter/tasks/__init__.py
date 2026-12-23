"""Unified TaskSpec discovery across Infra (`tasks/dpa4c/*`) and Science (`tasks/science/*`)."""

from .spec import TaskSpec, discover_tasks, resolve_task

__all__ = ["TaskSpec", "discover_tasks", "resolve_task"]
