#!/usr/bin/env bash
# EvoMatter Cell Lifecycle Controller (adapted from NVlabs/kda/launcher/cellctl.sh)
# Usage:
#   bash launcher/cellctl.sh stage <cells_root> <seed> [chip]
#   bash launcher/cellctl.sh probe <cell_dir> <device>
#   bash launcher/cellctl.sh run   <flow_ref> <task_prompt>
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="${1:-help}"
shift || true

case "$CMD" in
  stage)
    CELLS_ROOT="${1:-$ROOT/.runs/cells}"
    SEED="${2:-s1}"
    CHIP="${3:-ascend_910}"
    python3 "$ROOT/launcher/stage_cells.py" "$CELLS_ROOT" "$SEED" --chip "$CHIP"
    ;;
  probe)
    CELL_DIR="${1:?cell_dir required}"
    DEVICE="${2:-npu:0}"
    python3 "$ROOT/launcher/broker.py" --cell "$CELL_DIR" --device "$DEVICE" --probe-only
    ;;
  run)
    FLOW_REF="${1:?flow_ref required}"
    TASK_PROMPT="${2:?task_prompt required}"
    python3 "$ROOT/launcher/launch.py" --flow "$FLOW_REF" --task "$TASK_PROMPT" --dry-run
    ;;
  *)
    echo "Usage: $0 {stage|probe|run} ..." >&2
    exit 2
    ;;
esac
