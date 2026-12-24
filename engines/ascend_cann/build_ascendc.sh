#!/usr/bin/env bash
# Build Native Huawei Ascend C (dav-2201) Shared Libraries for EvoMatter Swarm A:
#   1. libdpa4c_v8_ascendc.so  (2-kernel UB-resident inference & MD engine, 913 -> 2 launches)
#   2. libadam_fused17.so      (all-17-parameter fused Adam training optimizer)
#
# Usage:
#   bash engines/ascend_cann/build_ascendc.sh [OUT_DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${EVOMATTER_ASCENDC_BUILD_DIR:-${SCRIPT_DIR}/build}}"
ASCEND_TOOLKIT="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
NPU_ARCH="${EVOMATTER_NPU_ARCH:-dav-2201}"

if [[ -f "${ASCEND_TOOLKIT}/../set_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "${ASCEND_TOOLKIT}/../set_env.sh" || true
fi

mkdir -p "${OUT_DIR}"

BISHENG_BIN="${BISHENG:-$(command -v bisheng || true)}"
if [[ -z "${BISHENG_BIN}" ]]; then
  echo "[ERROR] bisheng compiler not found. Source CANN set_env.sh on an Ascend 910 host first." >&2
  exit 1
fi

COMMON_FLAGS=(
  -x asc
  "--npu-arch=${NPU_ARCH}"
  -O3
  -fPIC
  -shared
  "-I${ASCEND_TOOLKIT}/include"
  "-L${ASCEND_TOOLKIT}/lib64"
  -lruntime
  -lascendcl
)

echo "[build_ascendc] Compiler : ${BISHENG_BIN} (arch=${NPU_ARCH})"
echo "[build_ascendc] Out dir  : ${OUT_DIR}"

echo "[build_ascendc] Building libdpa4c_v8_ascendc.so ..."
"${BISHENG_BIN}" "${COMMON_FLAGS[@]}" \
  "${SCRIPT_DIR}/dpa4c_v8_ascendc.asc" \
  -o "${OUT_DIR}/libdpa4c_v8_ascendc.so"

echo "[build_ascendc] Building libadam_fused17.so ..."
"${BISHENG_BIN}" "${COMMON_FLAGS[@]}" \
  "${SCRIPT_DIR}/adam_fused17_ascendc.asc" \
  -o "${OUT_DIR}/libadam_fused17.so"

echo "[build_ascendc] Built artifacts:"
ls -lh "${OUT_DIR}/libdpa4c_v8_ascendc.so" "${OUT_DIR}/libadam_fused17.so"
sha256sum "${OUT_DIR}/libdpa4c_v8_ascendc.so" "${OUT_DIR}/libadam_fused17.so"
