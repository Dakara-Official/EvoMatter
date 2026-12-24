#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

ARCH="${CUDA_ARCH:-}"
if [ -z "${ARCH}" ]; then
  ARCH="$(python3 -c 'import torch; ma, mi = torch.cuda.get_device_capability(0); print(f"sm_{ma}{mi}")' 2>/dev/null || echo "sm_80")"
fi

echo "[build_cuda] Compiling dpa4c_v9_cuda.cu for ${ARCH} -> ${OUT_DIR}/libdpa4c_v9_cuda.so"
nvcc -O3 -std=c++17 -arch="${ARCH}" --shared -Xcompiler -fPIC \
  "${SCRIPT_DIR}/dpa4c_v9_cuda.cu" \
  -o "${OUT_DIR}/libdpa4c_v9_cuda.so"
echo "[build_cuda] Built: $(ls -lh "${OUT_DIR}/libdpa4c_v9_cuda.so")"
