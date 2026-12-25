#!/usr/bin/env bash
# Build Native NVIDIA CUDA Production Shared Libraries for EvoMatter Swarm A:
#   1. libdpa4c_v13_cuda_<arch>.so       (standalone inference, linked-cell CSR & single-replica BAOAB)
#   2. libdpa4c_v14_batch_md_<arch>.so   (batched multi-replica Zero-COM BAOAB / NVE MD)
#   3. libdpa4c_v22_train_cuda_<arch>.so (standalone pure-FP32 training + Direct Adam17 + batch scheduler)
#
# Usage:
#   bash engines/nvidia_cuda/build_cuda.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

ARCH="${CUDA_ARCH:-}"
if [ -z "${ARCH}" ]; then
  ARCH="$(python3 -c 'import torch; ma, mi = torch.cuda.get_device_capability(0); print(f"sm_{ma}{mi}")' 2>/dev/null || echo "sm_80")"
fi

for src in dpa4c_v13_cuda dpa4c_v14_batch_md dpa4c_v22_train_cuda; do
  echo "[build_cuda] Compiling ${src}.cu for ${ARCH} -> ${OUT_DIR}/lib${src}_${ARCH}.so"
  nvcc -O3 -std=c++17 -arch="${ARCH}" --shared -Xcompiler -fPIC \
    "${SCRIPT_DIR}/${src}.cu" \
    -o "${OUT_DIR}/lib${src}_${ARCH}.so"
  ls -lh "${OUT_DIR}/lib${src}_${ARCH}.so"
done
