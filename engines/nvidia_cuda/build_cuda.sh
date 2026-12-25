#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

ARCH="${CUDA_ARCH:-}"
if [ -z "${ARCH}" ]; then
  ARCH="$(python3 -c 'import torch; ma, mi = torch.cuda.get_device_capability(0); print(f"sm_{ma}{mi}")' 2>/dev/null || echo "sm_80")"
fi

for src in dpa4c_v9_cuda dpa4c_v10_cuda dpa4c_v11_train_cuda dpa4c_v13_cuda dpa4c_v14_batch_md dpa4c_v14_readout_train_cuda dpa4c_v15_train_cuda dpa4c_v16_train_cuda dpa4c_v17_train_cuda dpa4c_v18_train_cuda; do
  if [ -f "${SCRIPT_DIR}/${src}.cu" ]; then
    echo "[build_cuda] Compiling ${src}.cu for ${ARCH} -> ${OUT_DIR}/lib${src}_${ARCH}.so"
    nvcc -O3 -std=c++17 -arch="${ARCH}" --shared -Xcompiler -fPIC \
      "${SCRIPT_DIR}/${src}.cu" \
      -o "${OUT_DIR}/lib${src}_${ARCH}.so"
    ls -lh "${OUT_DIR}/lib${src}_${ARCH}.so"
  fi
done
