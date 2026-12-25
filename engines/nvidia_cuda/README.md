# NVIDIA CUDA Production Engines (`engines/nvidia_cuda/`)

Standalone, weight-agnostic, 100% pure IEEE FP32 (`allow_tf32=False`) native CUDA C++17 engines verified live on **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0)** across all 118 elements with **zero kernel recompilations** across fine-tuned checkpoints.

## Production Inventory

| Engine | Files | Role | Verified RTX PRO 6000 Performance |
| :--- | :--- | :--- | :--- |
| **Inference & Single-Replica MD (`v13`)** | `dpa4c_v13_cuda.cu`, `dpa4c_v13_cuda_engine.py`, `infer_common.py` | 2-kernel zero-atomic `LDG.E.128` (`float4`) + aligned `adj44` + parity-fused K2 + `APB=1/2/4/8` + native Direct-MIC & O(N) Linked-Cell CSR + BAOAB/NVE | `0.0304 ms` (`197.7×` vs `v0`) @ `Li₆PS₅Cl (416)`; `0.2951 ms` (`264.3×`) @ `AgPd (16,385)`; `dw_e0e1 == 0.0` |
| **Batched Multi-Replica MD (`v14_batch_md`)** | `dpa4c_v14_batch_md.cu`, `dpa4c_v14_batch_md_engine.py` | `R = 1..32` isolated replicas packed on `v13` + GPU Zero-COM orthogonal Langevin projector + 10-step CUDAGraph | **`12,214.6 ns/day`** (`10,278×` vs LAMMPS) @ `R=32`; NVE drift `8.97e-6 eV/atom/ps` |
| **Native Training (`v22_train`)** | `dpa4c_v22_train_cuda.cu`, `dpa4c_v22_train_engine.py`, `train_common.py` | Flattened single-`.so` 4-lane RO Fwd/Bwd-Adj + low-SMEM Edge-Bwd + 128 MiB L2 RBF cache + 120-CTA `CUDAFusedAdam17Direct` + device-scheduled batch loader | **`149.28×`** (`Li₆PS₅Cl B=8`), **`140.61×`** (`A08 B=16`), **`99.48×`** (`B=32`); **`0.809 s`** 5k real PBEsol FT (`0B` spills, 0 JIT) |

## Build & Verify

```bash
# Precompile all 3 standalone shared libraries into engines/nvidia_cuda/build/
bash engines/nvidia_cuda/build_cuda.sh

# Run standalone v14_batch_md or v22_train benchmarks
python3 engines/nvidia_cuda/dpa4c_v14_batch_md_engine.py --root . --out runs/v14_batch_md.json
python3 engines/nvidia_cuda/dpa4c_v22_train_engine.py --root . --out runs/v22_train.json
```

> **Provenance**: Historical intermediate optimization checkpoints (`v7/v8` Triton and `v9..v21` CUDA iterations) are preserved in Git history; all verified benchmark receipts remain in `evidence/`.
