---
name: ascend910-hardware
description: >-
  Empirical hardware specs, micro-probed precision traps, compilation flags, and multi-scale
  crossover laws for Huawei Ascend 910 (Ascend910_9382 / dav-2201, CANN 9.2.0).
---

# Huawei Ascend 910 (`dav-2201`) Hardware Skill & Cases

## Verified Architecture Facts (`openlibing-neXus002`)
- **Compute**: `48` AI Vector (AIV) cores (`192 KiB` UB SRAM per core) + `24` AI Cube cores, `192 MB` L2 Cache, `64 GB x 2` HBM.
- **Native Compile**: `source /usr/local/Ascend/ascend-toolkit/set_env.sh && bisheng --npu-arch=dav-2201 -x asc -fPIC -shared -O3 <file>.asc -o lib<file>.so`.

## Verified High-Payoff Patterns
- **`v8_AscendC` (`OPT-INF-007`)**: Pins all `109 KiB` DPA4C weights in `192 KiB` UB, `TILE=96` (`100%` single-tile), L2-cached `W^T` pure 2-way interleaved `Axpy` FittingNet backward, algebraic Bessel cancellation -> collapses **`913` ACLNN launches -> `2` native kernels** (`0.736ms` A08-S `28.7x/98.8x LAMMPS`, `1.085ms` Li6PS5Cl_416 `18.97x/67.0x LAMMPS`, `0.126ms` OddN-13 `157.3x`).
- **Multi-Scale QD Crossover (`OPT-INF-006`)**: Route `N <= 2,000` to `v8_AscendC` (AIV UB-resident) and `N >= 2,500` (`3,328`: `7.44ms` vs `7.88ms`) to `v6_half_edge` (50% fewer edges + 24 AI Cube Cores).
- **Fused Training (`OPT-TRN-005`)**: `libadam_fused17.so` launches 17 parallel AIV cores to fuse Adam + bias-correction + `zero_grad` inside NPUGraph (`5.29x` A08, `2.38e-7` 5-step parity).

## Mandatory Kill Ledger (`cases.md`)
- **`KILL-008`**: `AscendC::Reciprocal` & `AscendC::Rsqrt` are 10-bit approximations (`max_abs=4.06e-3`). ALWAYS use `AscendC::Div(ones, x)` & `AscendC::Sqrt` (`0.000e+00` IEEE FP32).
- **`KILL-009`**: `torch_npu` async `TaskQueue` races raw `ctypes` Ascend C launches (`max|dF|=2.170`!). Keep pipeline self-contained inside Ascend C (`v8`) OR enforce `TASK_QUEUE_ENABLE=0`.
- **`KILL-010`**: 2-pass AIV + PyTorch Cube split (`v9_Hybrid`) loses `0.35-0.64x` vs single-pass `v8_AscendC` across `N=416..3328`.
- **Ascend C Sync Rules**: `PipeBarrier<PIPE_V>()` is intra-pipe ONLY; cross-pipe requires `HardEvent` `SetFlag/WaitFlag`; no C++ lambdas or `double` inside `__aicore__` (use Kahan FP32).
