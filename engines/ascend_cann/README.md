# Huawei Ascend 910 (CANN 9.2.0) Swarm-A Engine

Verified live on `openlibing-neXus002` (Dual-Die `Ascend910_9382`, 64 GB HBM × 2, `torch 2.14.0`, `torch_npu 2.14.0`).

## Directory Layout
- **Production Native Ascend C Kernels & Drivers**:
  - `dpa4c_v8_ascendc.asc` + `dpa4c_v8_bench.py`: Flagship 2-kernel UB-resident inference & MD engine (`913 -> 2` launches, `28.71×` on A08-S, `18.97×` on `Li₆PS₅Cl_416`, `dw_e0e1 == 0.0`).
  - `adam_fused17_ascendc.asc` + `swarm_a_v6_train.py`: Flagship all-17-parameter fused Adam training engine (`5.29×` on A08, `2.38e-7` 5-step parity).
  - `swarm_a_v5_fused_scatter.py` & `swarm_a_bench.py`: Shared analytic force & benchmark utilities (also reused by the CUDA/Triton runner).
- **Live Silicon Audits & Ablations**:
  - `run_v8_flame_and_md_demo.py`: Real CANN `torch_npu.profiler` flame-chart, 1,000-step NVE drift audit, and 20s same-budget demo.
  - `swarm_a_scale_crossover.py`: Multi-scale `N=52..3,328` crossover (`v8_AscendC` vs `v6_half_edge` AI Cube path).
  - `run_4arm_dual_rsi_ablation.py`: Live 4-arm coupled Dual-RSI architecture ablation (`6.06×` vs cold start).
- **`archive/`**: Earlier evolution checkpoints (`v4`, `v5_train`, `v6_half_edge_bench`, `v7_AscendC`, experimental `v9_hybrid`, early `3arm` ablation) preserved for provenance.

## Key Hardware Discoveries Transferred & Learned
1. **Eliminating `aclrtMemcpy` during `NPUGraph` capture**: Replacing tuple fancy-indexing with pre-cached flat `torch.index_select` indices and `torch.stack` unlocked full `NPUGraph` capture for both training and MD.
2. **CANN 9.2.0 `NonZero` / `NPUCachingAllocator` Pitfall (`KILL-007`)**: Vectorized CPU FP64 periodic Verlet neighbor enumeration (~3 ms amortized) eliminates post-capture int64 index aliasing.
3. **Live Cross-Chip Reproduction of S5000 `KILL-003`**: Naive `BF16` autocast on narrow `DPA4C` layers failed KDA² Gate 5 (`force_rmse = 0.166 eV/Å`).
4. **Ascend `dav-2201` 10-bit `vrec`/`vrsqrt` Trap (`KILL-008`)**: Native Ascend C must use `Div + Sqrt` instead of approximate `vrec`/`vrsqrt` to maintain `< 1e-5` FP32 force accuracy.
