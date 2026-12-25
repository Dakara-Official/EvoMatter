# Huawei Ascend 910 (CANN 9.x) Production Engines (`engines/ascend_cann/`)

Standalone native Ascend C (`dav-2201`) kernels and drivers verified live on **Ascend 910C (`Ascend910_9382`, CANN 9.2.0)** and **Ascend 910B4 (CANN 9.0.0, pure `libascendcl.so` with zero `torch_npu`)** across **16/16 chemistries (10 material classes + 2 solid-solid interfaces, 21 elements, 0 kernel recompilations)**.

## Production Inventory

| Component | Files | Role & Verified Silicon Receipts |
| :--- | :--- | :--- |
| **Native Inference & MD (`v8_AscendC`)** | `dpa4c_v8_ascendc.asc`, `dpa4c_v8_bench.py` | 2-kernel UB-resident zero-atomic Ascend C engine (`TILE=96`, `913 -> 2` launches): `28.71×` on `A08-S (256)`, `18.97×` on `Li₆PS₅Cl (416)` (`910C`), `22.64×` & 16/16 chemistries + 14× NVE PASS (`910B4`), `dw_e0e1 == 0.0`, retention `R = 0.9998`. |
| **Fused 17-Param Training Optimizer** | `adam_fused17_ascendc.asc` | Single-launch 17-parameter fused Adam + bias-correction + zero-grad (`libadam_fused17.so`, `NPUGraph`-safe, `5.29×` on A08, `2.38e-7` 5-step parity). |
| **Merged-Scatter Analytic Reference** | `swarm_a_v5_fused_scatter.py` | Pure-PyTorch merged `[E, 42]` scatter/gather analytic force kernel used by parity audits and Ascend campaigns. |
| **Build Script** | `build_ascendc.sh` | Compiles `libdpa4c_v8_ascendc.so` and `libadam_fused17.so` via `bisheng -x asc --npu-arch=dav-2201`. |

## Build

```bash
bash engines/ascend_cann/build_ascendc.sh
```

## Key Hardware Rules Encoded
- **Strict FP32 Div + Sqrt (`KILL-008`)**: Uses exact `Div` + `Sqrt` instead of Ascend `dav-2201` 10-bit approximate `vrec`/`vrsqrt` to keep force accuracy `< 1e-5 eV/Å`.
- **Zero `aclrtMemcpy` in `NPUGraph` (`KILL-007`)**: Uses pre-cached flat `torch.index_select` indices and 8-aligned padded CSR with vectorized reverse-edge maps.
- **No Naive BF16 Autocast (`KILL-003`)**: Preserves strict IEEE FP32 across narrow DPA4C descriptor/readout layers.

> **Provenance**: Historical Ascend `v4..v7` and experimental `v9` checkpoints live in Git history; all live silicon receipts remain in `evidence/`.
