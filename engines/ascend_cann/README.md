# Huawei Ascend 910 (CANN 9.2.0) Swarm-A Engine Notes

Verified live on `openlibing-neXus002` (Dual-Die `Ascend910_9382`, 64 GB HBM × 2, `torch 2.14.0`, `torch_npu 2.14.0`).

## Key Hardware Discoveries Transferred & Learned
1. **Eliminating `aclrtMemcpy` during `NPUGraph` capture**:
   - Python tuple fancy-indexing (`G1_full[:, state.tri_r, state.tri_c]`) and slice assignment (`M[:, 0, 0] = ...`) triggered synchronous H2D copies inside `torch.npu.graph`.
   - Replacing with pre-cached flat `torch.index_select` indices and pure `torch.stack` unlocked full `NPUGraph` capture for BOTH training (`forward + backward + Adam`) and MD forces.
2. **CANN 9.2.0 `NonZero` / `NPUCachingAllocator` Pitfall**:
   - Calling `torch.where(mask)` on large `416×416` boolean matrices after `NPUGraph` capture corrupted int64 gather indices (`0x0101010101010101`).
   - Running periodic Verlet neighbor enumeration in vectorized CPU FP64 NumPy (~6 ms once every 50–100 MD steps = <0.1 ms amortized) and copying clean contiguous `int64/float32` edge arrays to NPU eliminated the fault 100%.
3. **Live Cross-Chip Reproduction of S5000 `KILL-003`**:
   - Naive `torch.amp.autocast(dtype=torch.bfloat16)` on narrow `DPA4C` layers (`channels=8`, `MLP=96`) was BOTH slower (`11.30 ms` vs `10.14 ms` FP32 on `A08`) AND failed KDA² Gate 5 (`bf16_force_rmse = 0.025–0.166 eV/Å`).
4. **CANN GE Kernel Fusion (`torchair max-autotune`)**:
   - Requires sourcing `/usr/local/Ascend/ascend-toolkit/set_env.sh` so `tbe` is on `PYTHONPATH`.
