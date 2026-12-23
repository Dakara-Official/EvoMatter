---
name: s5000-mp31-hardware
description: >-
  Empirical ISA rules, Ozaki fp16x6 inference contract, compiler flags, and Kill Ledger
  distilled from our verified 141.49x Moore Threads MTT S5000 (mp_31) DPA4C campaign.
---

# Moore Threads MTT S5000 (`mp_31`) Hardware Skill

## Verified Breakthroughs (`Attempt #174184`: `141.4925x` Cloud)
- **Ozaki `fp16x6` SQMMA Inference (`OPT-INF-003`)**: Exact 3-slice 6-term FP16 matrix emulation recovers FP32 force/NVE parity while unlocking Tensor throughput (`29.42x -> 32.71x` cloud infer GM). Never use lossy `fp16x3`/TF32/AMP on inference.
- **FP32 Hardware SFU + FP64 Accumulator Isolation**: `rsqrtf/__expf/1-SFU tanh` (`2.04x`) and SFU `sqrt+rcp` Adam (`2.11x`) with FP64 global E/V sums.
- **Zero-Spill Compiler Gate**: Enforce `priv=0B`, `BST4=0`, `DFDIV=0`, `TRITON_CACHE_FILES=0` across all 644/644 whitebox kernels (use `-mtgpu-load-store-opt=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false`).
- **Training Pipeline**: `K=500` MUSAGraph unroll (`OPT-TRN-003`), C11 direct launch (`<1 us`), 3-launch BF16 backmix (`A08 782x`, `G06 602x` passing strict 120k dual-seed gate), deterministic `int32 4-bin` `F_SELF` (`A01 488x`).

## Mandatory Kill Ledger
- **`KILL-001`**: Cross-CTA software spinlock barriers (`25-75 us` stall, `1.3-2.1x` slower).
- **`KILL-002`**: Unfused `muBLAS` for narrow 96-wide MLP (`243 us` vs `152.5 us`).
- **`KILL-003`**: Memory-only BF16 packing without MMA Tensor Cores (slower AND fails G06 gate).
