---
name: dpa4c-5layer-opt
description: >-
  Full-stack 5-layer optimization methodology for AI4S MLIP (DPA4C) training and MD inference
  across heterogeneous chips (MTT S5000, Huawei Ascend 910, NVIDIA CUDA). Fuses NVlabs/kda
  EDA/KDA workflows with RSIBench-Infra SOL/GRM verification.
---

# DPA4C 5-Layer AI4S Optimization Playbook

Never default to micro-tuning a single kernel before checking higher-leverage layers. Always profile end-to-end first (`swarm_a_whole_engine_diagnosis`: Profile -> Scan -> Freeze), rank tasks by **SOL Headroom** (`1.0 - sol_score`), and walk the 5 layers in priority order:

1. **D1 · Math, Symmetry & Precision Algorithms** (*Highest cross-chip transfer: `1x -> 219x` Train, `+11-15%` Infer*):
   - Train: HBM static neighbor precompute (`OPT-TRN-001`) + analytic double-backward (`OPT-TRN-002`) + zero-geom-autograd separation (`OPT-TRN-005`).
   - Infer: `eflag=0/vflag=0` fast path with `dw_e0e1 == 0.0` (`OPT-INF-001`), Half-Edge Newton's 3rd Law for large `N >= 2000` (`OPT-INF-004/006`), exact 3-slice 6-term **Ozaki `fp16x6`** for FP32-grade matrix acceleration (`OPT-INF-003`), algebraic Bessel cancellation `rbf=sin(r*fk)*inv_r`.
2. **D2 · Computation Graph & Runtime Scheduling** (*Breaks launch-bound µs wall*):
   - Static device graphs (`NPUGraph` / `CUDAGraph` / `MUSAGraph`), fixed-capacity `E_cap = 1.25x E` zero-recapture MD buffers (`OPT-INF-005`), `K=500` multi-step training unroll + `single_sync_display=1` (`OPT-TRN-003`), C11 direct launches.
   - **KILL-001**: Never use cross-CTA software spinlock barriers (`1.3-2.1x` slower).
3. **D3 · MD Pipeline & Compliant System I/O** (*Critical once force kernel < 1.5 ms*):
   - Tight-skin Verlet (`6.35 A`), exact minimum-image fast path (`r_skin < 0.49 * L_min`), bit-packed `int64` vectorized CSR reverse-edge construction (`OPT-INF-008`: cut E2E `v8_AscendC` MD from `10.93ms -> 1.53ms/step`), compliant async MD I/O strictly preserving `os.fsync()`.
4. **D4 · Native Kernel, On-Chip SRAM & ISA** (*Breaks `913 -> 2` kernel launch floor*):
   - **KILL-002**: Never call unfused vendor BLAS for narrow channels (`channels=8`, `MLP=[96,96,96]`).
   - Fuse descriptor + Pair-FiLM + harmonics + narrow MLP inside on-chip UB/LDS/registers; zero register spills (`priv=0B`), deterministic zero-atomic CSR gather, shape-routed via Kernaut MAP-Elites QD Archive.
5. **D5 · Physical Conservation & Anti-Hack Verification** (*Immutable gate*):
   - Every candidate must pass `FiveStageJudge` (including Private Holdout + Graph Rebind), `KDA² 6-Gate` (`NVE drift < 1e-3 eV/atom/ps`, `Retention R >= 0.85`), and `GRM succ_quality` (transferable infra optimization veto).
