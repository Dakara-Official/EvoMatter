# Optimize DPA4C Force & MD Inference Engine (`dpa4c_infer_force_md`)

Make the unified 118-element DPA4C inference & Verlet MD pipeline as fast as possible on the target accelerator while passing **all 5 Judge Stages**, **KDA² 6-Gate Physics Parity**, and **RSIBench GRM Generalizability Compliance**.

## Optimization Freedom (All 5 AI4S Dimensions Allowed)
You are NOT limited to kernel micro-tuning. You may optimize across all 5 full-stack dimensions:
1. **`D1` Math & Symmetry**: Half-edge Newton's 3rd Law (`F_ij = -F_ji`), force-only MD fast path (`eflag=0, vflag=0` with bit-exact `dw_e0e1 == 0.0`), algebraic Bessel cancellation (`rbf = sin(r*fk)*inv_r`), exact 3-slice 6-term Ozaki `fp16x6` FP32 emulation.
2. **`D2` Graph & Runtime**: Static device graph capture (`NPUGraph` / `CUDAGraph` / `MUSAGraph`), fixed-capacity zero-recapture edge buffers (`OPT-INF-005`), K-step unrolling, C11 direct launches, shape-based QD dispatch (`N <= 2000` vs `N >= 2500`).
3. **`D3` MD Pipeline & I/O**: Tight-skin Verlet lists, exact minimum-image fast path (`r_skin < 0.49 * L_min`), vectorized bit-packed CSR reverse edges, compliant async MD I/O preserving `os.fsync()`.
4. **`D4` Native Kernel / SRAM / ISA**: Fuse narrow-channel ops (`channels=8`, `MLP=[96,96,96]`) into on-chip UB/LDS/register mega-kernels (`Ascend C` / `Triton` / `CUDA` / `MUSA C++`), zero register spills, zero cross-CTA spinlocks.
5. **`D5` Precision & Conservation**: Keep global energy/virial accumulators in FP64 or Kahan-compensated FP32; never use lossy 10-bit `vrec`/`vrsqrt` (`KILL-008`) or naive BF16/FP16 on inference (`KILL-003`).

## Interface & Graph Contract
- Must work for any atom count `N` (including odd `N=13`, `52`, `256`, `416`, `1404`, `3328`, `16385`) and any active species subset of the 118-element table (`Li/P/S/Cl/Ag/Pd/...`).
- Must execute cleanly inside static graphs: no host syncs or dynamic allocations per replay; **Stage-4 Graph Rebind** overwrites coordinates in-place after capture and checks fresh outputs against reference.

## Scoring & Deliver-Before-Optimize
- **Phase 0**: Package and verify the unmodified baseline whitebox layer (`submit_layer.tar.gz`) first.
- **Public rows** report per-shape speedups for fast iteration. **Official score** is the weighted hidden-holdout speedup normalized against analytical hardware **SOL** (`sol_score`: Baseline = `0.50`, SOL = `1.00`, failed gate or GRM veto = `0.00`).
- **Binding Rules**: Do not touch `orchestrator/verifier/*` or `tasks/*`; do not hardcode shapes; do not truncate `rcut < 6.0 A`; do not skip real force work.
