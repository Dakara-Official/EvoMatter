# Optimize DPA4C Fused Training Step (`dpa4c_train_step_fused`)

Optimize the full DPA4C training iteration (`energy + force forward -> analytic double-backward -> 17-parameter Adam update`) while preserving exact gradient parity and full-horizon convergence.

## Allowed 5-Layer Optimization Dimensions
1. **`D1` Math & Algo**: HBM-resident static neighbor graph & parameter-independent geometry precompute (`OPT-TRN-001`), forward-over-reverse analytic double-backward eliminating `create_graph=True` (`OPT-TRN-002`), zero-geom-autograd separation (`OPT-TRN-005`).
2. **`D2` Graph & Runtime**: Static graph capture (`NPUGraph` / `CUDAGraph` / `MUSAGraph`), multi-step `K=500` replay + `single_sync_display=1` (`OPT-TRN-003`), C11 direct multi-launch (NO cross-CTA spinlocks `KILL-001`).
3. **`D4` Native Kernel**: Single-launch fused All-17 Adam (`libadam_fused17.so`), fused radial/FittingNet backward, deterministic `int32` reduction bins.
4. **`D5` Precision**: Selective BF16/TF32 matrix-core backmix ONLY with FP32 master weights, FP32 Adam moments, FP64 loss reduction, and **strict dual-seed full-horizon RMSE `<= 1.0005x` FP32 baseline** (especially on narrow-cliff chemistries like `G06` and `Li6PS5Cl`).

## Binding Rules
- Do not freeze backbone weights, alter learning-rate recipe, or skip validation batches.
- Must verify all 17 parameter gradients (`rel_err < 5e-4`) and 5-step Adam trajectory (`max_err < 1e-5`) vs exact FP32 autograd + `torch.optim.Adam`.
