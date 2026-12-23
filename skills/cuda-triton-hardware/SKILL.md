---
name: cuda-triton-hardware
description: >-
  NVIDIA CUDA / OpenAI Triton / CUDAGraph optimization rules for DPA4C MLIP training and MD
  inference (A100 sm_80, H100/H200 sm_90, PRO 6000 sm_120).
---

# NVIDIA CUDA & OpenAI Triton Hardware Skill

## Core Optimization Rules
- **Inference Precision**: Always pass `allow_tf32=False` in Triton `tl.dot` for strict FP32 inference, or implement exact 3-slice 6-term Ozaki `fp16x6` on FP16 Tensor Cores (`312 TF/s` on A100 vs `19.5 TF/s` FP32 -> `~2.6x` theoretical FP32-grade gain!).
- **Fused Edge Kernels (`engines/nvidia_cuda/triton_dpa4c_kernel.py`)**: Keep radial Bessel + algebraic cancellation (`sin(r*fk)*inv_r`), SwiGLU, Pair-FiLM, and spherical harmonics register-resident inside fused forward/backward Triton kernels; wrap inside `torch.cuda.CUDAGraph` with `OPT-INF-005` fixed-capacity `E_cap` buffers.
- **Graph Rebind Hygiene**: Always run Stage-4 `rebind_graph_inputs` after `CUDAGraph` capture to verify fresh coordinate updates produce `<1e-4` error against eager FP32 oracle.
- **Training**: Combine `OPT-TRN-001` HBM static precompute + `OPT-TRN-002` analytic double-backward + `CUDAGraph` + selective TF32/BF16 Tensor-Core backmix (verified by dual-seed convergence).
