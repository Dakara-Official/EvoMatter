# NVIDIA CUDA (Colab PRO 6000 / H100 / A100) Swarm-A Engine Notes

Uses the exact same hardware-agnostic `dpa4c_analytic_engine.py`, `device_md.py`, and `swarm_a_bench.py` (`--device cuda:0`), unlocking:
- `v1`: Closed-form analytic force & 1st-order training (zero `create_graph=True`)
- `v2`: `torch.compile(..., mode="reduce-overhead")` (TorchInductor + Triton fused kernels)
- `v3`: `torch.cuda.CUDAGraph` static capture + Gate-3 Fresh-Tensor Replay verification + BF16/TF32 Tensor-Core audit

## Headless Execution (`google-colab-cli`)
Run zero-browser via:
```powershell
node C:\Users\dakara\Desktop\neXus-2027\evomatter\scripts\run_colab_h100.mjs
```
Hard-isolated to `evomatter-*` session names; automatically defers if an external GPU session (e.g. `infini-g4`) is currently active on the account.
