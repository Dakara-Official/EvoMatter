# NVIDIA CUDA (RTX PRO 6000 Blackwell `sm_120` / H100 / A100) Swarm-A Engine

Verified live on **NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0)** across 3 closed-loop RSI iterations under real `hmz-core` (`evomatter run-swarms --chip nvidia_cuda`):

## Optimization Ladder & Real-Silicon Results (`evidence/swarm_a_nvidia_v3_full.json`, `swarm_a_nvidia_v6_train.json`)
- **`v5` / `v6` (`dpa4c_analytic_engine.py`, `dpa4c_v6_half_edge.py`)**: Closed-form analytic force + merged scatter / half-edge + `CUDAGraph` (`~6.0×` vs `v0`).
- **`v7` / `v8` (`triton_dpa4c_kernel.py`)**: Custom OpenAI Triton Fused Forward/Backward + CPU FP64 1D Cubic Hermite Spline (`M=512`, 64 KiB) + deterministic **Q26 `int64`** fixed-point atomics (`dw_e0e1 == 0.0`, `9.5–10.0×` vs `v0`, `0.625 ms` on `A08-S_256`).
- **`v9` (`dpa4c_v9_cuda.cu`, `dpa4c_v9_cuda_engine.py`, `build_cuda.sh`)**: Hand-written native **CUDA C++ 2-Kernel Zero-Atomic Engine** (`k1_dpa4c_fwd_readout_bwd_atom` with 96-wide ping-pong ResNet FittingNet + `k2_dpa4c_bwd_forces_zero_atomic` Newton's 3rd-law CSR force kernel + `k4/k5` fused BAOAB/NVE MD integrator + `k3` single-launch all-17-param fused Adam):
  - `A08-S (256)`: **`0.0348 ms`** (**`162.63×`** vs `v0` / **`2,087×`** vs LAMMPS, `SOL = 0.9960`, `dw_e0e1 == 0.0`)
  - `Li6PS5Cl (416)`: **`0.0369 ms`** (**`153.05×`** vs `v0`, `SOL = 0.9956`, `dw_e0e1 == 0.0`)
  - `OddN_13`: **`0.0287 ms`** (**`197.3×`** vs `v0`), `Li6PS5Cl (1,664)`: **`0.0859 ms`** (**`68.79×`**, `SOL = 0.9881`)
  - **E2E Fused MD (`CUDAGraph` + GPU-resident Verlet)**: **`0.0553 ms/step`** (`A08-S`) / **`0.0606 ms/step`** (`Li6PS5Cl`, **`1,200×`** vs LAMMPS, NVE drift `9.42e-6 eV/atom/ps`); **`204 ps`** 4-T × 3-seed MD in **`14.18 s`** (`R = 1.0003–1.0031`, `0` recompiles, Arrhenius `E_a = 0.2391 eV, R² = 0.9915`).
- **Training RSI (`swarm_a_nvidia_train_bench.py`)**: Static Geometry Separation + TorchInductor + `CUDAFusedAdam17` + `CUDAGraph`:
  - `A08 (B=16)`: **`27.82×`** (`0.64 ms`, `SOL = 0.9662`, 5-step Adam err `2.38e-7`)
  - `Li6PS5Cl (B=8)`: **`22.24×`** (`0.76 ms`, `SOL = 0.9580`, 5-step Adam err `2.38e-7`)

## Build & Run
```bash
bash engines/nvidia_cuda/build_cuda.sh
python engines/nvidia_cuda/swarm_a_nvidia_triton_bench.py --root . --out runs/swarm_a_cuda_v3_full.json
python engines/nvidia_cuda/swarm_a_nvidia_train_bench.py --root . --out runs/swarm_a_nvidia_v6_train.json
```
