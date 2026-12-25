<div align="center">

# EvoMatter

**A Layered Dual-RSI Platform for Autonomous Materials Discovery Built on a Self-Evolving Cross-Chip Compute Foundation**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
  <a href="PROGRESS.md"><img src="https://img.shields.io/badge/Progress-W1–W2%20Live-0D9488?style=for-the-badge" alt="Weekly Progress" /></a>
</p>

<p>
  <b>English</b> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

**Hackbridge × neXus AI Hackathon 2027 · Track 03: AI for Science**  
Team: **RSI AI for Scientific Discovery**

</div>

> **Science, evolving itself — powered by a self-evolving cross-chip compute foundation.**  
> **Swarm A (Foundational Compute RSI)** continuously evolves weight-agnostic, 10–100× accelerated machine-learning interatomic potential (MLIP) engines across heterogeneous accelerators. Standing cleanly on top of that decoupled compute foundation, **Swarm B (Autonomous Materials Discovery RSI)** rapidly iterates finetuning, long-horizon molecular dynamics (MD), and statistically rigorous discovery — turning hardware evolution directly into order-of-magnitude faster, more reliable science under the exact same hardware and time budget.

![EvoMatter v3.0 Layered Dual-RSI Architecture](docs/assets/EvoMatter-en-16x9.png)

---

## Project Overview

1. **The Problem**:  
   Universal machine-learning interatomic potentials (such as DPA / Deep Potential) are transforming computational materials science, yet frontline research faces a fundamental compute-foundation bottleneck. On domestic heterogeneous accelerators (Huawei Ascend 910B/910C, Moore Threads MTT S5000) and mainstream NVIDIA GPUs, stock PyTorch finetuning and MD suffer from hundreds of tiny kernel launches per step, frequent neighbor-list graph recaptures, and second-order autograd overhead — pushing step latency to tens of milliseconds. Under finite compute budgets, trajectories remain too short and replicate counts too small, trapping low-temperature diffusion studies (e.g., `250–300 K` solid-state battery electrolytes) in statistical noise. Meanwhile, existing AI Scientist systems invoke static slow simulators without the ability to evolve their underlying compute stack or enforce physical conservation and anti-hallucination gates.

2. **Our Approach (Layered Compute Foundation → Fast Scientific Iteration)**:  
   EvoMatter organizes two decoupled Recursive Self-Improvement (RSI) swarms vertically across a weight-agnostic engine contract and an immutable SHA-256 judge boundary:
   - **Foundational Layer · Swarm A (Cross-Chip Compute RSI)**: Continuously runs offline profiling (Flame-Chase), analytical Speed-of-Light (SOL) Roofline modeling, native kernel synthesis/fusion, 6-gate anti-reward-hacking + 5-stage evaluation, and same-device 4-leg ABBA timing across Ascend 910, MTT S5000, and NVIDIA CUDA. Verified weight-agnostic engines are published atomically via OCI whitebox layers into a MAP-Elites Quality-Diversity (QD) archive and distilled into the EvoKernel knowledge base + cross-chip Kill Ledger.
   - **Upper Application Layer · Swarm B (Autonomous Materials Discovery RSI)**: Decoupled completely from low-level hardware kernels, Swarm B resolves verified high-SOL engines by workload envelope over our unified 118-element DPA4C runtime to rapidly iterate DFT finetuning, multi-temperature/multi-seed long-horizon MD, Arrhenius / Van Hove / RDF statistics, and 6-criterion physics rubric auditing. Because the foundation compresses step latency from tens of milliseconds down to `~1 ms`, Swarm B achieves `10–100×` longer trajectories and tighter confidence intervals within the same wall-clock budget.
   - **End-to-End Execution Flow (`workflows/dual_swarm_root`)**:
     ```text
     Science Goal / Budget ─▶ Upper Swarm B (`swarm_b_science_discovery`) queries `DecoupledEngineRegistry` by workload envelope
       ├─ High-SOL verified engine hit (e.g. Ascend `v8_AscendC` / `v6_half_edge`) ─▶ 0-recompile rapid finetuning & long-horizon MD ─▶ 6-criterion Physics Rubric ─▶ Observation Graph & AutoSkills
       └─ Low-SOL bottleneck envelope hit ─▶ emits async `ComputeDemandSignal` downward ─▶ Compute-ROI gate ─▶ Foundational Swarm A (`swarm_a_flame_chase`) queries EvoKernel KB & Kill Ledger ─▶ isolated Cell native kernel synthesis ─▶ SHA-256 Immutable Judge (6-Gate + 5-Stage + SOL/GRM) ─▶ atomic OCI layer updates Registry ─▶ Swarm B immediately reuses faster engine
     ```

3. **Technology Stack**:  
   - **Unified v3.0 Clean-Core Orchestration**: Synthesizes `NVlabs/kda` isolated Cell staging (`tightened()` fence) & 5-stage Judge, `RSIBench-Infra` Deliver-Before-Optimize OCI whitebox layers / SOL / GRM rubrics, and `EvoScientist` persistent observation graphs & AutoSkills onto 9 standard **Humanize (`hmz`)** Flowverse workflows (`workflows/`) with unified `evomatter` / `accel-run` Python CLIs (`pyproject.toml`, `src/evomatter/`). All judges reside inside the SHA-256-locked read-only boundary `src/evomatter/judge/`.
   - **Three-Chip Native Accelerator Stack (3/3 Real-Silicon Verified)**: Huawei Ascend 910 (hand-written native **Ascend C** `dav-2201` 2-kernel UB-resident engine + fused all-17-parameter Adam + zero-recapture `NPUGraph`), Moore Threads MTT S5000 (native MUSA C++ `.mu`/`.mubin` verified knowledge seed `141.49×`), and **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)** (OpenAI **Triton** Q26-deterministic Hermite Spline + native **CUDA C++** `v9 → v10 → v13` Multi-Atom APB=1/2/4/8 L2-Reuse, `LDG.E.128` + `adj44` + Parity-Fused K2, Native $O(N)$ Linked-Cell Verlet & 5-step Fused BAOAB/NVE `CUDAGraph` + pure-FP32 hybrid `v12` native CUDA FittingNet + `CUDAFusedAdam17` training).
   - **Zero-Install 3D Interactive Web Platform**: Pure Node.js server + 60-FPS 3D Canvas atomic trajectory renderer + SVG scientific plots (`web/`, 5-page Apple-minimalist prototype with live cryptographic integrity audits).

4. **Verified Real-Silicon Progress (as of 2026-12-25, 100% Measured on Hardware)**:  
   - See **[PROGRESS.md](PROGRESS.md)** for weekly logs & domestic-chip debugging milestones, and **[docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)** for the full architecture specification.
   - **Foundational Compute Breakthroughs (Huawei Ascend 910 `Ascend910_9382`, CANN 9.2.0)**:
     - Native `v8_AscendC` collapses **`913 → 2` kernel launches/step (`456.5×` reduction**, verified via real `torch_npu.profiler`): `A08-S (256)` reaches **`0.736 ms` (`28.71×` vs `v0` / `98.75×` vs LAMMPS)** and `Li₆PS₅Cl (416)` reaches **`1.085 ms` (`18.97×` vs `v0` / `67.01×` vs LAMMPS)**, passing 6/6 scales (`N = 13..3,328`) across all 6 KDA² gates (`dw_e0e1 == 0.0`, 1,000-step NVE drift `1.31e-5 eV/atom/ps`).
     - Native Ascend C fused all-17-parameter Adam (`v6_train`) achieves **`5.29×`** on `A08 (B=16)` (`2.38e-7` 5-step parity).
     - Live 4-arm Dual-RSI architecture ablation proves **`6.06×`** higher E2E MD throughput over cold-start search (`50% → 100%` valid hit rate), and multi-scale crossover (`v6_half_edge` `7.44 ms` beating AIV-only `v8` `7.88 ms` at `N = 3,328`) empirically validates MAP-Elites QD routing.
   - **Weight-Agnostic Decoupling Proof & `981 ps` Real Production MD**:
     - **Zero-Recompile Decoupling Proof** ([swarm_b_v2_evoscientist_campaign.json](evidence/swarm_b_v2_evoscientist_campaign.json)): The exact same compiled `libdpa4c_v8_ascendc.so` achieves **Speedup Retention `R = 0.9960–1.0058`** (mean `0.9998`, `max|ΔF| <= 9.42e-6`, `dw_e0e1 == 0.0`) across 3 distinct post-training weight states (118-elem Base, 5k-step PBEsol Electrolyte FT, Live AgPd Alloy FT).
     - **Total `981 ps` Real Production MD** = **`540 ps`** 6-temperature `Li₆PS₅Cl` Arrhenius study (`300–700 K` `R² = 0.9801`, `Eₐ = 0.130 eV`, [swarm_b_science_results.json](evidence/swarm_b_science_results.json)) + **`297 ps`** 3-phase halide-doping study (`Li₇PS₆ → Li₆PS₅Cl → Li₅PS₄Cl₂` monotonically boosts $D_{\mathrm{Li}}$ by `+29%–34%`, [argyrodite_halide_doping_v8_long.json](evidence/argyrodite_halide_doping_v8_long.json)) [= **`837 ps`** solid-state electrolyte] + **`144 ps`** `2000 K` melt-quench liquid `AgPd` alloy (`25% / 50% / 75% Ag`), atop a 5,000-step PBEsol finetune cutting test F-RMSE `156.6 → 69.1 meV/Å`.
   - **Chip #3 Real-Silicon 9-Iteration RSI Breakthrough (NVIDIA RTX PRO 6000 Blackwell `sm_120`, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0)**:
     - Executed live under **real `hmz-core`** (`187` symbols, `9/9` workflows, KDA `tightened()` fence, RSIBench Stage-0 GRM & atomic OCI whitebox layers, [hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json)):
     - **Swarm A Inference (`v0 → v7_triton → v8_triton_spline → v9 → v10_apb_cell → v13_vec128_parity`)**: Multi-atom APB=1/2/4/8 L2 weight-reuse + `LDG.E.128` (`float4`) + 16-byte aligned `adj44` + exact spherical-harmonic parity-fused K2 + strict $O(N)$ CUDA Linked-Cell Verlet (`0.34 ms` vs `3.22 GB` $O(N^2)$ PyTorch!) achieves **7/7 scales PASS (`dw_e0e1 == 0.0`, 0 atomics, pure FP32)**: `OddN_13` **`0.0246 ms`**, `A08-S (256)` **`0.0307 ms` (`193.5×` vs `v0`, 5-step NVE MD `0.0356 ms/step` = `2.43 ns/day` = `2,044.3×` LAMMPS!)**, `Li₆PS₅Cl (416)` **`0.0304 ms` (`197.7×`, NVE `0.0373 ms` = `1,950.0×` LAMMPS)**, `Li₆PS₅Cl (1,664)` **`0.0492 ms` (`1.66×` vs v9)**, `Li₆PS₅Cl (3,328)` **`0.0841 ms` (`172.4×`, NVE `0.1092 ms` = `665.7×` LAMMPS)**, `AgPd (8,192)` **`0.1756 ms`**, and **`AgPd (16,385, 1.11M edges)` `0.2951 ms` (`1.885×` vs v9, `264.3×` vs v0)** ([swarm_a_nvidia_v10_scale.json](evidence/swarm_a_nvidia_v10_scale.json), [swarm_a_nvidia_v13_scale.json](evidence/swarm_a_nvidia_v13_scale.json)).
     - **Swarm A Training (`v0 → v6 → v7_inductor → v12_hybrid → v14_native_ro → v15_zerospill → v16_zero_cublas → v17.2_100pct_native_cuda_dag`)**: Eliminating EVERY SINGLE cuBLAS SGEMM, TorchInductor/Triton op, PyTorch autograd node, and cold-start JIT stall (`0.003 s` setup!) via Wigner-3j self-adjoint Readout, `H_TILE=8 LDS.128` 0B-stack-frame RadMLP, sorted-`dst` Hillis-Steele warp-segmented scatter, `__ballot_sync` PairFiLM reduction, 120-CTA `CUDAFusedAdam17Direct` (`2.2 µs`), and **CUDAGraph Multi-Stream DAG Fork-Join** (`25–26` total launches/step, down from `361`!), **100% pure IEEE FP32 (`allow_tf32=False`, `conv_ratio = 0.999999–1.000002`)** achieves: `Li₆PS₅Cl (B=8)` **`117.22×` (`0.1875 ms`, `3.21×` vs v12!)**, `A08 (B=16)` **`104.68×` (`0.1650 ms`, `2.56×` vs v12, `3.90×` vs Inductor `v7`!)**, and `Li₆PS₅Cl (B=32, 1,664 atoms / 72K edges)` **`83.58×` (`0.3017 ms`, `4.27×` vs v12, `51.1 µs` real SM DAG overlap!)** ([swarm_a_nvidia_v16_train.json](evidence/swarm_a_nvidia_v16_train.json), [swarm_a_nvidia_v17_train.json](evidence/swarm_a_nvidia_v17_train.json)).
     - **Real End-to-End 5,000-Step Zenodo 18902499 PBEsol Fine-Tuning in `1.25 SECONDS`**: Replacing `v0` (`96.2 s`) and `v12` (`68.7 s` incl. Inductor JIT), `v17.2_train` completes **all 5,000 multi-stoichiometry steps in `1.25 s` total wall-clock (including `0.003 s` setup — `77.0×` vs v0, `55.0×` vs v12!)** with bit-exact zero-padding (`dE = 0.00e+00`, `rel_dGrad = 8.18e-7`) and full held-out Test F-RMSE `156.3 → 74.8 meV/Å` & shifted E-RMSE `6.21 → 1.94 meV/atom` ([swarm_a_b_finetune_speedup_pro6000.json](evidence/swarm_a_b_finetune_speedup_pro6000.json)).
     - **Swarm B `8.33 ns` PRO 6000 Frontier Discovery (`9.315 ns` Total across 3 Material Classes!) & Live Closed-Loop RSI**: Across **`2.001 ns`** Mega-Science (`94.84 s`, `R = 1.0028–1.0245` with `0` recompiles, `Eₐ = 0.132 eV / R² = 0.9917`, `N=3,328` CI collapse `±37.3% → ±6.4%`, [swarm_b_pro6000_mega_science.json](evidence/swarm_b_pro6000_mega_science.json)), **`4.404 ns`** Zero-COM `3.0 ns @ 300 K` Room-Temp Resolution (`SCI-KILL-001` RESOLVED: `β = 0.608 → 0.834`, `D_Li = 4.50e-7`, `σ = 65.4 mS/cm ±18%`, `SCI-KILL-004` fixed via $P = I - u u^T$ cutting `FW_MSD 54×` to `0.371 Å²`) + 7-Phase `Cl/Br/I` Volcano ([swarm_b_pro6000_roomtemp_3ns_volcano.json](evidence/swarm_b_pro6000_roomtemp_3ns_volcano.json)), AND **`1.693 ns`** **Material Class #3 + Vacancy Doping** (`75.82 s`, `0` recompilations, [swarm_b_pro6000_material_class3_lgps_he.json](evidence/swarm_b_pro6000_material_class3_lgps_he.json)):
       - **Material Class #3: Tetragonal LGPS `Li₁₀GeP₂S₁₂` (`P4₂/nmc`, 400 atoms, Zero-Shot `Ge Z=32`)**: NVE drift `1.02e-6 eV/atom/ps`, rock-solid `GeS₄/PS₄` crystal (`FW_MSD = 0.179–0.306 Å²`), reproducing textbook **1D $c$-axis channel anisotropy `D_z / D_xy = 3.24× (400 K), 2.49× (500 K), 2.84× (600 K), 2.64× (700 K)`** with `Eₐ(3D) = 0.145 eV (R² = 0.9973)`, **6/6 Physics Rubric PASS**, and AutoSkill #3 (`skills/science-lgps-anisotropic-channels/SKILL.md`)!
       - **Aliovalent Vacancy Doping (`Li₆₋ₓPS₅₋ₓCl₁₊ₓ`, `x = 0 → 1`) + High-Entropy `Li₆PS₅(Cl₁/₃Br₁/₃I₁/₃)` @ `600 K`**: Monotonic superionic boost **`860.1 → 1,106.1 (Li₅.₅PS₄.₅Cl₁.₅, +28.6%) → 1,357.6 mS/cm (Li₅PS₄Cl₂, +57.8%)`** paired with lattice softening (`FW_MSD 0.522 → 0.811 Å²`), while equimolar high-entropy `Cl/Br/I` (`721.6 mS/cm`) exposes local `I⁻` percolation choking!
       - **Live Closed-Loop RSI**: Swarm B `N=3,328` bottleneck → `ComputeDemandSignal` → ROI (`+225 s`) → Swarm A `CUDA v13` + GRM + Atomic OCI (`sha256:505f4f1f46b9`) → Registry → Swarm B unblocked (`24.66×` E2E MD, `0.148 ms/step`, [closed_loop_demand_rsi_pro6000.json](evidence/closed_loop_demand_rsi_pro6000.json)).
   - **Multi-Chip & Verification Status (3/3 Chips + CANN 9.0.0 910B4 100% Real-Silicon Verified)**: Huawei Ascend 910 (910C CANN 9.2.0 + live **910B4 CANN 9.0.0** `bisheng` build & pure-ACL `libadam_fused17.so` parity `1.70e-8`, `19.3 µs/step`, [ascend_910b4_cann9_live_verify.json](evidence/ascend_910b4_cann9_live_verify.json)), Moore Threads MTT S5000 (`1× → 141.4925×`, `Attempt #174184`), and NVIDIA RTX PRO 6000 Blackwell (`264.3×` 16k-atom infer / `2,044×` LAMMPS MD / **`117.22×`** 100% native pure-FP32 train / **`1.25 s`** 5k PBEsol FT / **`9.315 ns`** total verified MD across Ascend + PRO 6000). All **`17/17` `pytest` suites**, **`9/9` real `hmz-core` flows**, **`12` registered engines**, **`16/16` dynamic SOL tasks**, **`3` AutoSkills**, and **`14/14` live Web integrity audits** pass cleanly.

---

## Materials & Completion Index

| Category | Key Paths | Description | Status |
|---|---|---|---|
| **Weekly Progress & Blocker Log** | [PROGRESS.md](PROGRESS.md) | Weekly milestones, domestic-GPU pitfalls (`KILL-008`, `OPT-INF-005`, UB tiling) & roadmap | **Active (W1–W2)** |
| **Architecture Whitepaper & 4K Diagrams** | [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md), [docs/assets/EvoMatter-en-16x9.png](docs/assets/EvoMatter-en-16x9.png) | Formal layered Dual-RSI specification, 3-chip matrix, decoupling theorem & EN/ZH 4K diagrams | **100% Complete** |
| **Core Package & Immutable Judge** | [pyproject.toml](pyproject.toml), [src/evomatter/](src/evomatter/) | `evomatter` / `accel-run` CLIs, SHA-256 locked `judge/` (6-Gate, 5-Stage, SOL, GRM, Physics Rubric), OCI layers & memory | **100% Complete & Audited** |
| **Isolated Launcher & 9-Flow Flowverse** | [launcher/](launcher/), [workflows/](workflows/), [tasks/](tasks/), [skills/](skills/) | KDA `tightened()` fence, exclusive chip broker, 9 `hmz` flows & 6 modular skills | **100% Complete (`hmz-core` Verified)** |
| **Cross-Chip Native Kernels** | [engines/ascend_cann/](engines/ascend_cann/), [engines/common/](engines/common/), [engines/nvidia_cuda/](engines/nvidia_cuda/) | Ascend `v8_AscendC` + `adam_fused17` (910C + CANN 9.0.0 910B4); NVIDIA `v9–v13` (`2,044×` LAMMPS, Zero-COM BAOAB) + 100% Native CUDA `v17.2` Train (`117.2×`, `1.25s` 5k FT) | **3/3 Chips 100% Verified** |
| **Autonomous Science & Knowledge** | [science/](science/), [knowledge/](knowledge/) | **`9,315 ps` (`9.32 ns`)** real MD across 3 Material Classes (Argyrodite · AgPd · LGPS `D_z/D_xy=3.24×`), 33-entry EvoKernel KB, 19-node Observation Graph & 3 AutoSkills | **100% Complete** |
| **Silicon Evidence & 3D Trajectories** | [evidence/](evidence/) | Timestamped real-silicon JSON receipts (S5000, Ascend 910C/910B4, PRO 6000), 62-niche QD archive, Closed-Loop OCI & 16 3D trajectories | **100% Complete** |
| **Zero-Install 5-Page 3D Web App** | [web/](web/) (`node web/server.mjs`) | Apple-minimalist 5-page 3D Web prototype (Home / Research / Swarm / Laboratory incl. LGPS & 1.0 ns 300 K / Evolution) | **100% Complete (14/14 Audits Green)** |
| **Unified Automated Test Suite** | [tests/test_core_platform.py](tests/test_core_platform.py), [tests/test_hmz_flows.py](tests/test_hmz_flows.py) | 17 automated tests covering anti-hack gates, OCI layers, physics rubric, live `hmz` runtime, 9 flows & CLI | **17/17 PASS** |

---

## Quickstart & Verification

### 1. Launch the Zero-Install 5-Page 3D Web App (Node.js only)

```powershell
node web/server.mjs
```

Open **`http://127.0.0.1:8787`**:
- **01 · Home**: Interactive rotating 3D `Li₆PS₅Cl` crystal, prompt bar, and real-silicon KPI cards (`141.49×` S5000, `28.71×` Ascend `v8_AscendC`, `R² = 0.980` Arrhenius).
- **02 · Research**: Material/hardware configurator, live EvoKernel KB retrieval, Swarm B v2.0 weight-agnostic decoupling proof (`R = 0.9960–1.0058`), and 3-round (`2 ps → 6 ps → 30 ps`) 6-T escalation table.
- **03 · Swarm**: Interactive Dual-Swarm architecture diagram, live 4-Arm Dual-RSI ablation (`6.06×`), L3 Meta-Evolution auto-rollback ledger, and live EventBus stream.
- **04 · Laboratory**: Synchronized dual 3D atomic trajectory player (`Li₆PS₅Cl` 250 K vs 300–700 K & `2000 K` Melt-Quench `AgPd`), synced MSD / Arrhenius / RDF / Van Hove `G_s(r, 10 ps)`, 20s same-budget comparison (`10.2 ps` via `v8_AscendC`), and `297 ps` 3-phase halide-doping results.
- **05 · Evolution**: 3-chip fleet cards, MTT S5000 Time Machine (`1× → 141.49×`), real CANN Profiler Flame-Chart (`913 → 2` kernels), Multi-Scale Crossover (`v8_AscendC` vs `v6_half_edge`), KDA² 6-Gate scorecard, and one-click **Live Compare Integrity Audit** (`8/8 GREEN`).

### 2. Run the Unified `16/16` Verification Suite & CLI Audit

```powershell
uv run --python 3.13 --group dev pytest -v
uv run --python 3.13 --with-editable . evomatter audit --repo .
```

### 3. Headless NVIDIA CUDA / Triton Benchmark (Chip #3)

```powershell
node scripts/run_colab_h100.mjs
```
Uses collision-guarded ephemeral `google-colab-cli` sessions (`evomatter-*` prefix) to run the exact same KDA² 6-Gate + 4-Leg ABBA harness on NVIDIA CUDA (`engines/nvidia_cuda/triton_dpa4c_kernel.py` + `swarm_a_nvidia_triton_bench.py`).

---

## Clean-Core Repository Structure (v3.0)

```text
evomatter/
├── README.md                            # English project overview, materials index & quickstart
├── README.zh-CN.md                      # Simplified Chinese README (简体中文版)
├── PROGRESS.md                          # Weekly engineering progress & domestic-GPU blocker log
├── LICENSE                              # MIT + NO CLAUDE License (MITNC-1.0)
├── THIRD_PARTY_NOTICES.md               # Upstream licenses (Apache-2.0 / MIT / CC-BY-4.0) & BibTeX citations
├── pyproject.toml                       # Installable package exposing `evomatter` & `accel-run` CLIs
├── src/evomatter/                       # Single-Source-of-Truth Core Package
│   ├── cli.py / accel_run.py            # Unified agent/judge CLI + cross-chip exclusive device runner
│   ├── judge/                           # [IMMUTABLE BOUNDARY] 6-Gate, 5-Stage + Rebind, SOL, GRM, Physics Rubric
│   ├── delivery/oci_layer.py            # RSIBench-Infra Deliver-Before-Optimize atomic OCI whitebox layers
│   ├── registry/engine_contract.py      # Weight-agnostic DecoupledEngineRegistry + ComputeDemandSignal + ROI
│   ├── memory/                          # EvoKernel UCB KB, Kernaut QD, Observation Graph, AutoSkills, EventBus
│   ├── tasks/spec.py                    # Unified `task.toml` discovery across Infra & Science tasks
│   ├── backends/broker.py               # Multi-chip AcceleratorBroker (`npu-smi`, `nvidia-smi`, `mthreads-gmi`)
│   └── meta/meta_evolution.py           # L3 Meta-Evolution regression gate with mandatory AUTO-ROLLBACK
├── launcher/                            # KDA-Grade Physical Isolation (`stage_cells`, `broker`, `launch`, `cellctl`)
├── workflows/                           # Official 9-Flow Humanize (`hmz`) Flowverse (`workflows/hmz.toml`)
├── tasks/                               # Frozen Task Contracts (`dpa4c/*` Infra + `science/*` Material Science)
├── engines/                             # Real Silicon Kernels (`ascend_cann/`, `common/`, `nvidia_cuda/`)
├── science/                             # Core MD Metrics, Dataset Prep & Live Experiments (`experiments/`)
├── skills/                              # Modular Chip Skills (4) + Distilled Science AutoSkills (2)
├── knowledge/                           # EvoKernel KB v1 (22 entries) + Persistent Observation Graph (8 obs)
├── evidence/                            # Verified Real-Silicon Receipts, Campaigns & 3D Trajectories
├── web/                                 # Zero-Install 5-Page 3D Web App (`http://127.0.0.1:8787`)
├── docs/                                # Formal Layered Dual-RSI Spec (v3.0) & 4K Diagram
├── scripts/                             # Live Silicon Campaign & Report Runners
└── tests/                               # Unified 16/16 Pytest Verification Suite (`test_core_platform`, `test_hmz_flows`)
```

---

## Verified Real-Silicon Compute Matrix

| Vendor | Hardware | Access | Verified Status |
|---|---|---|---|
| **Huawei Ascend** | `Ascend910_9382` (Dual-Die, CANN 9.2.0) | HiDevLab / OpenLiBing SSH | **Live Primary Silicon**: `v8_AscendC` `28.71×` (`98.75×` vs LAMMPS), `913→2` kernels, `v6_train` `5.29×`, `981 ps` real MD, `R = 0.9960–1.0058` |
| **Moore Threads** | MTT S5000 (`MUSA`) | Official Cloud Benchmark | **Verified Knowledge Seed**: `1× → 141.4925×` (`T = 612.12×`, `I = 32.71×`, `app = 95.30`, `Attempt #174184`) |
| **NVIDIA** | RTX PRO 6000 Blackwell (`sm_120`, 96 GB, CUDA 13.0) | Google AI Ultra (`colab-cli`) | **Live 3-Iter RSI Verified**: Native CUDA `v9` `162.63×` (`0.035 ms`, `SOL=0.996`), Train `v7` `27.82×` (`SOL=0.966`), Fused MD `0.061 ms/step` (`1,200×` LAMMPS), `204 ps` in `14.18 s`, `R = 1.0003–1.0031`, 6/6 Rubric |

---

## Acknowledgments, Third-Party Notices & Citations

EvoMatter builds upon and gratefully acknowledges the following open-source projects, benchmarks, and scientific datasets (all adapted patterns are clean-room re-implemented for DPA4C & multi-chip accelerators and retain their original upstream attributions and licenses):

- **[Humanize (`hmz`)](https://github.com/humanfia/humanize)** (*Apache-2.0*, Copyright 2026 Zijian Zhang / Humanfia; Liu et al., `arXiv:2610.08900`) — Flowverse runtime API (`hmz>=0.4.5`) & `Outworlder` `Face` protocol.
- **[NVlabs/kda](https://github.com/NVlabs/kda)** (*Apache-2.0*, Copyright 2026 NVIDIA CORPORATION & AFFILIATES) — isolated cell staging, `tightened()` fence isolation, 5-stage judge & graph rebind, and EDA/KDA workflow patterns.
- **[GenSI-THUAIR/RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)** (*MIT*, Copyright 2026 RSIBench contributors; Wu et al., 2026) — Deliver-Before-Optimize OCI whitebox layer contract, analytical SOL Roofline scoring, and dual-track GRM compliance/blame rubric.
- **[EvoScientist/EvoScientist](https://github.com/EvoScientist/EvoScientist)** (*Apache-2.0*, Copyright 2026 EvoScientist; Lyu, Zhang et al., `arXiv:2603.08127`) — persistent causal observation graph, AutoSkills distillation, and independent physics rubric grading patterns.
- **[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499)** (*CC-BY-4.0*, A. Poletayev, 2026) — PBEsol DFT dataset for `Li₆PS₅Cl` / argyrodite electrolytes (downloaded & split on demand via `science/datasets/prepare_li6ps5cl.py`; raw data not redistributed).
- **DeePMD-kit / DPA literature** (Wang et al., *Comput. Phys. Comm.* 2018) — cited for the DPA4C interatomic potential formulation (`deepmd-kit` LGPL-3.0 code is not vendored or linked).

Full copyright statements, Apache-2.0 / MIT verbatim license texts, modification notices, and BibTeX citations are provided in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

---

## License

EvoMatter's original code, kernels, workflows, and documentation are licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Third-party dependencies, datasets, and upstream notices remain governed by their respective licenses as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
