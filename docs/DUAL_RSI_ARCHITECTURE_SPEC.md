# EvoMatter: Layered Dual-RSI Architecture Specification (v3.1)

> **Self-Evolving Cross-Chip Compute Foundation (`Swarm A`) Powering Decoupled Autonomous Materials Discovery (`Swarm B`)**
> Prepared for Hackbridge × neXus AI Hackathon 2027 (Track `03 AI for Science`)

---

## 1. Executive Summary & Scientific Gap

Recent 2025–2026 breakthroughs established three separate branches of self-improving AI systems:

| Frontier Branch (2025–2026) | Representative Systems | What They Solve | Unsolved Structural Gap |
|---|---|---|---|
| **Code & Kernel RSI** | AlphaEvolve, KernelBench / Kevin-32B, CUDA-L1, AI CUDA Engineer, Humanize2, KDA², Kernaut, EvoKernel | Autonomous synthesis and tuning of GPU/NPU kernels (`CUDA`, `Triton`, `Ascend C`, `MUSA`) | Optimizes isolated micro-ops on static proxy timers; disconnected from downstream scientific uncertainty; vulnerable to timing/stream reward hacks. |
| **Harness & Meta-Agent RSI** | Darwin Gödel Machine (DGM), ADAS, ALMA | Self-modification of agent prompts, tools, memory, and control flow in code space | Benchmarked on software repos (`SWE-bench`); lacks physical conservation gates and hardware-efficiency grounding; risks Goodhart's Law if the verifier is mutable. |
| **Autonomous Science Agents** | AI Scientist-v2, ChemCrow, Coscientist, MatterSim / CHGNet SDL | Hypothesis generation, MD/DFT scripting, automated plotting | Bound to slow baseline simulators (`LAMMPS`/PyTorch eager `20–73 ms/step`), leaving low-temperature MD trapped in sub-diffusive statistical noise. |

### Core Thesis: Decoupled Dual-Swarm RSI (`Swarm A ⇄ Swarm B + L3 Meta-Evolution`)

EvoMatter couples two Recursive Self-Improvement (RSI) swarms vertically across a **weight-agnostic engine contract** (`DecoupledEngineRegistry`) and an **immutable SHA-256 anti-reward-hacking verifier boundary** (`src/evomatter/judge/`):

1. **Foundational Layer · Swarm A (Whole-Engine Cross-Chip Compute RSI — Level-1 RSI)**:
   Evolves complete, weight-agnostic MLIP inference, batched MD, and fused native training engines across **4 live accelerator SKUs** (Ascend 910C, Ascend 910B4, MTT S5000, and RTX PRO 6000 Blackwell).
   Transferable rules and guardrails live in the `EvoKernel KB` and `Kernaut` MAP-Elites QD Archive.
2. **Protagonist Layer · Swarm B (Autonomous Materials Discovery RSI — Level-2 RSI)**:
   Decoupled from low-level kernels, Swarm B executes closed-loop `Hypothesis -> Fast FT -> MD Verification -> Failure Diagnosis -> Multi-Round Convergence` on real DFT datasets (Zenodo `18902499` PBEsol and DeepModeling `H2O-PBE0TS-MD`).
   It also runs zero-shot screening across `11` material classes and `2` solid-solid battery interfaces, emitting async `ComputeDemandSignal`s whenever compute bounds stall convergence.
3. **L3 Meta-Evolution Controller (Level-3 RSI)**:
   Inspired by DGM and ADAS, mutates search hyperparameters, UCB weights, and QD quotas with mandatory **AUTO-ROLLBACK** on regression — strictly barred from touching `src/evomatter/judge/`.

---

## 2. Three-Level Dual-RSI Architecture

```mermaid
flowchart TB
    subgraph L3["Level-3 Meta-Evolution (DGM + ADAS, Bounded by Immutable Judge)"]
        META["MetaEvolutionEngine\nMutates UCB temp, QD quotas, KB pruning\nMandatory auto-rollback on regression"]
    end

    subgraph BB["Shared Blackboard & Persistent State"]
        KB["EvoKernel Stage-Aware UCB KB\n49 rules + Cross-Chip Kill Ledger"]
        QD["Kernaut MAP-Elites QD Archive\n102 Elites: Chip x Workload x Precision"]
        REG["DecoupledEngineRegistry\nWeight-Agnostic Envelope Routing"]
        SIG["ComputeDemandSignals\nAsync compute requests + ROI Gate"]
        EV["Append-Only Evidence & Metrics Manifest"]
    end

    subgraph SA["Swarm A: Whole-Engine Cross-Chip Compute RSI (5 Humanize Flows)"]
        A1["1. whole_engine_diagnosis\nD1-D5 SOL / Roofline / Flamegraph"]
        A2["2. flame_chase & ralph_loop\nIsolated Cell Synthesis (Ascend C / CUDA / MUSA)"]
        A3["3. cleanroom_release\nOCI Whitebox Build + Immutable Judge (6-Gate + 5-Stage)"]
        A4["4. daily_meeting\nCross-Model Review & Priority Sync"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph SB["Swarm B: Protagonist Autonomous Materials Discovery RSI (2 Humanize Flows)"]
        B1["B1. Hypothesis & Experimental Planner\nIterative FT-MD Convergence + Zero-Shot Atlas"]
        B2["B2. Fast Sub-Second Finetuning\nCUDA v22 (0.809 s / 5k) + QBC Retrieval"]
        B3["B3. Batched Zero-COM MD Verification\nCUDA v14_batch_md / Ascend v8 (0 Recompiles)"]
        B4["B4. Independent Physics Rubric Critic\n4/4 Convergence Gates + 6-Criterion Physics Audit"]
        B1 --> B2 --> B3 --> B4
    end

    SIG --> A1
    KB --> A2
    QD --> A2
    A3 -->|"Atomic OCI Promotion"| REG
    A3 -->|"Verified Elite"| QD
    A3 -->|"Reward / Kill Lesson"| KB
    REG -->|"Weight-Agnostic Fast Engine (R ~ 1.00)"| B2
    REG -->|"Weight-Agnostic Fast Engine (R ~ 1.00)"| B3
    B4 -->|"Low-SOL Bottleneck"| SIG
    B4 -->|"Verified Discovery & AutoSkills"| EV
    EV --> META
    META -->|"Policy Patch (Cannot Touch Judge)"| SA
    META -->|"Sampling Policy Patch"| SB
```

---

## 3. Synthesis of Reference Architectures Into Concrete Modules

Every architectural pattern maps 1:1 to a tested module and an empirical verification receipt:

| Reference Pattern | Mechanism Adopted | EvoMatter Module | Live Silicon Verification |
|---|---|---|---|
| **Humanize (`hmz`)** | Typed Flowverse workflows, `Outworlder` `Face`, progressive flame-chase | `workflows/` (`9/9` flows, `workflows/hmz.toml`) | Verified live on real `hmz-core` (`187` symbols); caught `913 -> 2` ACLNN cliff and `361 -> 14` CUDA train launch cliff. |
| **NVlabs/kda** | Isolated Cell staging (`tightened()` fence), 5-stage judge + graph rebind | `launcher/` + `src/evomatter/judge/{six_gates,five_stage}.py` | Blocked naive BF16 (`KILL-003`), caught `dav-2201` 10-bit `vrec` (`KILL-008`), caught TF32 gradient cliff (`KILL-011`) and SMEM atomic stall (`KILL-012/014`). |
| **RSIBench-Infra** | Deliver-Before-Optimize OCI whitebox layers, analytical SOL Roofline, dual-track GRM | `src/evomatter/delivery/oci_layer.py` + `src/evomatter/judge/{sol_scorer,grm_rubric}.py` | Atomic `os.replace` OCI commits; Stage-0 GRM vetoes illegal `rcut` shortcuts at `0.000 s` GPU spend; ranks cross-chip SOL headroom dynamically. |
| **Kernaut** | Pre-code Construction Contracts & MAP-Elites Quality-Diversity Archive | `workflows/swarm_a_whole_engine_diagnosis/` + `src/evomatter/memory/qd_archive.py` | Pre-verifies UB/SMEM budgets (`182.8 < 192 KiB` on Ascend, `0B` spill on Blackwell); preserves `102` elites across chip × scale regimes. |
| **EvoKernel** | Stage-aware UCB (`q_draft` vs `q_refine`) + cross-chip Kill Ledger | `src/evomatter/memory/evokernel_kb.py` + `knowledge/evokernel_kb_v1.json` | 4-arm Ascend 910 ablation proves **`6.06×`** higher E2E MD throughput (`50% -> 100%` hit rate) over cold-start search. |
| **Darwin Gödel Machine / ADAS** | L3 harness hyperparameter evolution with mandatory rollback | `src/evomatter/meta/meta_evolution.py` + `workflows/meta_evolution/` | Automatically promotes superior UCB configs and rolls back regressions while judge SHA-256 remains locked. |
| **EvoScientist** | Causal observation graph, AutoSkills distillation, independent physics rubric | `src/evomatter/memory/{observation_graph,autoskills}.py` + `src/evomatter/judge/physics_rubric.py` | `61` observations (`12` kill lessons), `15` Science AutoSkills, `4×` autonomous self-corrections (`LLZO`, `Li₃OCl`, `LGPS\|LYB`, `LCO\|LIC`). |

---

## 4. Detailed Agent Roster & Blackboard Protocol

### 4.1 Swarm A — Whole-Engine Compute RSI (4 Core Roles)

1. **A1 — Whole-Engine Diagnostician (`swarm_a_whole_engine_diagnosis`)**:
   Runs hardware-native profilers (`torch_npu.profiler` / CANN `msprof`, MUSA profiler, Nsight Compute / `ptxas -v`) across all **5 MLIP/MD optimization dimensions (`D1–D5`)** and computes analytical SOL Roofline bounds.
2. **A2 — Construction-Contract Architect**:
   Queries `EvoKernel KB` via stage-aware UCB:
   $$\text{Score}(m, s) = Q_s(m) + c \sqrt{\frac{\ln(N_{\text{total}} + 1)}{n_s(m) + 1}} - \lambda_{\text{kill}} \cdot \mathbb{I}[m \in \text{KillLedger}(\text{chip})]$$
   where $s \in \{\text{draft}, \text{refine}\}$. Emits a signed `ConstructionContract` locking SRAM/UB budgets, alignment (`32B` Ascend, `128B` CUDA), pure IEEE FP32 invariants, and target Roofline speedup before coding.
3. **A3 — Multi-Chip Whole-Engine Synthesizer (`swarm_a_flame_chase`, `swarm_a_ralph_loop`)**:
   Builds complete native engines inside isolated cells:
   - **Huawei Ascend 910 (`dav-2201`)**: Native Ascend C (`dpa4c_v8_ascendc.asc` + `adam_fused17_ascendc.asc`, `TILE=96`, UB-resident weights, `ctypes` pure-ACL & `NPUGraph`).
   - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)**: Standalone native CUDA C++ production engines (`dpa4c_v13_cuda_engine.py`, `dpa4c_v14_batch_md_engine.py`, `dpa4c_v22_train_engine.py`) with `0B` register spills and `allow_tf32=False`.
   - **Moore Threads MTT S5000 (`MUSA`)**: Native MUSA C++ `.mu`/`.mubin` knowledge seed (`141.49×`).
4. **A4 — Immutable Anti-Reward-Hacking Judge (`src/evomatter/judge/`)**:
   Read-only and SHA-256 locked (`evomatter audit --repo .`). Every release must pass all **6 Hard Gates** plus **5-Stage Private Holdout & Graph Rebind**:
   - **Gate 1 (Static & GRM Stage-0 Audit)**: Rejects illegal approximations (`fp16x3`, low-precision `vrec`/`vrsqrt`, hidden `rcut` shortcuts, test tampering).
   - **Gate 2 (Synchronized 4-Leg ABBA Timing)**: Interleaved `A -> B -> B -> A` geometric-mean timing with explicit device sync to defeat stream-injection and thermal drift cheats.
   - **Gate 3 (Fresh-Tensor Graph Replay / Rebind)**: Perturbs coordinates by $\delta \sim \mathcal{N}(0, 0.03\,\text{\AA})$ to prove zero stale-buffer caching.
   - **Gate 4 (Edge-Case & Shape Invariance)**: Checks odd atom counts (`OddN_13`), multi-scale supercells (`N = 13..16,385`), and exact `eflag=0/1` force parity (`dw_e0e1 == 0.0`).
   - **Gate 5 (Oracle Numerical Parity)**: Enforces `max|dE|/at < 5e-5 eV`, `max|dF| < 1e-4 eV/Å`, Newton's 3rd Law $|\sum F| < 10^{-4}$, and 200-step optimizer trajectory parity (`conv_ratio ~ 1.000000`).
   - **Gate 6 (NVE Conservation Audit)**: Runs 1,000-step Velocity-Verlet NVE MD and enforces total energy drift `< 1e-3 eV/atom/ps`.

### 4.2 Swarm B — Protagonist Materials Discovery Swarm (4 Core Roles)

1. **B1 — Dual-Mode Scientific Planner (`PLAN` / `REFLECTION`)**:
   Designs iterative FT⇄MD convergence loops (battery electrolytes, covalent liquid water) and zero-shot cross-chemistry screening ladders across temperature, stoichiometry, strain, and heterojunctions.
2. **B2 — Sub-Second Finetuner & QBC Active Learner**:
   Executes leak-free PBEsol / PBE0+TS finetuning (`CUDA v22`, `0.54–2.80 s`) and unsupervised Bootstrap Deep-Ensemble Query-by-Committee (`σ_F(MD)`) frame retrieval.
3. **B3 — High-Throughput Batched MD Executor**:
   Resolves the highest-SOL verified engine from `DecoupledEngineRegistry` (0 recompiles, `R ≈ 1.00`) and executes multi-replica zero-COM BAOAB NVT / Verlet NVE MD (`CUDA v14_batch_md` up to `12,215 ns/day`).
4. **B4 — Independent Physics Rubric Critic**:
   Audits chemical accuracy, framework/covalent integrity (`FW_MSD`, intact H₂O `%`), RDF/Arrhenius/diffusive exponent ($\beta \ge 0.75$), and committee `σ_F(MD)`.
   Emits `ALL_GREEN_STOP`, `ITERATE_WITH_DIAGNOSIS`, or an async `ComputeDemandSignal`.

### 4.3 Cross-Swarm Coupling Signals (`ComputeDemandSignal`)

Swarm B steers Swarm A's priority queue strictly through typed asynchronous signals (`evidence/compute_demand_queue.jsonl`):
- **`SIGNAL-01 (High-T Graph Recapture)`**: 600 K MD recaptured `NPUGraph` every ~20 steps (`22.2 ms/step`) → Swarm A invented `OPT-INF-005` fixed-capacity static buffers (`1` capture across `512` rebuilds).
- **`SIGNAL-02 (Small-N Launch Cliff)`**: `N=416` hit `913` ACLNN launches/step (`3.66 ms`) → Swarm A synthesized `v8_AscendC` (`2` kernels, `1.085 ms`).
- **`SIGNAL-03 (High-T Verlet Rebuild Tax)`**: CPU rebuilds dominated fast kernels → Swarm A added bit-packed `rev_edge` on Ascend and native $O(N)$ GPU Linked-Cell Verlet + `v14_batch_md` on Blackwell (`12,215 ns/day`).
- **`SIGNAL-04 (Iterative FT Bottleneck)`**: Multi-round QBC convergence needed sub-second 5k-step FT → Swarm A evolved pure-FP32 `CUDA v12 -> v22` (`68.7 s -> 0.809 s`).

---

## 5. Multi-Chip Empirical Verification Matrix (4 Live Accelerator SKUs)

Full wave-by-wave and version-by-version logs are archived in [CAMPAIGN_CHRONICLE.md](CAMPAIGN_CHRONICLE.md).

| Dimension | Moore Threads MTT S5000 (`MUSA`) | Huawei Ascend 910C (`Ascend910_9382`, CANN 9.2.0) | Huawei Ascend 910B4 (`dav-2201`, CANN 9.0.0) | NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0) |
|---|---|---|---|---|
| **Role** | Origin KB Seed (`14` OPT + `6` KILL rules) | Live Dual-Die Primary Domestic Silicon | Live Pure-ACL (`libascendcl.so`, 0 `torch_npu`) | Live Flagship Frontier RSI & `293.53 ns` Science |
| **Production Engine** | Native MUSA C++ `.mu`/`.mubin` | `v8_AscendC` (`2` kernels) + `adam_fused17` | `libdpa4c_v8_ascendc.so` + `libadam_fused17.so` | `dpa4c_v13_cuda`, `dpa4c_v14_batch_md`, `dpa4c_v22_train` |
| **Inference / MD Peak** | `141.4925×` cloud (`I = 32.71×`) | `A08-S`: `0.736 ms` (`28.71×` / `98.8×` LAMMPS); `Li416`: `1.085 ms` (`18.97×`) | **`16/16` chemistries** (`10` classes + `2` interfaces, `21` elems, `0` recompiles, `0.87–1.60 ms`) | **`v13`**: `0.0304 ms` (`197.7×`), `16,385` at `0.2951 ms` (`264.3×`); **`v14_batch_md` (`R=32`)**: **`12,214.6 ns/day` (`10,278×` LAMMPS)** |
| **Launch Collapse** | `~90+ -> 2–3` | **`913 -> 2` (`456.5×` reduction)** | `2` direct ACL launches | Infer: `~85 -> 2`; Train: **`361 -> 14` native CUDA** |
| **Training Peak** | `T = 612.12×` cloud | `v6_train`: `5.29×` (`A08 B=16`), `2.38e-7` parity | `adam_fused17`: `19.3 µs/step` (`1.70e-8` err) | **`v22` Pure FP32 (`0B` spill)**: `149.28×` (`B=8`), `140.61×` (`A08`), `99.48×` (`B=32`), **`0.809 s` 5k PBEsol FT** |
| **Physics & NVE** | `app = 95.30`, `dw = 0` | `6/6` scales PASS, NVE `1.31e-5`, `R = 0.996–1.006` | **`14×` 1k-step pure-ACL NVE PASS** (`4.96e-9..7.91e-4 eV/at/ps`, `dw = 0`) | Dual-Domain Convergence **`2/2` ALL GREEN** + `293.53 ns` MD across `11` classes + `2` interfaces (`22` elems) |

---

## 6. Cross-Architecture Scaling Law & Why MAP-Elites QD Matters

Empirically measured on Ascend 910C (`evidence/swarm_a_scale_crossover_ascend.json`, `evidence/swarm_a_ascend_v8_ascendc.json`):

| Supercell (`Li₆PS₅Cl`) | Atoms `N` | Edges `E` | `v0` Eager | `v5` NPUGraph | `v6` Half-Edge | `v8_AscendC` (`2` Kernels) | Dominant Regime & QD Winner |
|---|---:|---:|---:|---:|---:|---:|---|
| `OddN` | `13` | `180` | `18.14 ms` | `1.82 ms` | `—` | **`0.128 ms` (`141.6×`)** | Launch-bound → **`v8_AscendC`** |
| `1×1×1` | `52` | `3,054` | `18.24 ms` | `2.46 ms` | `2.49 ms` | **`0.288 ms` (`61.1×`)** | Launch-bound → **`v8_AscendC`** |
| `2×2×2` | `416` | `24,432` | `19.42 ms` | `3.67 ms` | `3.69 ms` | **`1.084 ms` (`17.9×`)** | Launch + UB SRAM → **`v8_AscendC`** |
| `3×3×3` | `1,404` | `82,458` | `27.65 ms` | `5.71 ms` | `5.46 ms` | **`3.386 ms` (`8.16×`)** | Hybrid → **`v8_AscendC` (+61%)** |
| `4×4×4` | `3,328` | `195,456` | `42.37 ms` | `8.36 ms` | **`7.44 ms`** | `7.889 ms` (`5.37×`) | Cube-FLOP bound → **`v6_half_edge`** |

Below `N ≈ 2,500`, AIV-only 2-kernel `v8_AscendC` dominates by eliminating `913 -> 2` launches and pinning `109 KiB` weights in UB SRAM.
Above `N ≈ 2,500`, `v6_half_edge`'s AI Cube GEMMs catch up (`7.44` vs `7.89 ms`), proving why `(hardware, scale_tier)` QD indexing beats any single-best kernel.

---

## 7. Governance, Safety & Anti-Reward-Hacking Guarantees

1. **Immutable Verifier Surface**: All read-only judges in `src/evomatter/judge/` (`six_gates`, `five_stage`, `grm_rubric`, `sol_scorer`, `physics_rubric`) are SHA-256 locked (`evomatter audit --repo .`) and hidden from agent cells via KDA's `tightened()` fence.
2. **Real-Silicon Grounding & Single Source of Truth**: No synthetic speedups enter the QD Archive or KB. `scripts/build_metrics_manifest.py` compiles headline metrics directly from immutable `evidence/*.json` receipts into `evidence/manifest_metrics.json`.
3. **Explicit Scientific Uncertainty**: Sub-diffusive regimes (`β < 0.75`, e.g., `250 K` `Li₆PS₅Cl`) and thermal stability limits (`Li₃OCl ≥ 900 K`, `LGPS|LYB ≥ 500 K`, `LCO|LIC > 450 K`) are explicitly logged to the Science Kill Ledger.

---

## 8. Why Whole-Engine Diagnosis & Clean-Room Release Replace Single-Op Slicing for MLIPs

Early kernel-optimization frameworks for LLM serving slice an engine into isolated single-operator tasks (standalone GEMM, FlashAttention, or MoE) and re-integrate one op at a time.
**Machine-learning interatomic potentials (MLIPs) violate those single-op assumptions**:

1. **Analytic Second-Order Force Coupling (`F = -∇E`)**:
   Energy, forces, and parameter gradients share edge geometry, radial splines, spherical harmonics, and readout reductions across forward, backward, and double-backward passes.
   Isolating one operator leaves `>80%` of HBM traffic, launch overhead, and autograd stalls intact.
2. **Cross-Layer `D1–D5` Fusion & Multi-Replica MD Stepping**:
   Reaching `12,215 ns/day` (`v14_batch_md`) and `0.809 s` 5k-step FT (`v22`) requires fusing all 5 MLIP layers together: neighbor lists (`D1`), edge/radial embeddings (`D2`), readout (`D3`), fitting MLPs + optimizer (`D4`), and graph-captured multi-replica MD (`D5`).
3. **Whole-Engine Weight-Agnostic Certification**:
   A kernel helps Swarm B only when the *entire* compiled engine preserves NVE energy conservation (`< 1e-3 eV/at/ps`), exact `dw_e0e1 == 0.0`, and weight-agnostic retention (`R ≈ 1.00`) across fine-tuned checkpoints.

Swarm A therefore replaces single-op slicing with two MLIP-native Humanize flows:

- **`workflows/swarm_a_whole_engine_diagnosis/`**: Runs `D1–D5` whole-engine profiling (flamegraphs, Roofline, SOL headroom, Kill-Ledger check) and emits a unified `ConstructionContract` for cross-layer fusion, batching, or zero-autograd training.
- **`workflows/swarm_a_cleanroom_release/`**: Implements RSIBench-Infra Deliver-Before-Optimize clean-room release — builds an atomic OCI whitebox layer, runs 6-Gate + 5-Stage + NVE + `R ≈ 1.00` checks on a clean root, and promotes passing builds into `DecoupledEngineRegistry`.

---

## 9. Swarm A Production Implementation: KDA × RSIBench-Infra × AI4S 5-Layer Fusion

| Component | Source Pattern | Implemented Module | Verified Behavior |
|---|---|---|---|
| **Whole-Engine Diagnosis & Release Flows** | MLIP-native evolution of KDA + RSIBench-Infra | `workflows/swarm_a_{whole_engine_diagnosis, cleanroom_release, daily_meeting}/` | Enforces `engineer_model != reviewer_model`, `D1–D5` SOL diagnosis, Kill-Ledger veto (`KILL-008`, `KILL-011`), atomic clean-room OCI promotion into `DecoupledEngineRegistry`. |
| **Isolated Cell Sprint** | KDA `flame_chase` / `ralph_loop` + `launcher/` | `workflows/swarm_a_{flame_chase, ralph_loop}/` + `launcher/` + `src/evomatter/backends/broker.py` | Fresh-session sprints with `tightened()` judge fence and exclusive chip broker leases (`npu-smi`, `nvidia-smi`, `mthreads-gmi`). |
| **5-Stage Judge + Graph Rebind** | KDA `evaluator` & `graph_rebind` | `src/evomatter/judge/five_stage.py` + `tasks/dpa4c/{infer_force_md, train_step_fused}/` | `4/4` untimed stress probes + `3/3` unseen private holdout + graph rebind (`7.63e-6`), `dw_e0e1 == 0.0`. |
| **Analytical SOL & Dual-Track GRM** | RSIBench-Infra `sol_score` & `grm_rubric` | `src/evomatter/judge/{sol_scorer, grm_rubric}.py` | Ranks `16/16` dynamic SOL tasks; Stage-0 GRM blocks illegal `rcut` shortcuts at `0.000 s` GPU spend; `fail_blame` separates infra outages from agent errors. |
| **Atomic OCI Whitebox Layers** | RSIBench-Infra `oci_layer.py` | `src/evomatter/delivery/oci_layer.py` | Phase-0 baseline layer + atomic `os.replace` commit + `.wh.` whiteouts + clean-room replay. |
| **Modular Chip Skills** | KDA modular skill staging | `skills/{dpa4c-5layer-opt, ascend910-hardware, s5000-mp31-hardware, cuda-triton-hardware}/SKILL.md` | Staged on-demand into isolated Cell `.skills/`. |

---

## 10. Swarm B Protagonist & Empirical Proof of Weight-Agnostic Decoupling

### 10.1 Weight-Agnostic Runtime Decoupling Theorem

DPA4C uses a unified 118-element architecture (`rcut = 6.0 Å`, `channels = 8`, `lmax = 2`, `n_radial = 16`, `fitting = [96, 96, 96]`).
All 17 parameter tensors keep fixed shapes across chemistries and fine-tuning steps, allowing Swarm A and Swarm B to decouple cleanly with zero kernel recompilations.

Live Ascend 910C proof (`evidence/swarm_b_v2_evoscientist_campaign.json`, same `libdpa4c_v8_ascendc.so`, `0` recompiles):

| Workload | Post-Trained Checkpoint | Rel `ΔW` (L2) | Physical `ΔF` vs Base | Oracle `max\|dF\|` | `dw_e0e1` | `v8` Latency | Speedup Retention `R` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Li₆PS₅Cl_416` | Universal 118-Elem Base | `0.0000` | `0.0 meV/Å` | `9.42e-6` | `0.0` | `1.0835 ms` | **`0.9974`** |
| `Li₆PS₅Cl_416` | 5k-Step PBEsol Electrolyte FT | `0.0338` | `117.2 meV/Å` | `8.26e-6` | `0.0` | `1.0781 ms` | **`0.9983`** |
| `Li₆PS₅Cl_416` | Live 30-Step AgPd Alloy FT | `0.0081` | `355.7 meV/Å` | `8.34e-6` | `0.0` | `1.0791 ms` | **`0.9992`** |
| `A08-S_256` | Universal 118-Elem Base | `0.0000` | `0.0 meV/Å` | `6.68e-6` | `0.0` | `0.7280 ms` | **`1.0058`** |
| `A08-S_256` | 5k-Step PBEsol Electrolyte FT | `0.0338` | `193.2 meV/Å` | `4.77e-6` | `0.0` | `0.7308 ms` | **`0.9960`** |
| `A08-S_256` | Live 30-Step AgPd Alloy FT | `0.0081` | `63.8 meV/Å` | `3.10e-6` | `0.0` | `0.7295 ms` | **`1.0022`** |

On Blackwell PRO 6000, the same decoupling theorem holds across both Dual-Domain Iterative FT⇄MD Convergence loops: Battery (`R = 0.9992`, `0` recompiles) and Liquid Water (`R = 1.0111`, unseen Element #22 `H Z=1`, `0` recompiles).

### 10.2 Swarm B Production Modules

| Module | Pattern | Implemented File | Verified State |
|---|---|---|---|
| **Observation Graph + Kill Ledger** | Persistent Markdown + frontmatter graph | `src/evomatter/memory/observation_graph.py` | `61` observations and `12` Science Kill Lessons (`SCI-KILL-001..009+`) in `knowledge/science_memory/`. |
| **AutoSkills Distiller** | Automated skill extraction with kill guards | `src/evomatter/memory/autoskills.py` + `workflows/swarm_b_autoskill_distill/` | `15` distilled Science AutoSkills (`19` total skills including `4` chip skills) under `skills/`. |
| **Dual-Mode Scientific Planner** | `PLAN` / `REFLECTION` loop with `read_only("./engines")` | `workflows/swarm_b_science_discovery/__init__.py` | Routes via `DecoupledEngineRegistry`; emits async `ComputeDemandSignal`s when low-SOL bottlenecks occur. |
| **Physics Rubric Grader** | Read-only independent scientific judge | `src/evomatter/judge/physics_rubric.py` | Drives `4×` real self-corrections and catches synthetic caged-diffusion hallucination traps (`P3_DIFFUSIVE_REGIME_HONESTY`). |
| **Decoupled Engine Contract** | Workload-envelope registry + ROI gate | `src/evomatter/registry/engine_contract.py` | Strictly validates active production engines on disk while tracking historical evolution in Git provenance. |

---

## 11. Clean-Core Monorepo Layout (v3.1)

EvoMatter consolidates the entire platform into a lean, auditable monorepo:

1. **`pyproject.toml` + `src/evomatter/`** — Installable Python package exposing `evomatter` (`demo`, `audit`, `run-swarms`, `tasks`, `sol`, `registry`, `submit`, `science-grade`, `roi`, `distill-skills`) and `accel-run`, locking all judges under `src/evomatter/judge/`.
2. **`launcher/`** — KDA-grade isolated cell staging (`stage_cells.py`), exclusive multi-chip broker (`broker.py`), and `tightened()` fence (`launch.py`, `cellctl.sh`).
3. **`workflows/` (9 Official Humanize Flowverse Flows, `workflows/hmz.toml`)**:
   - **Swarm A (5 Whole-Engine RSI Flows)**: `swarm_a_whole_engine_diagnosis`, `swarm_a_flame_chase`, `swarm_a_ralph_loop`, `swarm_a_cleanroom_release`, `swarm_a_daily_meeting`.
   - **Swarm B (2 Decoupled Discovery Flows)**: `swarm_b_science_discovery`, `swarm_b_autoskill_distill`.
   - **Root & Meta (2 Flows)**: `dual_swarm_root` (Compute-ROI + `Outworlder` `review_face.html`), `meta_evolution` (L3 with mandatory auto-rollback).
4. **`engines/` (Standalone Production Kernels)**:
   - `engines/nvidia_cuda/`: Self-contained `dpa4c_v13_cuda_engine.py`, `dpa4c_v14_batch_md_engine.py`, and `dpa4c_v22_train_engine.py` backed by shared `infer_common.py` / `train_common.py` (historical `v9..v21` preserved in Git history).
   - `engines/ascend_cann/`: Production `dpa4c_v8_ascendc.asc`, `adam_fused17_ascendc.asc`, and `dpa4c_v8_bench.py`.
5. **Single Source of Truth & Slimmed Evidence (`scripts/`, `evidence/`, `web/`)**:
   - `scripts/build_metrics_manifest.py` generates `evidence/manifest_metrics.json` directly from real-silicon JSON receipts.
   - Active 3D trajectories are stored as compact `evidence/traj_*.json.gz` and served transparently by modular zero-build ES modules (`web/server.mjs`, `web/audit.mjs`, `web/research_plan.mjs`, `web/app.js`, `web/js/*.js`).
