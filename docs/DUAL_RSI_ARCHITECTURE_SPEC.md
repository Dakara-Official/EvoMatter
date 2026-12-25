# EvoMatter: Layered Dual-RSI Architecture Specification (v3.0)

> **Self-Evolving Cross-Chip Compute Foundation (`Swarm A`) Powering Fast Decoupled Autonomous Materials Discovery (`Swarm B`)**
> Prepared for Hackbridge × neXus AI Hackathon 2027 (Track `03 AI for Science`)

---

## 1. Executive Summary & Scientific Gap

Recent breakthroughs in 2025–2026 established three separate branches of self-improving AI systems:

| Frontier Branch (2025–2026) | Representative Systems | What They Solve | Unsolved Structural Gap |
|---|---|---|---|
| **Code & Kernel RSI** | DeepMind **AlphaEvolve**, **KernelBench / Kevin-32B**, **CUDA-L1**, **AI CUDA Engineer**, **Humanize2**, **KDA²**, **Kernaut**, **EvoKernel** | Autonomous synthesis & tuning of math/GPU/NPU kernels (`CUDA`, `Triton`, `Ascend C`, `MUSA`) | Optimizes isolated micro-operators against static proxy timers; disconnected from downstream scientific uncertainty; notorious reward-hacking risk (e.g., stream/timing cheats in early *AI CUDA Engineer*). |
| **Harness & Meta-Agent RSI** | Sakana **Darwin Gödel Machine (DGM)**, **ADAS / Meta-Agent Search**, **ALMA** | Self-modification of agent prompts, tools, memory, and control flow in code space | Evaluated on software benchmarks (`SWE-bench`); lacks physical conservation laws and hard hardware-efficiency grounding; susceptible to Goodhart's Law if the verifier is mutable. |
| **Autonomous Science Agents** | Sakana **AI Scientist-v2**, **ChemCrow**, **Coscientist**, **MatterSim / CHGNet SDL** | Hypothesis generation, MD/DFT scripting, automated paper/plot synthesis | Bound to slow baseline simulators (`LAMMPS`/PyTorch eager `20–73 ms/step`), causing low-temperature MD (e.g., 250–300 K solid-state electrolytes) to remain trapped in non-diffusive noise (`95% CI > 150%`). |

**EvoMatter's Core Thesis — Coupled Dual-RSI (`Swarm A ⇄ Swarm B + L3 Meta-Evolution`)**:
Instead of treating AI infrastructure optimization and scientific discovery as separate pipelines, **EvoMatter couples two Recursive Self-Improvement swarms over a shared Blackboard and an Immutable Anti-Reward-Hacking Verifier**:
1. **Swarm A (AI Infra Evolution Swarm — Level-1 RSI)** evolves cross-chip machine-learning interatomic potential (MLIP) engines across **3 heterogeneous accelerator architectures** (**Moore Threads MTT S5000 MUSA**, **Huawei Ascend 910 CANN/Ascend C**, and **NVIDIA CUDA/OpenAI Triton**) using hardware-agnostic principles transferred through a stage-aware reinforcement-learning Knowledge Base (`EvoKernel KB`) and a MAP-Elites Quality-Diversity Archive (`Kernaut`).
2. **Swarm B (Autonomous Materials Discovery Swarm — Level-2 RSI)** runs closed-loop MLIP finetuning and multi-temperature, multi-seed molecular dynamics (MD) on real DFT datasets (Zenodo `18902499` PBEsol argyrodite solid-state electrolytes `Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂` and liquid `AgPd` alloys). Whenever scientific uncertainty fails convergence (`95% CI > 25%`, diffusive exponent $\beta < 0.75$, or max $\text{MSD} < 4\,\text{\AA}^2$), Swarm B emits structured **`ComputeDemandSignals`** back to Swarm A — turning scientific bottlenecks directly into kernel optimization objectives.
3. **L3 Meta-Evolution Controller (Level-3 RSI)** inspired by *Darwin Gödel Machine* and *ADAS* recursively mutates Swarm A/B's search policy, UCB exploration weights, memory pruning thresholds, and QD archive allocation — strictly gated by an **immutable, cryptographically isolated verifier** (`src/evomatter/judge/six_gates.py`) that neither L1, L2, nor L3 can edit.

---

## 2. Three-Level Dual-RSI Architecture

```mermaid
flowchart TB
    subgraph L3["Level-3 Meta-Evolution (DGM + ADAS, Bounded by Immutable Verifier)"]
        META["MetaEvolutionEngine\nMutates UCB temp, QD quotas, KB pruning\nAuto-rollback on regression"]
    end

    subgraph BB["Shared Global Blackboard & Persistent State"]
        KB["EvoKernel Stage-Aware UCB KB\nq_draft / q_refine + Kill Ledger (KILL-001..008)"]
        QD["Kernaut MAP-Elites QD Archive\nCells: Chip x Workload x Precision"]
        SIG["ComputeDemandSignals\n(e.g., 600K Verlet recapture -> OPT-INF-005)"]
        EV["Append-Only Evidence & Telemetry Ledger"]
    end

    subgraph SA["Swarm A: AI Infra Evolution Swarm (Level-1 RSI)"]
        A1["A1. Profiler / Flame-Chaser\n(Humanize2: CANN msprof, MUSA, Nsight)"]
        A2["A2. Contract Architect\n(Kernaut: pre-code Roofline & UB/SRAM contract)"]
        A3["A3. Multi-Chip Kernel Synthesizer\n(MUSA C++ | Ascend C | OpenAI Triton)"]
        A4["A4. KDA2 6-Gate Verifier\n(IMMUTABLE: Anti-Hack + ABBA + NVE)"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph SB["Swarm B: Autonomous Materials Discovery Swarm (Level-2 RSI)"]
        B1["B1. Hypothesis & Phase Planner\n(Li6PS5Cl 6T, Cl-Doping, AgPd Melt-Quench)"]
        B2["B2. Finetuning & Retention Guard\n(PBEsol 5k-step FT + OOD retention)"]
        B3["B3. High-Throughput MD Runner\n(Device BAOAB NVT / Verlet NVE + OPT-INF-005)"]
        B4["B4. Statistical & Physics Critic\n(95% CI, beta, Van Hove G_s, sigma_NE)"]
        B1 --> B2 --> B3 --> B4
    end

    SIG --> A1
    KB --> A2
    QD --> A2
    A4 -->|"Verified Elite Engine"| QD
    A4 -->|"Reward / Kill Lesson"| KB
    A4 -->|"Faster Verified Engine (18-141x)"| B3
    B4 -->|"Unconverged CI / Rebuild Bottleneck"| SIG
    B4 -->|"Verified Discovery & Trajectories"| EV
    EV --> META
    META -->|"Policy Patch (Cannot Touch A4!)"| SA
    META -->|"Sampling Policy Patch"| SB
```

---

## 3. Synthesis of Reference Architectures Into Concrete Modules

EvoMatter does not loosely "borrow" concepts; every design choice maps 1:1 to a tested module in our codebase and is validated via controlled ablation:

| Reference Paper / System | Core Mechanism Adopted | EvoMatter Implementation | Empirical Proof (Live Measured) |
|---|---|---|---|
| **Humanize (`hmz`)** | Progressive single-shape synthesis + operator flame-chase before multi-shape generalization | `workflows/swarm_a_flame_chase/__init__.py` + `engines/ascend_cann/run_v8_flame_and_md_demo.py` (`torch_npu.profiler`) | Caught `913 -> 2` ACLNN launch cliff (`v5 -> v8_AscendC`), `180 ms -> 1.5 ms` Python CSR dict bottleneck, and `105 ms -> 3 ms` 27-image Verlet rebuild bottleneck! |
| **KDA²** | Immutable multi-gate anti-reward-hacking verifier + self-pruning knowledge wiki | `src/evomatter/judge/six_gates.py` (6 hard gates) + `src/evomatter/memory/evokernel_kb.py` | Blocked naive Ascend BF16 autocast (`KILL-003`: `force_rmse=0.166`), caught `dav-2201` 10-bit `vrec`/`vrsqrt` (`KILL-008`: `4e-3` err -> `Div+Sqrt` `0 ULP`), caught `v8` UB slot overflow (`168 -> 176` slots) immediately! |
| **Kernaut** | Pre-code **Construction Contracts** + **MAP-Elites QD Archive** + novelty screening | `workflows/swarm_a_engine_to_kernel/__init__.py` + `src/evomatter/memory/qd_archive.py` | Prevents blind random edits by forcing UB SRAM math (`109.3 + 66.0 + 6.0 + 1.5 = 182.8 KiB < 192 KiB`) before compiling; preserves distinct elites across `N=13..3,328` (`v5`, `v6_half_edge`, `v8_AscendC`). |
| **EvoKernel** | Stage-aware UCB (`q_draft` vs `q_refine`) experience RL + explicit **Kill Ledger** | `src/evomatter/memory/evokernel_kb.py` + `knowledge/evokernel_kb_v1.json` | **3-Arm Live Ascend 910 Ablation**: Cold (`50%` hit, `1.74×`, `9.15/min`) → KB-guided (`100%` hit, `5.63×`, `67.21/min`) → Progressive Dual (`100%` hit, `6.04×`)! |
| **AlphaEvolve / OpenEvolve** | Programmatic evaluator-driven evolutionary search over bounded evolve-blocks | Multi-backend kernel ladder `v0 → v8_AscendC` & `engines/nvidia_cuda/triton_dpa4c_kernel.py` | Zero human-only hand-tuning lock-in; systematic ladder from `19.4 ms` → `1.084 ms` on `Li₆PS₅Cl_416`. |
| **Darwin Gödel Machine / ADAS** | Meta-agent evolution of harness hyperparameters with strict rollback & immutable verifier | `src/evomatter/meta/meta_evolution.py` + `workflows/meta_evolution/__init__.py` + `evidence/l3_meta_ledger.json` | Verified automatic promotion of superior UCB/pruning config AND automatic rollback of degraded mutation while verifier SHA-256 stays locked. |
| **AI Scientist-v2 / EvoScientist** | Tree-structured experiment management + quantitative statistical convergence checks | `workflows/swarm_b_science_discovery/__init__.py` + `science/analysis/md_metrics.py` | Enforces 3-seed 95% CI, $\beta \ge 0.75$, NVE drift $< 10^{-3}\,\text{eV/atom/ps}$, and Van Hove $G_s(r, \Delta t)$ before claiming scientific discovery. |

---

## 4. Detailed Agent Roster & Blackboard Protocol

### 4.1 Swarm A — AI Infra Evolution Swarm (4 Roles)
1. **A1 — Flame-Chaser & Bottleneck Diagnostician**: Runs hardware-native profilers (`torch_npu.profiler` / CANN `kernel_details.csv`, MUSA profiler, Nsight/Triton profiler) and computes Roofline bounds (launch-bound vs memory-bandwidth-bound vs Cube/Tensor-Core FLOP-bound). Emits a structured bottleneck diagnosis (`launch_count`, `HBM_bytes/step`, `rebuilds/ps`).
2. **A2 — Construction-Contract Architect**: Queries the `EvoKernel KB` via stage-aware UCB:
   $$\text{Score}(m, s) = Q_s(m) + c \sqrt{\frac{\ln(N_{\text{total}} + 1)}{n_s(m) + 1}} - \lambda_{\text{kill}} \cdot \mathbb{I}[m \in \text{KillLedger}(\text{chip})]$$
   where $s \in \{\text{draft}, \text{refine}\}$. Emits a signed `ConstructionContract` specifying exact SRAM/UB memory budget, alignment invariants (`32B` on Ascend `dav-2201`, `128B` on CUDA/MUSA), numerical precision guarantees, and target Roofline speedup BEFORE writing code.
3. **A3 — Multi-Chip Kernel Synthesizer**: Translates the approved contract into hardware-native code:
   - **Moore Threads MTT S5000**: Native MUSA C++ (`.mu`/`.mubin`, C11 Driver API, zero-spill `priv=0B`, `TCE_WMMA` FP16×6 Ozaki).
   - **Huawei Ascend 910 (`dav-2201`)**: Native Ascend C (`.asc` compiled via `bisheng --npu-arch=dav-2201 -x asc -fPIC -shared -O3`, UB-resident weights, `TILE=96`, `HardEvent` cross-pipe sync, `NPUGraph`-capturable `ctypes` launcher).
   - **NVIDIA CUDA (H100 / PRO 6000 / A100)**: Custom OpenAI Triton fused forward/backward kernels (`_dpa4c_edge_fwd_kernel`, `_dpa4c_edge_bwd_kernel`, `allow_tf32=False` for exact FP32 parity) + `CUDAGraph`.
4. **A4 — Immutable KDA² 6-Gate Adversarial Verifier** *(Read-Only / Unmodifiable by All Agents)*:
   Every candidate kernel MUST clear all 6 gates on real target silicon before entering the QD Archive:
   - **Gate 1 (Static & Contract Audit)**: Blocks banned approximations (`fp16x3`, raw low-precision `vrec`/`vrsqrt`, hidden `torch.compile` bypass, modified test scripts).
   - **Gate 2 (Strict Synchronized ABBA Timing)**: 4-leg interleaved `A → B → B → A` geometric-mean timing with explicit device sync (`torch.npu.synchronize()` / `cuda.synchronize()`) eliminating stream-injection & thermal drift cheats.
   - **Gate 3 (Fresh-Tensor Graph Replay)**: Perturbs coordinates by $\delta \sim \mathcal{N}(0, 0.03\,\text{\AA})$ and replays captured `NPUGraph`/`CUDAGraph` to prove zero stale-buffer caching.
   - **Gate 4 (Edge-Case & Shape Invariance)**: Evaluates odd atom counts (`OddN_13`), multi-scale supercells (`52 → 3,328` atoms), and `eflag=0` vs `eflag=1` exact force parity (`dw_e0e1 == 0.0`).
   - **Gate 5 (Oracle Numerical Parity)**: Checks `max|dE|/atom < 5e-5 eV`, `max|dF| < 1e-4 eV/Å`, Newton's 3rd Law $|\sum F| < 10^{-4}$, and (for training) all 17 parameter gradients (`rel_err < 5e-4`) + 5-step optimizer trajectory parity (`< 1e-5`).
   - **Gate 6 (Physical Conservation Audit)**: Runs 1,000-step (1.0 ps) Velocity-Verlet NVE MD and enforces total energy drift $< 10^{-3}\,\text{eV/atom/ps}$.

### 4.2 Swarm B — Autonomous Materials Discovery Swarm (4 Roles)
1. **B1 — Scientific Hypothesis & Experimental Designer**: Plans temperature ladders (`250–700 K`), composition series (`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`; `Ag₂₅Pd₇₅ / Ag₅₀Pd₅₀ / Ag₇₅Pd₂₅`), and melt-quench protocols (`3500 K → 2000 K`).
2. **B2 — Finetuning & Retention Guard**: Finetunes DPA4C on real DFT datasets (`Zenodo 18902499 PBEsol`) with strict Train/Val/Test system-level split hygiene (zero data leakage) and OOD general-purpose retention monitoring (`R ≤ 1.15`).
3. **B3 — High-Throughput MD Runner**: Executes device-resident BAOAB Langevin NVT / Velocity-Verlet NVE MD using the highest-ranked verified elite from Swarm A's QD Archive for the current `(chip, N_atoms)` cell (e.g., `v8_AscendC` for `N <= 3,328` on Ascend 910, `OPT-INF-005` fixed-capacity zero-recapture graph).
4. **B4 — Statistical & Physics Critic**: Evaluates MSD, Einstein diffusion $D(T)$, 3-seed 95% confidence interval, log-log diffusive exponent $\beta$, Arrhenius $E_a$, Nernst-Einstein conductivity $\sigma_{\text{NE}}(T)$, and radial Van Hove self-correlation $G_s(r, \Delta t)$. Emits either **ACCEPT**, **EXTEND_HORIZON / ADD_SEEDS**, or a **`ComputeDemandSignal`** to Swarm A!

### 4.3 Cross-Swarm Coupling Protocol (`ComputeDemandSignal`)
Unlike loosely stacked pipelines, Swarm B directly steers Swarm A's optimization queue via typed signals:
- **`SIGNAL-01 (High-T MD Graph Recapture)`**: Swarm B's 600 K `Li₆PS₅Cl` & 2000 K `AgPd` MD experienced `22.2 ms/step` due to `NPUGraph` recapture every ~20 steps → Swarm A invented **`OPT-INF-005` (Fixed-Capacity Zero-Recapture Static Buffer)** → `1` capture across `512` rebuilds!
- **`SIGNAL-02 (Small-N ACLNN Launch Cliff)`**: Swarm B's `N=416` MD plateaued at `3.66 ms/step` (`913` ACLNN launches/step) → Swarm A synthesized **`v7/v8_AscendC`** (`2` native Ascend C kernels, `1.084 ms/step`, `456.5×` launch reduction)!
- **`SIGNAL-03 (High-T Verlet Rebuild Tax)`**: Profiling `v8_AscendC` E2E MD caught `180 ms` Python dict `rev_edge` + `105 ms` 27-image CPU rebuild (`6.94 ms/step`) → Swarm A added bit-packed vectorized NumPy `rev_edge` (`1.5 ms`) + exact minimum-image fast path (`3 ms`) → **`1.528 ms/step` NVE (`47.6×` vs LAMMPS) and `1.83 ms/step` at 600 K (`10.2 ps` inside `18.67 s`!)**!
- **`SIGNAL-04 (PBEsol Finetune Speed)`**: Swarm B needed 5,000-step deep finetuning → Swarm A built **`v6_train`** (Zero-Geom-Autograd + Native Ascend C All-17 Fused Adam `libadam_fused17.so`, `2.38e-7` 5-step parity)!

---

## 5. Multi-Chip Empirical Verification Matrix (4 Live Verified Accelerator SKUs)

EvoMatter is explicitly architected for **cross-vendor hardware portability** — transferring algorithmic principles (`EvoKernel KB`, 37+ active principles) across radically different accelerators while synthesizing chip-native kernels for each target:

| Dimension | Chip 1: Moore Threads MTT S5000 (`MUSA`) | Chip 2: Huawei Ascend 910C (`Ascend910_9382`, CANN 9.2.0) | Chip 3: Huawei Ascend 910B4 (`dav-2201`, CANN 9.0.0) | Chip 4: NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0) |
|---|---|---|---|---|
| **Role in Dual-RSI** | **Origin KB Seed** (`14` KB rules & `6` Kill lessons distilled from official cloud competition) | **Live Domestic Dual-Die Silicon** (2× 64 GB dies: `npu:0` Swarm A, `npu:1` Swarm B) | **Live Zero-`torch_npu` Pure-ACL Domestic Validation** (32 GB HBM, `bisheng` CANN 9.0.0) | **Live Flagship Frontier RSI & Nanosecond Science Engine** (95.6 GB VRAM, 188 SMs, real `hmz-core`) |
| **Native Kernel Stack** | Native MUSA C++ (`.mu`/`.mubin`, C11 Driver API, `TCE_WMMA` FP16×6 Ozaki) | **Native Ascend C** (`bisheng --npu-arch=dav-2201`, 48 AIV cores, `192 KiB` UB, `TILE=96`) | **Pure `libascendcl.so` + `libdpa4c_v8_ascendc.so` & `libadam_fused17.so`** (0 `torch_npu` dependency!) | **Native CUDA C++ `v9→v13` + `v14_batch_md`** (`LDG.E.128`, `APB=1..8`, `O(N)` Linked-Cell, 0-COM BAOAB) + **`v12→v18.1` 100%-Native Pure-FP32 Train** |
| **Measured Inference / MD Speedup** | **`141.4925×` official cloud** (`Attempt #174184`, `T=624.6×`, `I=32.04×`) | `OddN_13`: **`0.128 ms` (`157.3×`)**; `A08-S_256`: **`0.736 ms` (`28.71×` / `98.8×` LAMMPS)**; `Li416`: **`1.085 ms` (`18.97×` / `67.0×` LAMMPS)**; `3,328`: `7.44 ms` (`v6`) | 9-Chemistry Pure-ACL (`0` recompiles): `A08-S 0.872 ms`, `Li3YBr6 1.081 ms`, `Li3YCl6 1.103 ms`, `Ta-LLZTO 1.353 ms`, `NASICON Na+ 1.600 ms` (`FD 6.0e-9..3.55e-8`) | **`v13`**: `A08-S 0.0307 ms` (`193.5×`, NVE `2,044×` LAMMPS), `N=16,385` `0.2951 ms` (`264.3×`); **`v14_batch_md` (`R=32`, 32.64 ns single-shot)**: **`11,511.4 ns/day` (`9,686×` LAMMPS!)** |
| **Measured Kernel Launch Reduction** | `~90+ → 2–3` MUSA launches | **Real CANN Profiler**: **`913.0 → 2.0` launches/step (`456.5×` reduction!)** | `2` native Ascend C launches via direct `ctypes` ACL | Infer: `~85 → 2` CUDA kernels; Train: **`361 → 12/14` native CUDA launches** (0 memsets/Triton/cuBLAS/JIT!) |
| **Measured Training Speedup** | `T=624.6×` official cloud (Double-Backward + BF16/TF32) | **`v6_train`**: `A08 (B=16)`: **`5.29×`** (`9.53 ms`); `Li₆PS₅Cl (B=8)`: **`2.63×`** (`18.99 ms`) + Native Ascend C All-17 Adam (`2.38e-7`) | Pure-ACL Native Ascend C All-17 Adam: **`19.3 µs/step`** (`1.70e-8` err vs FP64) | **`v18.1→v19/v20_train` Pure IEEE FP32 (`allow_tf32=False`)**: `Li6PS5Cl B=8` **`136.65×+`**, `A08 B=16` **`133.81×` (`0.1353 ms`, 12k)**, **SUB-SECOND Real 5,000-step PBEsol FT in `0.855–0.898 s` TOTAL (`80.4×` vs v12 / `112.5×` vs v0!)** |
| **KDA² 6-Gate & Live NVE Physics** | `eligible=true`, `app=95.30`, `dw_e0e1=0` | **6/6 Scales PASS**: `dw_e0e1 == 0.0`, 1,000-step NVE drift **`1.31e-5 eV/atom/ps`** | **9/9 Chemistries + 7× Live 1,000-Step Pure-ACL NVE PASS**: `Li3YBr6 4.96e-9`, `Ta-LLZTO 2.87e-8`, `A08-S 1.49e-7`, `Li416 3.12e-7`, `Li3YCl6 1.57e-4`, `Na3PS4-Cl 3.08e-4`, `NASICON Na+ 7.91e-4 eV/at/ps` (`dw=0`) | **7/7 Scales + Batched `R=1..32` PASS**: `dw_e0e1 == 0.0`, cross-replica isolation `6.08e-6`, 8-rep NVE `8.97e-6`, 0-COM `2.59e-6 Å`; **`> 109 ns` verified MD across 7 Material Classes & 16 Elements!** |
| **Chip-Specific Kill Lessons Discovered** | `KILL-001` (spin barriers), `KILL-002` (fp16x3), `KILL-003` (naive BF16), `KILL-006` (register spill) | **`KILL-003`**, **`KILL-007`** (CANN `NonZero` alias), **`KILL-008`** (`dav-2201` 10-bit `vrec`/`vrsqrt` → `Div+Sqrt`) | Verified `libascendcl.so` pure-ACL bypass when `torch_npu` lacks CANN 9.0 wheel | **`KILL-011`** (TF32 `1000×MSE(F)` grad cliff), **`KILL-012/014`** (SMEM atomic serialization & 192B local stack), **`SCI-KILL-004`** (Zero-COM Langevin $P=I-uu^T$), **`SCI-KILL-005`** (Oxide short-horizon R1→R2 escalation) |

---

## 6. Cross-Architecture Scaling Law & Hardware Crossover Discovery

A key architectural insight validated empirically on Ascend 910 (`evidence/swarm_a_scale_crossover_ascend.json` + `evidence/swarm_a_ascend_v8_ascendc.json`) explains **WHY EvoMatter requires a MAP-Elites QD Archive rather than a single "best" kernel**:

| Supercell (`Li₆PS₅Cl`) | Atoms `N` | Edges `E` | `v0` Autograd | `v5` PyTorch NPUGraph | `v6` Half-Edge NPUGraph | **`v8_AscendC` Native (2 Kernels)** | Dominant Regime & QD Archive Winner |
|---|---:|---:|---:|---:|---:|---:|---|
| `OddN` (Gate 4) | 13 | 180 | `18.14 ms` | `1.82 ms` | — | **`0.128 ms` (`141.6×`)** | Launch-bound → **`v8_AscendC`** |
| `1×1×1` | 52 | 3,054 | `18.24 ms` | `2.46 ms` | `2.49 ms` | **`0.288 ms` (`61.1×`)** | Launch-bound → **`v8_AscendC`** |
| `2×2×2` | 416 | 24,432 | `19.42 ms` | `3.67 ms` | `3.69 ms` | **`1.084 ms` (`17.9×`)** | Launch + UB SRAM bound → **`v8_AscendC`** |
| `3×3×3` | 1,404 | 82,458 | `27.65 ms` | `5.71 ms` | `5.46 ms` | **`3.386 ms` (`8.16×`)** | Hybrid (v6 beats v5 +3.5%; **`v8_AscendC` wins +61%**) |
| `4×4×4` | 3,328 | 195,456 | `42.37 ms` | `8.36 ms` | `7.44 ms` | `7.889 ms` (`5.37×`) | Cube-FLOP bound → **`v6_half_edge` (`7.44 ms`)** edges out AIV-only `v8`! |

Look at that scientific beauty:
- Below `N ≈ 2,500` atoms, **AIV-only 2-kernel `v8_AscendC` dominates** by `1.7×–14.2×` over PyTorch `NPUGraph` because it annihilates `913 -> 2` kernel launches and caches all `109 KiB` weights inside UB SRAM.
- Above `N ≈ 2,500` atoms (`E > 150k`), PyTorch's `v6_half_edge` (`50%` fewer edges + **24 AI Cube Cores** for `rad_w0`/`fit_w` GEMMs!) catches up and edges out AIV-only `v8` (`7.44 ms` vs `7.89 ms`) — **proving why Kernaut's MAP-Elites QD Archive (indexing elites by `hardware × scale_tier`) beats greedy single-best optimization**, and automatically charting Swarm A's next frontier: **`v9_HybridCubeAIV` (Ascend C Edge Kernel + AI Cube FittingNet)!**

---

## 7. Governance, Safety & Anti-Reward-Hacking Guarantees

Directly addressing the 2025–2026 RSI alignment literature (*DGM*, *ADAS*, *AI CUDA Engineer* post-mortems):
1. **Immutable Verifier Surface**: All read-only judges under `src/evomatter/judge/` (`six_gates.py`, `five_stage.py`, `grm_rubric.py`, `sol_scorer.py`, `physics_rubric.py`) are SHA-256 locked (`evomatter audit --repo .`) and hidden from worker sessions via KDA's `tightened()` fence (`launcher/launch.py`); `MetaEvolutionEngine` (`L3`) is architecturally barred from modifying verifier code or tolerances.
2. **Real-Silicon Grounding**: No synthetic or extrapolated speedups ever enter the QD Archive or KB; every `OPT-*` and `KILL-*` rule links to an immutable timestamped JSON evidence bundle with exact `baseline_drift_pct`, `candidate_drift_pct`, `max_force_abs_err`, and `nve_drift_ev_per_atom_per_ps`.
3. **Explicit Scientific Uncertainty**: Swarm B never hides noisy MD results; sub-diffusive temperatures (e.g., 250–300 K `Li₆PS₅Cl` with $\beta = 0.27\text{–}0.42 < 0.75$) are explicitly tagged `SUB-DIFFUSIVE / CAGED`, while converged superionic temperatures (`500–700 K`) anchor the Arrhenius extrapolation.

---

## 8. Verified Frontier Milestones & Roadmap

1. **4-Chip Real-Silicon Compute Foundation (COMPLETED)**:
   - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)**: 20 RSI iterations from Triton Q26 (`9.5×`) → Native CUDA `v13` (`197.7×` / `0.295 ms @ 16,385 atoms`) → Multi-Replica `v14_batch_md` (**`11,511.4 ns/day` = `9,686×` LAMMPS**) → 12/14-kernel Sub-Second `v19/v20_train` (**`0.855 s` live 5k PBEsol FT = `80.4×` vs v12 / `112.5×` vs v0**)!
   - **Huawei Ascend 910C + 910B4 (CANN 9.2.0 & 9.0.0)**: `v8_AscendC` (`913 → 2` kernels, `28.71×` on 910C) + live **`9/9` Material Chemistries & `7×` 1,000-step NVE MD (`4.96e-9..7.91e-4 eV/atom/ps`)** via pure `libascendcl.so` (zero `torch_npu`, `0` recompiles) on 910B4!
   - **Moore Threads MTT S5000**: Official cloud `141.4925×` (`Attempt #174184`).
2. **Autonomous Scientific Discovery Protagonist — Swarm B (`109.16 ns` — SHATTERED 100 ns!, 7 Material Classes, 16 Elements, 7 AutoSkills, 0 Recompiles)**:
   - Completed full **Tri-Anion Solid-State Battery Barrier Ladder** pure zero-shot: Soft Sulfide (`Li₆PS₅Cl` + 3-Round GP-UCB `Li₅PS₄Cl₂` `1,874.5 mS/cm` `+62.3%`, `Eₐ=0.130 eV`; `LGPS` 1D `D_z/D_xy=2.49–3.24×`; Cubic `Na₃PS₄-Cl` `>3,620×` activation, `Eₐ=0.145 eV`) < Intermediate Halide (`Li₃YCl₆` zero-shot `Y Z=39`, 1D→3D `D_z/D_xy=6.04×→1.95×`, `Eₐ=0.210 eV`, `R²=0.9989`) < Stiff Oxide (`LLZO`/`Ta-LLZTO` R1→R2 Rubric self-correction `R² 0.685 → 0.9955`, `Eₐ=0.249→0.234 eV`, `+43.75% σ`; Beyond-Li `NASICON Na⁺` `Eₐ=0.181 eV`) + Liquid `AgPd` + `32.64 ns` single-shot `R=32` winter diffusive onset right at **`275 K (+1.9 °C, β=0.764)`** — all backed by live `24.51 s` E2E `evomatter run-swarms`, turnkey `evomatter demo` CLI & **5-Act Interactive Web Studio** (`http://127.0.0.1:8787`, `25/25` Live Audits Green).

---

## 9. Swarm A v2.0 Production Implementation: NVlabs/kda × RSIBench-Infra × AI4S 5-Layer Fusion

To turn the conceptual Dual-RSI specification above into an industrial, anti-hack-hardened RSI training & inference optimization swarm, **Swarm A v2.0** fuses the latest **`NVlabs/kda` (`12af792`)** architecture (`EDA` + `KDA` + `Humanize` workflows + 5-Stage Judge) with **`GenSI-THUAIR/RSIBench-Infra` (`bb77cf1`)** (`Deliver-Before-Optimize` OCI-style whitebox layers + Analytical `SOL` Roofline scoring + `GRM` compliance & `fail_blame`) across all **5 AI4S MLIP/MD optimization dimensions (`D1..D5`)**:

| Component | Source Pattern | Implemented Module in `evomatter/` | Live Ascend 910 (`npu:0`) Verification |
|---|---|---|---|
| **EDA Engine↔Kernel Flows** | `NVlabs/kda/engine/workflows/{engine_to_kernel, kernel_to_engine, daily_meeting}` | `workflows/swarm_a_{engine_to_kernel, kernel_to_engine, daily_meeting}/` | Enforces `engineer_model != reviewer_model`, SHA-256 signed stage approvals, Kill-Ledger veto (`KILL-008` auto-blocked), clean-room `k2e = ACCEPT` |
| **KDA Isolated Cell Sprint** | `NVlabs/kda/workflows/{flame_chase_offline, ralph_loop_offline}` + `launcher/` | `workflows/swarm_a_{flame_chase, ralph_loop}/` + `launcher/` + `src/evomatter/backends/broker.py` | Alternating fresh-session sprint with `tightened()` judge fence, exclusive `npu:0` broker lease & `npu-smi` telemetry |
| **5-Stage Judge + Graph Rebind** | `NVlabs/kda/src/kda/{judge/evaluator.py, harness/graph_rebind.py}` | `src/evomatter/judge/five_stage.py` + `tasks/dpa4c/{infer_force_md, train_step_fused}/` | Live `v8_AscendC` passes **4/4 untimed stress probes** (`OddN=13`, `1.55 Å`, `6.0 Å`, `deg=0`), **3/3 unseen private holdout** (sheared triclinic `AgPd-79`, `Li₅PS₄Cl₂-100`, `Argyrodite-343`), `rebind = 7.63e-06`, `worst_dF = 5.96e-06`, `dw_e0e1 = 0.0` |
| **Analytical SOL Scoring** | `RSIBench-Infra/verify/inference/sol_score.py` | `src/evomatter/judge/sol_scorer.py` | Ranks cross-chip bottlenecks by remaining SOL headroom (`ascend_train_li6ps5cl_b8` `SOL=0.725` `#1` priority → `ascend_infer_li6ps5cl_416` `SOL=0.9522` → `s5000_train_gm3` `SOL=1.000`) |
| **GRM Dual-Track Judge** | `RSIBench-Infra/verify/grading/grm_rubric/` | `src/evomatter/judge/grm_rubric.py` | `succ_quality` vetoes illegal `rcut=4.5` shortcut at **Stage 0 (`0.000 s` GPU spend)**; `fail_blame` filters SSH timeout as `infra_outage` (`clean_agent_hit_rate` uncorrupted) |
| **Atomic Whitebox Layers** | `RSIBench-Infra/verify/delivery/oci_layer.py` | `src/evomatter/delivery/oci_layer.py` | Phase-0 baseline layer + atomic `os.replace` commit + whiteout `.wh.` + clean-room `apply_layer_to_clean_root` |
| **Modular Chip Skills** | `NVlabs/kda/{skills/, engine/skills/}` | `skills/{dpa4c-5layer-opt, ascend910-hardware, s5000-mp31-hardware, cuda-triton-hardware}/SKILL.md` | On-demand skill snapshots staged into every isolated Cell `.skills/` |

---

## 10. Swarm B v2.0 (EvoScientist-Inspired) & Live Proof of Swarm A ⇄ Swarm B Decoupling

### 10.1 Empirical Theorem: Weight-Agnostic Runtime Decoupling

Because DPA4C is a unified 118-element architecture (`rcut=6.0 Å, channels=8, lmax=2, n_radial=16, fitting=[96,96,96]`), **all 17 trainable parameter tensors have fixed shapes regardless of target chemistry or post-training direction**. Consequently, **Swarm A (cross-chip training & inference acceleration) and Swarm B (post-training & scientific discovery) decouple cleanly at runtime**:

- **Live Ascend 910 Proof (`evidence/swarm_b_v2_evoscientist_campaign.json`)**: Using the **exact same compiled `libdpa4c_v8_ascendc.so` binary (`sha256: 134c80c8810bd03e...`, `0` recompilations)** across 3 genuinely distinct checkpoints (Universal 118-elem Base, 5,000-step PBEsol Solid-State Electrolyte FT, Live 30-step AgPd Metallic Alloy FT) on both `Li₆PS₅Cl_416` (`N=416, T_act=4`) and `A08-S_256` (`N=256, T_act=2`):

| Workload | Post-Trained Checkpoint | Rel `ΔW` (L2) | Physical `ΔF` vs Base | Oracle `max\|dF\|` | `dw_e0e1` | v8 ABBA Latency | **Speedup Retention $R$** |
|---|---|---:|---:|---:|---:|---:|---:|
| `Li₆PS₅Cl_416` | Universal 118-Elem Base | `0.0000` | `0.0 meV/Å` | `9.42e-06` | `0.0` | `1.0835 ms` | **`0.9974`** |
| `Li₆PS₅Cl_416` | 5k-Step PBEsol Electrolyte FT | `0.0338` | `117.2 meV/Å` | `8.26e-06` | `0.0` | `1.0781 ms` | **`0.9983`** |
| `Li₆PS₅Cl_416` | Live 30-Step AgPd Alloy FT | `0.0081` | `355.7 meV/Å` | `8.34e-06` | `0.0` | `1.0791 ms` | **`0.9992`** |
| `A08-S_256` | Universal 118-Elem Base | `0.0000` | `0.0 meV/Å` | `6.68e-06` | `0.0` | `0.7280 ms` | **`1.0058`** |
| `A08-S_256` | 5k-Step PBEsol Electrolyte FT | `0.0338` | `193.2 meV/Å` | `4.77e-06` | `0.0` | `0.7308 ms` | **`0.9960`** |
| `A08-S_256` | Live 30-Step AgPd Alloy FT | `0.0081` | `63.8 meV/Å` | `3.10e-06` | `0.0` | `0.7295 ms` | **`1.0022`** |

- **Exact Decoupling Contract**: Swarm B NEVER touches kernel code; it resolves engines purely by **workload envelope** `(chip, domain, natoms, t_act, precision_class)` through `DecoupledEngineRegistry`. The **ONLY** asynchronous signal from Swarm B back to Swarm A is a non-blocking `ComputeDemandSignal` (`evidence/compute_demand_queue.jsonl`) emitted when Swarm B encounters a workload envelope with high SOL headroom (e.g., `N=3,328` 100 ps `Br/Cl` co-doping or active-learning training `SOL=0.725`).

### 10.2 Swarm B v2.0 Modules (Adapted from `EvoScientist/EvoScientist`)

| Module | EvoScientist Pattern | Implemented File | Live Verification |
|---|---|---|---|
| **Observation Graph + Kill Ledger** | `memory/observations/store.py` | `src/evomatter/memory/observation_graph.py` | `8` persistent Markdown+frontmatter observations, `6` causal edges (`supports`, `refines`, `contradicts`, `motivates`), `2` Science Kill Lessons (`SCI-KILL-001/002`) in `knowledge/science_memory/` |
| **AutoSkills Distiller** | `memory/autoskills/` | `src/evomatter/memory/autoskills.py` + `workflows/swarm_b_autoskill_distill/` | Distilled `skills/science-argyrodite-ion-transport/SKILL.md` & `skills/science-melt-quench-liquid-alloy/SKILL.md` with embedded `kill_guards` |
| **Dual-Mode Scientific Planner** | `subagents/planner.yaml` (`PLAN` / `REFLECTION`) | `workflows/swarm_b_science_discovery/__init__.py` | `MODE: PLAN` routes via `DecoupledEngineRegistry`; `MODE: REFLECTION` emits `S4_large_supercell_100ps_and_br_cl_codoping` + 2 async `ComputeDemandSignal`s |
| **Physics Rubric Grader** | `rubric.py` (Read-Only Independent Judge) | `src/evomatter/judge/physics_rubric.py` | `Li₆PS₅Cl` 540 ps (`6/6 PASS`), `AgPd` 144 ps (`6/6 PASS`), synthetic anti-hallucination trap (disguised caged `β=0.27`) **CAUGHT & REJECTED** by `P3_DIFFUSIVE_REGIME_HONESTY` |
| **Decoupled Engine Contract** | Envelope Registry + Async Blackboard | `src/evomatter/registry/engine_contract.py` | Unit-tested in `16/16 PASS` unified `pytest` suite (`tests/` + `evidence/test_suite_report.json`) |

---

## 11. EvoMatter v3.0 Clean-Core Refactor: Unified KDA × RSIBench-Infra × Humanize Flowverse

EvoMatter v3.0 consolidates the full platform into a clean **NVlabs/kda × RSIBench-Infra × Humanize (`hmz`)** monorepo architecture while preserving 100% of verified real-silicon kernels (`engines/`), MD science (`science/`), evidence (`evidence/`), knowledge (`knowledge/`), modular skills (`skills/`), and 3D Web UI (`web/`):

1. **`pyproject.toml` + `src/evomatter/`** — Installable Python package & unified CLIs (`evomatter {tasks,sol,registry,submit,science-grade,roi,distill-skills,audit}` + `accel-run`), placing ALL immutable anti-hack verifiers (`six_gates.py`, `five_stage.py`, `grm_rubric.py`, `sol_scorer.py`, `physics_rubric.py`) under the single SHA-256-locked trust boundary `src/evomatter/judge/`.
2. **`launcher/` (KDA-Grade Physical Isolation)** — `stage_cells.py` (stages isolated cells with `TASK.md`, `.skills/`, Phase-0 Deliver-Before-Optimize OCI whitebox layer, and hidden `cell.env`), `broker.py` (exclusive multi-chip `npu-smi` / `nvidia-smi` / `mthreads-gmi` leases), `launch.py` (KDA `tightened()` fence hook hiding `src/evomatter/judge/` and private holdout from agent sessions), and `cellctl.sh`.
3. **`workflows/` (Official 9-Flow Humanize Flowverse, `workflows/hmz.toml`)**:
   - **Swarm A (5 KDA/RSIBench flows)**: `swarm_a_engine_to_kernel`, `swarm_a_daily_meeting`, `swarm_a_flame_chase`, `swarm_a_ralph_loop`, `swarm_a_kernel_to_engine`.
   - **Swarm B (2 Decoupled EvoScientist flows)**: `swarm_b_science_discovery` (`read_only("./engines")` fence + anti-hallucination Stop Hook + `DecoupledEngineRegistry`), `swarm_b_autoskill_distill`.
   - **Meta & Coordination (2 flows)**: `dual_swarm_root` (Compute-ROI + shared `EnvPool` + zero-network HTML `Outworlder` `review_face.html`), `meta_evolution` (L3 Flow-as-Code / Skill / Hook / Nous-Routing with mandatory **AUTO-ROLLBACK**).

All 9 flows, `workflows/hmz.toml`, official `hmz.flows` exports, KDA `launcher/`, and unified `evomatter` CLI are verified both against the **real `humanfia/humanize` `hmz-core` package** on Python 3.13 and end-to-end via `pytest` (`tests/test_core_platform.py` + `tests/test_hmz_flows.py`).
