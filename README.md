# EvoMatter — Dual-Swarm Self-Evolving AI for Scientific Discovery & AI Infra

**Hackbridge × neXus AI Hackathon 2027 · Track 03: AI for Science**  
Team: **RSI AI for Scientific Discovery**

> **Science, evolving itself.**  
> One RSI Agent Swarm continuously evolves heterogeneous scientific-computing engines (Swarm A · AI Infra), while a second RSI Agent Swarm autonomously designs, finetunes, simulates, and statistically validates materials-science experiments (Swarm B · Scientific Discovery). Same hardware and time budget — order-of-magnitude more rigorous, reproducible science.

![EvoMatter Dual-Swarm Architecture](docs/assets/EvoMatter-16x9.png)

---

## Verified Results & Assets (as of 2026-12-23, 100% Real Silicon Measured)

1. **Historical Swarm-A Evolution Seed — Moore Threads MTT S5000 (Official Cloud Benchmark)**:
   - Official cloud trajectory on DPA4C Nano (`1× → 59.75× → 104.10× → 107.63× → 123.00× → 130.75× → 141.4925×`):
     - Final `:v19` (`Attempt #174184`): **`141.4925×`** overall (**Training `612.12×`** [`A01=487.56×`, `A08=781.97×`, `G06=601.57×`], **Inference `32.71×`**, **Application Score `95.3023`**, eligible).
   - Distilled into `knowledge/s5000_kb_v0.json` and `evidence/replay_s5000.json`, then live-evolved on Ascend 910 into **`knowledge/evokernel_kb_v1.json`** (**22 entries**: `OPT-INF-001..008`, `OPT-TRN-001..005`, `L2-STRAT-*`, `KILL-001..010`).
2. **Swarm-A Native Huawei Ascend 910 Breakthroughs (`openlibing-neXus002`, Dual-Die `Ascend910_9382`, CANN 9.2.0)**:
   - **`v8_AscendC` Native 2-Kernel UB-Resident Engine** (`engines/ascend_cann/dpa4c_v8_ascendc.asc`):
     - Real CANN `torch_npu.profiler` proves **`913` ACLNN launches/step (`3,994 µs`) → `2` Native Ascend C kernels/step (`1,083 µs`, `456.5×` launch cut)**: `dpa4c_mega_atom_v8_kernel` (`970.5 µs`) + `dpa4c_force_finalize_v8_kernel` (`112.2 µs`).
     - **6/6 Systems PASS ALL 6 KDA² Anti-Reward-Hacking Gates** (`max|ΔE| <= 3.5e-7`, `max|ΔF| < 1e-5`, bit-exact `dw_e0e1 == 0.0`, `Gate-3 < 1.2e-5`):
       - `OddN_13 (Gate-4)`: **`0.1257 ms`** (**`157.3×`** vs `v0`, `14.6×` vs `v5`, **`578.2×`** vs LAMMPS)
       - `Li₆PS₅Cl_52 (1×1×1)`: **`0.2902 ms`** (**`66.4×`** vs `v0`, `8.50×` vs `v5`, **`250.5×`** vs LAMMPS)
       - `A08-S (256)`: **`0.7362 ms`** (**`28.71×`** vs `v0`, `4.43×` vs `v5`, **`98.75×`** vs LAMMPS `72.7 ms`)
       - `Li₆PS₅Cl_416 (2×2×2)`: **`1.0849 ms`** (**`18.97×`** vs `v0`, `3.44×` vs `v5`, **`67.01×`** vs LAMMPS)
       - `Li₆PS₅Cl_1404 (3×3×3)`: **`3.39 ms`** (**`8.26×`** vs `v0`, `1.69×` vs `v5`)
       - `Li₆PS₅Cl_3328 (4×4×4)`: **`7.88 ms`** (**`5.13×`** vs `v0`), where **`v6_half_edge` (`7.44 ms`, Cube-FLOP 50% edge reduction)** beats AIV-only `v8` — proving MAP-Elites multi-scale QD routing!
     - **End-to-End `v8_AscendC` 1,000-Step NVE Audit**: **`1.528 ms/step` (`47.58×` vs LAMMPS)**, drift **`1.314e-05 eV/atom/ps`** (`PASS`), `1` graph capture across `25` rebuilds.
     - **Fixed 20s Wall-Clock Demo (`600 K`, `Li₆PS₅Cl_416`)**: **`10.2 ps`** (`3 seeds × 3.4 ps`) in `18.671 s` (`1.83 ms/step`), `512` neighbor rebuilds with **`0` recaptures** (`9.2×–17×` vs `v0`).
   - **`v6_train` Native Ascend C All-17 Fused Adam** (`adam_fused17_ascendc.asc`): **`5.29×`** on `A08 (B=16)` (`50.40 → 9.53 ms`), **`2.63×`** on `Li₆PS₅Cl (B=8)`, 5-step trajectory parity **`2.38e-7`** vs `torch.optim.Adam`.
   - **Live 4-Arm Coupled Dual-RSI Architecture Ablation** (`evidence/dual_rsi_4arm_arch_ablation_ascend.json`): `Arch-4 Full EvoMatter` achieves **`6.06×`** E2E MD throughput vs `Arch-1 Cold` (`100%` vs `50%` hit rate), **`2.60×`** vs `Arch-2 Greedy`, and full multi-scale Pareto optimality (`41` verified QD Elites, `72` EventBus records).
   - **Swarm-A v2.0 (`NVlabs/kda` × `RSIBench-Infra`) Live Verification** (`evidence/swarm_a_v2_kda_rsibench_campaign.json`): `v8_AscendC` passes **4/4 unseen stress probes** (`OddN=13`, `1.55 Å`, `6.0 Å`, isolated `deg=0`) + **3/3 unseen private holdout** (sheared triclinic `AgPd-79`, `Li₅PS₄Cl₂-100`, `Argyrodite-343`) + live `NPUGraph` `rebind = 7.63e-06`, **`SOL = 0.9522`**, **`k2e = ACCEPT`**; illegal `rcut=4.5` shortcut vetoed at Stage 0 (`0.000 s` GPU spend) by `GRM succ_quality`.
3. **Swarm-B v2.0 (`EvoScientist`-Inspired) Autonomous Material Science & Weight-Agnostic Decoupling Proof (`981 ps` Total Real MD on Ascend 910, 118-Element DPA4C)**:
   - **Live 3-Checkpoint Weight-Agnostic Decoupling Proof** (`evidence/swarm_b_v2_evoscientist_campaign.json`): The **exact same compiled `libdpa4c_v8_ascendc.so` (`0` recompilations)** achieves **Speedup Retention `R = 0.9960–1.0058`** (mean `0.9998`), `max|ΔF| <= 9.42e-06`, and `dw_e0e1 == 0.0` across 3 distinct post-training weight states (118-elem Base, 5k-step PBEsol Electrolyte FT, Live AgPd Alloy FT; physical force divergence up to `355.7 meV/Å`), proving Swarm A and Swarm B decouple cleanly along workload envelopes via `DecoupledEngineRegistry` + async `ComputeDemandSignal`.
   - **EvoScientist Memory, AutoSkills & Anti-Hallucination Grader**: Persistent file-backed `ObservationGraphStore` (`knowledge/science_memory/`: `8` observations, `6` causal edges, `2` Science Kill Lessons), distilled `skills/science-{argyrodite-ion-transport, melt-quench-liquid-alloy}/SKILL.md`, and independent read-only `PhysicsRubricGrader` (`Li₆PS₅Cl` & `AgPd` `6/6 PASS`, synthetic caged `β=0.27` hallucination trap caught & rejected).
   - **5,000-Step PBEsol Deep Finetune** (`198.1 s`, Zenodo 18902499): Test E-RMSE **`3.210 meV/atom`** (`1.777 meV/atom` shifted), Test F-RMSE **`69.12 meV/Å`** (`↓2.27×` from `156.59 meV/Å`), **Speedup Retention `R = 1.029`**.
   - **6-Temperature `Li₆PS₅Cl` Long-Horizon Arrhenius (`540 ps` = `6T × 30 ps × 3 seeds`, `250–700 K`)**: Diffusive `300–700 K` **`R² = 0.9801`**, **`Eₐ = 0.130 eV`**, `Li_MSD = 25.13 Å²` vs crystalline `FW_MSD = 1.69 Å²` at `700 K`, Van Hove hops `> 2.5 Å` rising **`2.8% (250 K) → 48.7% (700 K)`**.
   - **3-Phase Halide-Doping Mechanism via `v8_AscendC` (`297 ps` in `532 s`, `1` graph capture)**: `Li₇PS₆ → Li₆PS₅Cl → Li₅PS₄Cl₂` monotonically boosts $D_{\mathrm{Li}}$ **`+29%` at `600 K`** and **`+34%` at `500 K`** (`+50%–124%` inter-cage hops `> 2.5 Å`) while framework stays crystalline (`0.86–1.04 Å²`).
   - **Melt-Quench Liquid `AgPd` (`2000 K`, `144 ps` = `3 comp × 16 ps × 3 seeds`)**: True liquid diffusivity `D = 1.5–2.5 × 10⁻⁵ cm²/s` (`MSD = 17–22 Å²`) + partial RDF `g(r)` across `25% / 50% / 75% Ag`.
4. **Unified Humanize (`hmz`) 7-Dimension RSI Flows (`.hmz/flows/`) & `20/20` Automated Verification Suite**:
   - Production-ready `hmz` project flows: `@local/swarm_a_infra`, `@local/swarm_b_science`, `@local/evomatter_root` (Compute-ROI coordinator + zero-network HTML `Outworlder` `Face`), and `@local/meta_evolution` (L3 Flow-as-Code / Skill / Hook / Nous-Routing with mandatory auto-rollback). See [.hmz/README.md](.hmz/README.md) and `tests/test_hmz_flows.py` (`20/20` tests PASS in `evidence/test_suite_report.json`).
5. **NVIDIA CUDA + Custom OpenAI Triton Suite (Chip #3 — Collision-Guarded & Armed)**:
   - Full Fwd + Bwd custom Triton kernels (`engines/nvidia_cuda/triton_dpa4c_kernel.py`), 6-gate ABBA harness (`swarm_a_nvidia_triton_bench.py`), and 1-command headless runner (`scripts/run_colab_h100.mjs`) ready for immediate execution once sibling Colab slot `infini-g4` frees up.

---

## Prototype Quickstart (Zero-Install Web App)

Start the Apple-minimalist 5-page 3D EvoMatter Web App locally (requires only Node.js):

```powershell
node web/server.mjs
```

Open **`http://127.0.0.1:8787`** (`Home` / `Research` / `Swarm` / `Laboratory` / `Evolution` · `Live` / `Replay` / `Compare`).  
See [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md) for the formal literature-grounded Coupled Dual-RSI Architecture specification, and [docs/PROTOTYPE_WALKTHROUGH.md](docs/PROTOTYPE_WALKTHROUGH.md) for the live prototype walkthrough & headless NVIDIA Colab CLI instructions.

---

## Monorepo Architecture (`evomatter/`)

```text
neXus-2027/
├── EvoMatter.html / EvoMatter-16x9.{png,svg,pdf}   # Early design & pitch visuals
├── neXus001-A3/                                    # Dec 16 Ascend A3 feasibility evidence
└── evomatter/                                      # Main Hackbridge x neXus 2027 codebase
    ├── README.md                                   # Project overview & quickstart
    ├── docs/
    │   ├── WEEK1_SCIENCE_PLAN.md                   # Li6PS5Cl + AgPd validation protocol
    │   ├── CHECKPOINTS_ROADMAP.md                  # CP1 -> CP2 -> CP3 -> Semi-Final checklist
    │   └── ARCHITECTURE.md                         # Dual-Swarm + Orchestrator + Verification spec
    ├── orchestrator/                               # Self-built RSI Swarm Orchestrator (Python)
    │   ├── core/                                   # Event bus, DAG scheduler, git worktree sandbox
    │   ├── adapters/                               # Native Harness adapters (Codex CLI / Claude Code / AGY)
    │   ├── compute/                                # Remote runners: HiDevLab SSH (910B/910C) + Google Colab/GCP (A100/L4)
    │   ├── verifier/                               # Immutable accuracy, physics & ABBA speed gates
    │   └── meta_evolution/                         # L2 strategy & L3 swarm topology evolution + rollback
    ├── swarms/
    │   ├── swarm_a_infra/                          # AI Infra Engine Evolution (Profiler, Kernel, Validator, Integrator)
    │   └── swarm_b_science/                        # Autonomous Material Science (Planner, Finetuner, MD, Analyst)
    ├── engines/
    │   ├── common/                                 # DPA4C PyTorch baseline, static neighbor graph, DP exporter
    │   ├── nvidia_cuda/                            # NVIDIA A100/L4/H100 (CUDA + Triton + CUDA Graph)
    │   ├── ascend_cann/                            # Huawei Ascend 910B/910C/A3 (CANN + Triton-Ascend + Ascend C)
    │   └── metax_maca/                             # [P1] MetaX C500/C550
    ├── science/
    │   ├── datasets/                               # Download & DeepMD conversion scripts (Li6PS5Cl Zenodo 18902499, AgPd A08)
    │   ├── scenarios/
    │   │   ├── agpd_alloy/                         # Expert scenario: composition -> RDF, MSD, diffusion
    │   │   └── li6ps5cl_battery/                   # Public scenario: temperature -> Li-ion diffusion & Arrhenius curve
    │   └── analysis/                               # RDF, MSD, Einstein D(T), multi-seed confidence intervals, auto-followup logic
    ├── knowledge/
    │   ├── s5000_kb_v0.json                        # Structured architecture-agnostic optimization KB from S5000 141.49x
    │   └── transfer_matrix.json                    # Cross-chip transfer & finetuned speedup retention R records
    ├── evidence/                                   # Immutable experiment logs, ABBA receipts, replay timelines, trajectories
    ├── web/                                        # Apple-minimalist 5-page Web UI (Next.js/React + Three.js 3D viewer)
    │   ├── Home / Research / Swarm / Laboratory / Evolution
    │   └── Live / Replay (Time Machine) / Compare (10s live re-benchmark)
    └── scripts/                                    # Reproducible 1-command setup, benchmark & checkpoint packaging scripts
```

---

## Target Compute Matrix

| Vendor | Hardware | Access | Role | Priority |
|---|---|---|---|---|
| **NVIDIA** | A100 / L4 / H100 | Google AI Ultra (2,000 Colab CUs/mo + GCP credits) | Mainstream CUDA/Triton engine, live Compare demo, RSI ablation | **P0** |
| **Huawei Ascend** | 910B / 910C / A3 | HiDevLab / OpenLiBing SSH | Domestic NPU engine (CANN / Triton-Ascend), cross-vendor transfer | **P0** |
| **Moore Threads** | S5000 | Historical Verified Run (`1× → 141.4925×`) | Knowledge Base `v0` seed & Time Machine historical evolution data | **Done (Seed)** |
| **MetaX** | C500 / C550 | Optional P1 extension | Third vendor CUDA-like transfer validation | **P1** |
