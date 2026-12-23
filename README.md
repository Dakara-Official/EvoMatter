# EvoMatter — Dual-Swarm Self-Evolving AI for Scientific Discovery & AI Infra

**Hackbridge × neXus AI Hackathon 2027 · Track 03: AI for Science**  
Team: **RSI AI for Scientific Discovery**

> **Science, evolving itself.**  
> One RSI Agent Swarm continuously evolves heterogeneous scientific-computing engines (Swarm A · AI Infra), while a second RSI Agent Swarm autonomously designs, finetunes, simulates, and statistically validates materials-science experiments (Swarm B · Scientific Discovery). Same hardware and time budget — order-of-magnitude more rigorous, reproducible science.

![EvoMatter Dual-Swarm Architecture](docs/assets/EvoMatter-16x9.png)

---

## Verified Foundation & Assets (as of 2026-12-23)

1. **Historical Swarm-A Evolution Seed (MTT S5000, Real Official Cloud Benchmark)**:
   - Official cloud trajectory on DPA4C Nano (`1× → 59.75× → 104.10× → 107.63× → 123.00× → 130.75× → 141.4925×`):
     - Final `:v19` (`Attempt #174184`): **`141.4925×`** overall (**Training `612.12×`** [`A01=487.56×`, `A08=781.97×`, `G06=601.57×`], **Inference `32.71×`**, **Application Score `95.3023`**, eligible).
   - Full auditable L1/L2/L3 evolution traces (2,900+ swarm coordination logs, 10 ISA/Roofline blueprints, accuracy-gate rollbacks, 4-leg ABBA calibration) distilled into `knowledge/s5000_kb_v0.json` and `evidence/replay_s5000.json`.
2. **Unified 118-Element DPA4C Pretrained Backbone (`pretrained-dev.pt`)**:
   - Verified directly on checkpoint `f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a`:
     - Architecture: `dpa4c` (`rcut=6.0 Å`, `channels=8`, `lmax=2`, `n_radial=16`, Bessel basis, `fitting_net=[96,96,96]` SiLU, `ntypes=118`).
     - Solid-state Li-ion electrolyte elements are **natively pretrained** with above-average embedding norms (`mean=0.6717`):
       - `Li` (`idx=2`, norm `0.8998`, bias `-1.7412 eV`)
       - `P` (`idx=14`, norm `0.8866`, bias `-7.6777 eV`)
       - `S` (`idx=15`, norm `0.9291`, bias `-4.8768 eV`)
       - `Cl` (`idx=16`, norm `0.8433`, bias `-2.7971 eV`)
       - `Sn` (`idx=49`, norm `0.6318`), `Ge` (`0.7010`), `O` (`1.2362`), `La` (`0.7592`), `Zr` (`0.6452`)
     - Alloy elements: `Ag` (`idx=46`, norm `0.6069`), `Pd` (`idx=45`, norm `0.7167`).
   - **Result**: One unified DPA4C engine runs BOTH the expert scenario (**AgPd liquid alloy composition response**) AND the public scenario (**Li₆PS₅Cl solid-state battery Li-ion diffusion vs temperature**), enabling direct measurement of **finetuned speedup retention $R$**.
3. **Ascend Feasibility Proven (`neXus001-A3`, 2026-12-16)**:
   - DPA4C single-point (`1.79e-7 eV/atom` error vs reference), 2,000-step finetuning (`A01/A08/G06`), `.pt2` export, 80,000-step AgPd MD (25% vs 50% Ag), and Triton-Ascend + `msprof` verified on Ascend 910.

---

## Prototype Quickstart (Zero-Install Web App)

Start the Apple-minimalist 5-page 3D EvoMatter Web App locally (requires only Node.js):

```powershell
node web/server.mjs
```

Open **`http://127.0.0.1:8787`** (`Home` / `Research` / `Swarm` / `Laboratory` / `Evolution` · `Live` / `Replay` / `Compare`).  
See [docs/PROTOTYPE_WALKTHROUGH.md](docs/PROTOTYPE_WALKTHROUGH.md) for the full Dual-RSI architecture (`Humanize2 × KDA² × Kernaut × EvoKernel`), Ascend 910 & MTT S5000 verified numbers, and collision-guarded `google-colab-cli` NVIDIA H100/PRO 6000 execution instructions.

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
