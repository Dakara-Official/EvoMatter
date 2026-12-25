<div align="center">

# EvoMatter

**Autonomous Materials Discovery Powered by a Self-Evolving Cross-Chip Compute Engine**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
  <a href="PROGRESS.md"><img src="https://img.shields.io/badge/Progress-Weekly%20Log-0D9488?style=for-the-badge" alt="Weekly Progress" /></a>
</p>

**Hackbridge × neXus AI Hackathon 2027 · Track 03: AI for Science**  
Team: **RSI AI for Scientific Discovery**

</div>

![EvoMatter Architecture](docs/assets/EvoMatter-en-16x9.png)

---

## Why EvoMatter?

Universal machine-learning interatomic potentials (like 118-element DPA4C) let researchers simulate almost any material at near-quantum accuracy — yet two bottlenecks keep autonomous discovery stuck:

1. **Simulators are too slow.** Standard PyTorch runs launch hundreds of tiny GPU kernels per timestep (20–73 ms/step), making nanosecond molecular dynamics (MD) and iterative fine-tuning painfully slow across both NVIDIA GPUs and domestic AI accelerators.
2. **AI scientists cannot verify physics.** Existing research agents treat simulators as black boxes: they rarely run closed-loop MD validation, catch broken chemistry or energy drift, or adaptively retrieve the exact quantum data needed to fix a failing model.

**EvoMatter solves both by splitting the problem into two decoupled self-improving agent swarms.**

---

## How It Works

Built on [Humanize (`hmz`)](https://github.com/humanfia/humanize) with an immutable, SHA-256-locked verifier, EvoMatter cleanly separates **compute engineering** from **scientific discovery**:

- **Foundation Layer — Swarm A (Cross-Chip Engine Optimization)**  
  Profiles end-to-end bottlenecks, writes fused native kernels (CUDA, Ascend C, MUSA), verifies numerical parity and energy conservation in a clean-room sandbox, and publishes reusable, weight-agnostic engines.
- **Protagonist Layer — Swarm B (Autonomous Materials Discovery)**  
  Never touches kernel code. It hot-swaps fine-tuned weights into Swarm A's verified engines with **zero recompilation**, runs closed-loop MD experiments, diagnoses physical failures, selectively pulls missing DFT frames, and iterates until every physics check passes.

```mermaid
flowchart TB
    Goal(["Scientific Goal"]) --> B1["Swarm B · Materials Scientist"]

    subgraph SB["Protagonist Layer · Swarm B (Zero Kernel Edits)"]
        direction LR
        B1 --> B2["Sub-Second Fine-Tuning"]
        B2 --> B3["Run Real MD"]
        B3 --> B4{"All 4 Physics Gates Pass?"}
        B4 -- "No · Diagnose & Fetch Real DFT" --> B2
        B4 -- "Yes · Auto-Early-Stop" --> B5(["Verified Discovery & Skill"])
    end

    B3 -. "Need Faster Chip Support" .-> A1

    subgraph SA["Foundation Layer · Swarm A (Cross-Chip Compute)"]
        direction LR
        A1["Whole-Engine Diagnosis"] --> A2["Native Kernel Synthesis"]
        A2 --> A3["Immutable SHA-256 Verifier"]
        A3 --> A4["Decoupled Engine Registry"]
    end

    A4 == "Hot-Swap Weights (0 Recompiles)" ==> B2
```

---

## Flagship Results: Closed-Loop Materials Discovery (Swarm B)

Instead of cherry-picking static benchmarks, Swarm B starts from real **zero-shot failures** on 100% real DFT datasets (zero synthetic labels, zero test leakage) and iterates autonomously until every accuracy and physics gate turns green:

| Scenario (Real DFT Data) | Starting Point (Zero-Shot) | Autonomous Recovery | Converged Result (All 4/4 Gates Pass) | Fine-Tune Speed |
|---|---|---|---|---|
| **Solid-State Battery Electrolytes**<br>Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂ (Zenodo PBEsol) | **3/4 Failed** — Force error 153.2 meV/Å; inverted halide conductivity ranking | Caught high uncertainty on unseen Li₅PS₄Cl₂; fetched only **6.1%** (366 frames) of the DFT pool | **Iter 2 · All Green** — Force error **65.5 meV/Å**, correct halide ranking restored, R² = 0.997 | **0.54 s** on RTX PRO 6000 (0 recompiles) |
| **Liquid Water Hydrogen Bonds**<br>512 H₂O / 1,536 atoms @ 300 K (unseen H) | **4/4 Failed** — Force error 466.9 meV/Å; 19% of water molecules broke apart | Iteratively sampled high-uncertainty frames across 4 rounds until MD trajectories stabilized | **Iter 4 · All Green** — Force error **42.9 meV/Å** (10.9× drop), **100% intact H₂O**, textbook oxygen RDF | **2.80 s** for 12k steps (0 recompiles) |

Beyond these two closed-loop campaigns, Swarm B now runs on a **local Humanize (`hmz 0.4.5`) control plane** dispatching stateless native workers over SSH / Colab-CLI to heterogeneous remote silicon (**zero `hmz` installed on GPUs/NPUs**), verified end-to-end across **9/9 live real-silicon campaigns** (`evomatter sb run-hmz --journal ... --resume`):

| Local `hmz 0.4.5` Campaign (Real Silicon) | Compute Plane | Autonomous Recovery Path | Verified Outcome |
|---|---|---|---|
| **Cross-Chip Liquid Water** (`H2O-PBE0TS`, 1,536 atoms) | Ascend 910B4 ↔ NVIDIA L4 | Ascend R1 (3/8 FAIL) → L4 3-iter QBC → dual-member `.npz` 0-recompile hot-swap → Ascend R2 | **8/8 ALL GREEN** (`F=44.35`, `100%` H₂O, live Ascend `σ_F=18.34`, `R=1.00`) |
| **Cross-Chip 3-Stoich Battery** (`Li5/Li6/Li7`) | Ascend 910B4 ↔ NVIDIA L4 | Ascend R1 (3/6 FAIL, `F=155.9`) → L4 2-iter QBC → dual-member `.npz` hot-swap → Ascend R2 | **6/6 ALL GREEN** (`F=66.13`, `E_sh=2.32`, live Ascend `σ_F=14.06`, `R=1.00`) |
| **Cross-Chip Liquid Alloy** (`Ag50Pd50`, `A08.tar.gz`) | Ascend 910B4 ↔ NVIDIA L4 | Ascend R1 (3/5) → L4 QBC (`0.45 s`) → Ascend R2→R3 Outer `EXTEND_MD_HORIZON` (`24→48 ps`) | **5/5 ALL GREEN** (`F=18.85`, live Ascend `σ_F=12.75`, `MSD=16.68 Å²`, `R=1.00`) |
| **Full 9-Gate Battery Option-C Dual-Loop** | NVIDIA L4 (`sm_89` 0-spill) | R1 (4/9) → Cal Iter 1–2 (8/9, `1.35 s` FT) → Outer `EXTEND_MD_HORIZON` (`500→937.5 ps`, 0 retraining) | **9/9 ALL GREEN** (`F=63.83`, halide `1.46×`, `R²=0.964`, `β₃₀₀=0.777`, `R=0.996`) |
| **Zero-Retraining Outer-Loop Trifecta + Tournament** | Ascend 910B4 + NVIDIA L4 | `REDUCE_TIMESTEP` (H₂O `2.0→1.0 fs`), `LOWER_TEMPERATURE` (`Li3InCl6 1650→1350 K`), `EXTEND_MD_HORIZON` + 3-Branch Ascend Tournament | **All PASS (`0` wasted retraining)** via deterministic `protocol_state.json` |

Swarm B also ran **293.5 ns of verified real-silicon MD** across **11 material classes**, **2 solid-solid battery interfaces**, and **22 chemical elements**, distilling **15 reusable scientific skills** + **4 contract-linted Swarm B operational skills**.  
→ See every wave, material family, and ablation table in **[Campaign Chronicle](docs/CAMPAIGN_CHRONICLE.md)**.

---

## Cross-Chip Compute Foundation (Swarm A)

All speedups below are measured on real hardware with strict pure-FP32 accuracy and NVE energy conservation verified:

| Accelerator | Native Engine | Inference & MD Speedup | Training Speedup | Verification Highlights |
|---|---|---|---|---|
| **NVIDIA RTX PRO 6000** (Blackwell, CUDA 13) | Standalone CUDA (`v13`, `v14_batch_md`, `v22_train`) | Up to **264×** single-replica · **12,215 ns/day** batched MD (**10,278×** vs LAMMPS) | **99–149×** native training · **0.81 s** for 5,000 fine-tuning steps | Zero register spill; exact energy-force consistency |
| **Huawei Ascend 910C** (CANN 9.2) | Native Ascend C (`v8_AscendC`) | **913 → 2** kernel launches (**28.7×** PyTorch / **98.8×** LAMMPS) | **5.3×** fused training (`2.4e-7` parity) | 99.6–100.6% speedup retained after fine-tuning |
| **Huawei Ascend 910B4** (CANN 9.0) | Pure `libascendcl.so` (zero `torch_npu`) | **16/16 chemistries** verified (0.87–1.60 ms/step, 21 elements) | 19.3 µs/step fused Adam (`1.7e-8` vs FP64) | 14 independent 1,000-step NVE trajectories passed |
| **Moore Threads S5000** (MUSA) | Native MUSA C++ (origin knowledge seed) | **32.7×** inference (official cloud score: **141.5×** total) | **612.1×** training (official cloud benchmark) | Seeded 20 cross-chip optimization & pitfall rules |

---

## Quickstart (30 Seconds)

Run locally on any machine (Windows / Linux / macOS) with Node.js 18+ and Python 3.11+ — no GPU required to inspect the live interactive demo, compressed 3D trajectories, and full audit suite:

```powershell
# 1. Start the interactive 5-page 3D Web Studio (http://127.0.0.1:8787)
node web/server.mjs

# 2. Verify all 40 unit tests, SHA-256 judge lock, skill-tool contracts, and metrics manifest
pytest -v
python -m evomatter audit --repo .
python -m evomatter sb lint-skills --repo .

# 3. Print the executive summary from verified hardware receipts
python -m evomatter demo
```

---

## Repository Structure

```text
evomatter/
├── src/evomatter/       # Core orchestration runtime, Option-C Swarm B driver, SHA-256 judge & registry
├── workflows/           # 10 Humanize (hmz) workflows for Swarm A, Swarm B & meta-evolution
├── launcher/            # Sandboxed build/eval staging and exclusive multi-chip scheduler
├── engines/             # Production native kernels for NVIDIA CUDA, Ascend C & shared Python oracle
├── scripts/             # Flagship closed-loop runners, stateless remote GPU/NPU workers & manifest builder
├── web/                 # Zero-dependency ES-module 3D Web Studio and 39-check live integrity auditor
├── evidence/            # Verified hardware JSON receipts, metrics manifest & gzipped 3D trajectories
├── science/ & skills/   # MD physics metrics, dataset loaders & 23 modular agent skills
├── docs/                # Architecture whitepaper, Wave 0–11 chronicle & 4K diagrams
└── tests/               # 40 automated pytest tests covering judges, real hmz 0.4.5 flows, triage & CLI
```

---

## Deep-Dive Documentation

- **[Architecture Specification](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)** — Decoupled Dual-Swarm design, whole-engine diagnosis vs. single-op slicing, and anti-hack verification.
- **[Campaign Chronicle](docs/CAMPAIGN_CHRONICLE.md)** — Complete tables for all 11 discovery waves, 293.5 ns MD breakdown, CUDA `v9 → v22`, and Ascend `6 → 16` chemistries.
- **[Weekly Engineering Log](PROGRESS.md)** — Milestone timeline, hardware debugging notes, and repository cleanup record.

---

## License & Acknowledgments

EvoMatter builds on and gratefully acknowledges [Humanize (`hmz`)](https://github.com/humanfia/humanize) (Apache-2.0), [NVlabs/kda](https://github.com/NVlabs/kda) (Apache-2.0), [RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra) (MIT), [EvoScientist](https://github.com/EvoScientist/EvoScientist) (Apache-2.0), the [Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499) PBEsol dataset (CC-BY-4.0), and DeepModeling's `H2O-PBE0TS-MD` water dataset. Full attribution and BibTeX citations are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Original EvoMatter code, kernels, and documentation are licensed under **[MIT + NO CLAUDE (MITNC-1.0)](LICENSE)**.
