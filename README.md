<div align="center">

# EvoMatter

**Decoupled Dual-Swarm Recursive Self-Improvement (RSI) for Autonomous Materials Discovery on a Cross-Silicon Compute Foundation**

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

> **Science, evolving itself — powered by a self-evolving cross-silicon compute foundation.**  
> **Swarm A** builds weight-agnostic, 10–10,000× faster MLIP engines across heterogeneous accelerators.  
> Standing above that foundation with zero recompiles, **Swarm B (Protagonist)** runs closed-loop `Hypothesis → Fast FT → MD Verification → Failure Diagnosis → Multi-Round Convergence` under immutable physics gates.

![EvoMatter Layered Dual-RSI Architecture](docs/assets/EvoMatter-en-16x9.png)

---

## 1. Core Thesis: Decoupled Dual-Swarm RSI on Humanize (`hmz`)

Universal MLIPs (e.g., 118-element DPA4C) face a dual bottleneck on domestic NPUs/GPUs and flagship GPUs alike.
Stock PyTorch emits hundreds of tiny kernels per step (`20–73 ms/step`), starving low-temperature MD (`250–300 K`) of statistical convergence.
Meanwhile, existing AI Scientist loops invoke static slow simulators without physical anti-hallucination verification.

EvoMatter decouples two Recursive Self-Improvement (RSI) swarms vertically on **Humanize2 (`hmz-core`, `9/9` verified flows)** across `DecoupledEngineRegistry` and a SHA-256-locked read-only judge (`src/evomatter/judge/`):

- **Foundational Layer · Swarm A (Whole-Engine Cross-Silicon RSI)**: Diagnoses D1–D5 bottlenecks, builds native kernels in isolated KDA `tightened()` cells, verifies 6 anti-hack gates + 5-stage holdouts + NVE drift, and promotes atomic OCI layers into the registry (`102` QD elites).
- **Protagonist Layer · Swarm B (Autonomous Discovery RSI)**: Never edits kernel code (`read_only("./engines")`). Resolves verified engines (`R ≈ 1.00`, `0` recompiles) for closed-loop FT⇄MD convergence and emits async `ComputeDemandSignal`s on low-SOL bottlenecks.
- **Level-3 Meta-Evolution (`meta_evolution`)**: Tunes search weights and QD quotas with mandatory **AUTO-ROLLBACK** on regression, strictly barred from modifying `src/evomatter/judge/`.

```text
Science Goal ─▶ Swarm B (`swarm_b_science_discovery`) queries `DecoupledEngineRegistry` (0 recompiles, R ≈ 1.00)
  ├─ High-SOL Engine Hit ─▶ Hypothesis ─▶ Sub-Second FT (CUDA v22) ─▶ Batched MD (v14/Ascend v8) ─▶ Physics Rubric
  │     └─ Any Gate Fails ─▶ Failure Diagnosis & QBC Frame Retrieval ─▶ Next Iteration until 4/4 ALL GREEN ─▶ AutoSkill
  └─ Low-SOL Bottleneck  ─▶ ComputeDemandSignal ─▶ ROI Gate ─▶ Swarm A Whole-Engine RSI ─▶ Immutable Judge ─▶ Atomic OCI Release
```

---

## 2. Protagonist Spotlight: Swarm B Dual-Domain Iterative FT ⇄ MD Convergence

Both end-to-end closed-loop scenarios run on **`100%` real DFT datasets** with **0 synthetic labels, 0 test leakage, 0 kernel recompiles (`R ≈ 1.00`)**, and autonomous early-stopping strictly upon **`4/4 ALL GREEN`** verification:

| Domain & Real DFT Dataset | `Iter 0` (Zero-Shot Failure) | Autonomous Diagnosis & Active Loop | Final Converged Iteration (`4/4 ALL GREEN`) | Speed, Retention & Distilled Skill |
|---|---|---|---|---|
| **Solid-State Battery Electrolytes** (`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`, `28,100`-frame Zenodo 18902499 PBEsol) | **`1/4 GREEN` (3 HARD FAILS)** · `F-RMSE = 153.2 meV/Å`, `E = 16.21 meV/at`, inverted halide order (`Li₅ 550 < Li₇ 822 mS/cm`), caged `300 K β = 0.544` | `Iter 1` (`96` `Li₆` seed) exposed unseen `Li₅PS₄Cl₂` extrapolation (`87.8 meV/Å`) & committee `σ_F(MD) = 24.43 ≥ 18.0` → QBC retrieved only **`366` frames (`6.1%` of 6k pool)** | **`Iter 2` AUTO-EARLY-STOP**: **`F-RMSE = 65.5 meV/Å`**, `E(sh) = 2.46 meV/at`, `σ_F(MD) = 12.11`, halide order cured (`Li₅ 702 > Li₇ 636 mS/cm`), `R² = 0.9967`, `300 K β = 0.806`, `NVE < 1e-6` | `CUDA v22` **`0.540 s` FT** · `19.47 ns` MD · `R = 0.9992` · [AutoSkill #14](skills/science-iterative-md-convergence/SKILL.md) ([receipt](evidence/swarm_b_iterative_md_convergence_battery.json)) |
| **Covalent Liquid Water** (`DeepModeling H2O-PBE0TS-MD`, `512` H₂O / `1,536` atoms @ `300 K`, unseen Element #22 `H Z=1`) | **`0/4 GREEN` (CATASTROPHIC)** · `F-RMSE = 466.9 meV/Å`, only **`81.25%` intact H₂O** (`O–H` breaks), collapsed `g_OO` (`r₁ = 2.425 Å`), glassy `D = 0.084e-5` | `Iter 1 → 3` Bootstrap QBC (`12 → 60 → 132` frames) drove `F-RMSE` down to `52.2 meV/Å` & restored `100%` intact H₂O; `W4` caught `σ_F(MD) = 37.29 ≥ 32.0` → triggered `Iter 4` | **`Iter 4` AUTO-EARLY-STOP**: **`F-RMSE = 42.9 meV/Å` (`10.9×` drop)**, `E(sh) = 0.375 meV/at`, **`100.0%` intact H₂O** (`d_OH = 0.981 Å`), textbook PRL-2018 `g_OO(r)` (`r₁ = 2.725 Å, g₁ = 3.021`), `σ_F(MD) = 15.94`, `NVE = 5.96e-6` | `CUDA v22` **`2.799 s` FT** (`12k` steps) · `R = 1.0111` · `0` recompiles · [AutoSkill #15](skills/science-liquid-water-hbond-md/SKILL.md) ([receipt](evidence/swarm_b_iterative_md_convergence_water.json)) |

- **Live End-to-End `evomatter run-swarms` (`53.95 s`, `3/3` stages `exit_code = 0`)**:
  Runs Swarm A `v13/v14` + `v22` + Swarm B live `Iter 0 → Iter 2` micro-loop (`153.2 → 84.6 → 64.1 meV/Å`, `ALL GREEN`) + 3-class zero-shot screening + anti-hallucination trap on `hmz-core` ([hmz receipt](evidence/hmz_live_dual_swarm_nvidia_pro6000.json), [trace](evidence/e2e_dual_swarm_demo_trace_pro6000.json)).

---

## 3. Cross-Silicon Foundation: Swarm A Whole-Engine RSI

Swarm A replaces single-operator LLM-serving kernel slicing with **5 MLIP-native Humanize flows** built for cross-layer `D1–D5` fusion, analytic second-order forces, and atomic clean-room certification:

- `swarm_a_whole_engine_diagnosis` (`profile → scan → freeze`): End-to-end `D1–D5` SOL, Roofline, and flamegraph diagnosis.
- `swarm_a_flame_chase` & `swarm_a_ralph_loop`: Isolated-cell native kernel synthesis (`tightened()` fence, exclusive chip broker).
- `swarm_a_cleanroom_release` (`intake → certify → promote`): RSIBench-Infra OCI whitebox clean-room build + 6-Gate/5-Stage/NVE/`R≈1.00` certification into `DecoupledEngineRegistry`.
- `swarm_a_daily_meeting`: Cross-model review (`engineer != reviewer`) and SOL priority sync.

*(Paired with Swarm B's `swarm_b_science_discovery` & `swarm_b_autoskill_distill`, plus `dual_swarm_root` & `meta_evolution` = `9/9` verified flows in [workflows/hmz.toml](workflows/hmz.toml).)*

| Accelerator Silicon | Production Engine Stack | Inference / Batched MD Peak | Training Peak (Pure FP32 / Native) | Verification & Physics Receipt |
|---|---|---|---|---|
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB, CUDA 13.0) | `CUDA v13`, `v14_batch_md`, `v22_train` (standalone, `0B` spill, `allow_tf32=False`) | **`v13`**: `0.0304 ms` (`197.7×`), `16,385` at `0.2951 ms` (`264.3×`), NVE `2,044×` LAMMPS · **`v14_batch_md` (`R=32`)**: **`12,214.6 ns/day` (`10,278×` LAMMPS)** | **`v22`** (`14` native CUDA kernels): **`149.28×`** (`B=8`), **`140.61×`** (`A08`), **`99.48×`** (`B=32`), **`0.809 s` 5k PBEsol FT** (`118.9×` vs `v0`) | `7/7` scales + `R=1..32` PASS, `dw_e0e1=0.0`, `conv=1.000000` ([v13](evidence/swarm_a_nvidia_v13_scale.json), [v14](evidence/swarm_a_nvidia_v14_batch_md.json), [v22](evidence/swarm_a_nvidia_v22_train.json)) |
| **Huawei Ascend 910C** (`Ascend910_9382`, CANN 9.2.0) | Native Ascend C `v8_AscendC` (`2` UB-resident kernels) + `adam_fused17` | **`913 → 2` launches (`456.5×`)** · `A08-S`: `0.736 ms` (`28.71×` / `98.8×` LAMMPS) · `Li416`: `1.085 ms` (`18.97×`) | `v6_train`: **`5.29×`** (`A08 B=16`, `2.38e-7` 5-step parity) | `6/6` scales PASS, NVE `1.31e-5`, **`R = 0.9960–1.0058`** (`0` recompiles), 4-arm ablation **`6.06×`** ([v8](evidence/swarm_a_ascend_v8_ascendc.json), [ablation](evidence/dual_rsi_4arm_arch_ablation_ascend.json)) |
| **Huawei Ascend 910B4** (`dav-2201`, CANN 9.0.0) | Pure `libascendcl.so` `v8_AscendC` + `adam_fused17` (zero `torch_npu`) | **`16/16` chemistries PASS** (`0.87–1.60 ms`, `10` classes + `2` solid-solid interfaces, `21` elements, `0` recompiles) | Pure-ACL `adam_fused17`: `19.3 µs/step` (`1.70e-8` vs FP64) | **`14×` 1,000-step pure-ACL NVE PASS** (`4.96e-9..7.91e-4 eV/at/ps`, `dw=0.0`) ([16chem](evidence/ascend_910b4_v8_16chem_21elem.json)) |
| **Moore Threads MTT S5000** (`MUSA`) | Native MUSA C++ `.mu`/`.mubin` (origin KB seed `v19` / Attempt `#174184`) | **`141.4925×` total** (`I = 32.71×`, `app = 95.30`) | `T = 612.12×` official cloud benchmark | Distilled `14` `OPT-*` & `6` `KILL-*` cross-chip KB rules ([replay](evidence/replay_s5000.json)) |

---

## 4. Universal Generalization Atlas (`293.53 ns` Verified Real MD)

On the same zero-recompile foundation, Swarm B ran **`293.53 ns`** of verified real-silicon MD (`273.38 ns` Waves 0–11 + `20.15 ns` Convergence Loops).
The atlas spans **`11` material classes + `2` solid-solid interfaces**, **`22` elements**, **`4×` Physics Rubric self-corrections**, **`15` Science AutoSkills**, **`49` KB rules**, **`102` QD elites**, and **`61` observations (`12` kill lessons)**:

| Emergent Discovery Pillar | Verified Quantitative Highlights (100% Real-Silicon MD) |
|---|---|
| **Four-Framework Barrier Ladder** | Zero-shot ordering across all battery anions: Soft Sulfides (`0.130–0.145 eV`) `<` Halides (`0.210–0.469 eV`) `<` Oxides (`0.181–0.249 eV`) `<` Antiperovskite `Li₃OCl` (`0.571 eV`, `T_m < 900 K`). |
| **Beyond-Li `Na⁺` & `2×2` Laws** | Universal `2×2` Ion×Anion law (`Na₃Zr₂Si₂PO₁₂` `0.181 eV`, `Na₂.₅PS₃.₅Cl₀.₅` `>3,620×` activation / `0.145 eV` & first `300 K` diffusive `Na⁺` MD `36.2 mS/cm, β=0.875`) + `2×2` `hcp` (1D) → `ccp` (3D) halide polymorph law + monotonic `Sc < In < Y` periodic trend. |
| **Autonomous Search & Active Learning** | 3-round GP-UCB co-doping (`12/25` pts = `52%` saved, `<1%` err → `Li₅PS₄Cl₂ 1,874.5 mS/cm`); QBC Active Learning (`50%` DFT beats `100%` random = `2×` DFT savings); `300 K` `+2%` tensile strain volcano (`+89.8%`); `275 K` diffusive onset (`β=0.764`). |
| **`4×` Physics Rubric Self-Corrections** | Independent grader caught & forced autonomous recovery on: `LLZO` short-horizon (`SCI-KILL-005`), `Li₃OCl` melting (`SCI-KILL-006`), `LGPS\|ccp-Li₃YBr₆` 6-elem interface (`≤480 K`, `51.1%` Li⁺ crossing, `SCI-KILL-007`), and `LiCoO₂\|ccp-Li₃InCl₆` cathode (`≤450 K`, `SCI-KILL-009`). |

> **Full Wave 0–11, CUDA `v9→v22`, and Ascend 910B4 `6→16` tables**: Read **[docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md)** (zero verified metrics omitted).

---

## 5. Clean Repository Map & 3-Command Quickstart

### 3-Command Quickstart

```powershell
# 1. Launch the zero-install 5-page 3D Web Studio (http://127.0.0.1:8787 · 37/37 live audits + 5-Act Guided Demo)
node web/server.mjs

# 2. Rebuild the Single-Source Metrics Manifest & run 19/19 pytest + SHA-256 judge audit
python scripts/build_metrics_manifest.py
pytest -v
python -m evomatter audit --repo .

# 3. Print the turnkey Dual-Swarm executive scorecard from verified silicon evidence
python -m evomatter demo
```

*(If running inside the repo virtual environment on Windows, invoke `.venv\Scripts\python.exe` or `uv run --python 3.13 ...`.)*

### Clean-Core Repository Map

```text
evomatter/
├── README.md / README.zh-CN.md          # 2-minute judge-ready EN & ZH overviews
├── PROGRESS.md                          # Weekly milestones, hardware blocker log & refactor ledger
├── LICENSE / THIRD_PARTY_NOTICES.md     # MITNC-1.0 license & upstream attributions / BibTeX
├── pyproject.toml                       # Package exposing `evomatter` & `accel-run` CLIs
├── src/evomatter/                       # Core runtime, SHA-256 locked `judge/`, `delivery/`, `registry/`, `memory/`, `meta/`
├── launcher/                            # KDA `tightened()` fence, isolated cell staging & multi-chip broker
├── workflows/                           # 9 verified Humanize (`hmz`) flows (`workflows/hmz.toml`)
│   ├── swarm_a_{whole_engine_diagnosis, flame_chase, ralph_loop, cleanroom_release, daily_meeting}/
│   ├── swarm_b_{science_discovery, autoskill_distill}/
│   └── dual_swarm_root/ & meta_evolution/
├── engines/                             # Standalone production silicon kernels (legacy v9..v21 preserved in Git history)
│   ├── nvidia_cuda/                     # `infer_common.py`, `train_common.py`, `dpa4c_{v13_cuda,v14_batch_md,v22_train}*`
│   ├── ascend_cann/                     # `dpa4c_v8_ascendc.asc`, `adam_fused17_ascendc.asc`, `dpa4c_v8_bench.py`
│   └── common/                          # Shared 118-element DPA4C oracle & pure-Python MD utilities
├── scripts/                             # Flagship convergence/E2E runners, `build_metrics_manifest.py`, `run_ascend_910b4_suite.py`
│   └── campaigns/                       # Historical Wave 1–11 PRO 6000 campaign runners + index
├── evidence/                            # Verified silicon JSON receipts, `manifest_metrics.json`, 38 gzipped `traj_*.json.gz`
├── web/                                 # Zero-build ES-module 5-page 3D Studio (`server.mjs`, `audit.mjs`, `research_plan.mjs`, `app.js`, `js/*.js`)
├── science/ / tasks/ / skills/ / knowledge/  # MD metrics, frozen contracts, 19 modular skills (15 Science AutoSkills), 49 KB, 61 obs
├── docs/                                # `DUAL_RSI_ARCHITECTURE_SPEC.md`, `CAMPAIGN_CHRONICLE.md`, 4K diagrams
└── tests/                               # Automated pytest suite verifying judges, OCI layers, flows, manifest & `evomatter demo`
```

### Documentation Index

- **[docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md)** — Full Wave 0–11 scientific ledger, CUDA `v9→v22` progression, and Ascend 910B4 `6→16` chemistry verification tables.
- **[docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)** — Formal Dual-RSI specification, Whole-Engine Diagnosis & Clean-Room Release rationale, and decoupling proof.
- **[PROGRESS.md](PROGRESS.md)** — Weekly engineering log, domestic-chip hardware pitfall & Kill Ledger solutions, and Tier A+B+C refactor summary.

---

## 6. License & Open-Source Attribution

EvoMatter builds upon and gratefully acknowledges the following open-source projects, benchmarks, and public datasets (all adapted patterns are clean-room re-implemented for DPA4C & multi-chip accelerators and retain upstream attributions):

- **[Humanize (`hmz`)](https://github.com/humanfia/humanize)** (*Apache-2.0*, Copyright 2026 Zijian Zhang / Humanfia; Liu et al., `arXiv:2610.08900`) — Flowverse runtime API (`hmz>=0.4.5`) & `Outworlder` `Face` protocol.
- **[NVlabs/kda](https://github.com/NVlabs/kda)** (*Apache-2.0*, Copyright 2026 NVIDIA CORPORATION & AFFILIATES) — isolated cell staging, `tightened()` fence, and 5-stage judge + graph rebind patterns.
- **[GenSI-THUAIR/RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)** (*MIT*, Wu et al., 2026) — atomic OCI whitebox layers, SOL Roofline scoring, and dual-track GRM rubric.
- **[EvoScientist/EvoScientist](https://github.com/EvoScientist/EvoScientist)** (*Apache-2.0*, Lyu, Zhang et al., `arXiv:2603.08127`) — observation graph, AutoSkills distillation, and physics rubric grading.
- **[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499)** (*CC-BY-4.0*, A. Poletayev, 2026) — PBEsol argyrodite DFT dataset (fetched via `science/datasets/prepare_li6ps5cl.py`).
- **DeepModeling `H2O-PBE0TS-MD`** (Ko et al., *PRL* 2018) — PBE0+TS liquid water DFT reference trajectories.
- **DeePMD-kit / DPA literature** (Wang et al., *Comput. Phys. Comm.* 2018) — cited for DPA4C formulation (`deepmd-kit` LGPL-3.0 code is not vendored or linked).

Full license texts, modification notices, and BibTeX citations live in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.  
Original EvoMatter code, kernels, workflows, and docs use **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).
