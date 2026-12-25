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
     - **Swarm A Multi-Replica Batched MD (`CUDA v14_batch_md`)**: Stacks `R = 1..32` independent replicas into a single `N_tot = R * nat` super-batch with zero-leakage `grid=(nat, R)` MIC neighbor lists (`6.08e-6 eV/Å` cross-replica isolation, `dw_e0e1 == 0.0`, 8-rep NVE drift `8.97e-6 eV/atom/ps`), on-GPU Zero-COM projection (`2.59e-6 Å` over 2,000 steps), heterogeneous per-replica `T[r]`, and 10-step fused CUDAGraph (`1` capture across `170` rebuilds), scaling `Li₅PS₄Cl₂` (`R=32`, `13,312` atoms, `APB=8`) to a **NEW ALL-TIME RECORD `12,214.6 ns/day` (`12.21 µs/day`!) = `10,278×` vs LAMMPS** (SHATTERED `10,000×` LAMMPS! [swarm_b_pro6000_wave10_latp_interface_200ns.json](evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json), [swarm_a_nvidia_v14_batch_md.json](evidence/swarm_a_nvidia_v14_batch_md.json)).
     - **Swarm A Training (`v0 → v12 → v18.1 → v19 → v20 → v21 → v22_4lane_robwd_lowsmem_edge`)**: Eliminating EVERY cuBLAS SGEMM, TorchInductor/Triton op, PyTorch autograd node, `cudaMemsetAsync`, cold-start JIT stall, and Python host-loop copy via 128-CTA parallel transpose+zeroing (`< 3 µs`), Blackwell **`128 MiB` L2 RBF cache**, **`k_ro_bwd_adj_v22_4lane`** (`5.0 KiB` SMEM, `4×` occupancy), **`k_ro_fwd_adj_v21_4lane`**, **`k_pair_film_bwd_v21_768`**, and **`k_edge_bwd_v22_lowsmem_pf`** (**100% pure IEEE FP32, `allow_tf32=False`, `0B` register spills via `ptxas -v`, 200-step `conv_ratio = 0.999988–1.000000`**): `A08 (B=16)` **`0.1312 ms` (`140.61×` vs `v0`!)**, `Li₆PS₅Cl (B=8)` **`0.1598 ms` (`149.28×` vs `v0`!)**, `Li₆PS₅Cl (B=32)` **`0.2668 ms` (`99.48×` vs `v0`!)** — and **SUB-0.81 SECOND REAL 5,000-STEP ZENODO 18902499 PBESOL FINE-TUNING: `0.809 s` TOTAL (`0.0165 s` setup + `0.793 s` steady = `84.9×` vs `v12` / `118.9×` vs `v0`!)** ([swarm_a_nvidia_v22_train.json](evidence/swarm_a_nvidia_v22_train.json), [swarm_a_nvidia_v21_train.json](evidence/swarm_a_nvidia_v21_train.json)).
     - **Swarm B Protagonist Core — Dual-Domain Closed-Loop Iterative Fine-Tuning ⇄ MD Convergence (`2/2` ALL 4/4 GREEN Auto-Early-Stop · `100%` Real DFT · `0` Synthetic Labels · `0` Test Leakage · `0` Recompiles!)**:
       - **Scenario #1 — Solid-State Battery Electrolytes (`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`, 28,100-frame Zenodo 18902499 PBEsol Real DFT Pool)** ([swarm_b_iterative_md_convergence_battery.json](evidence/swarm_b_iterative_md_convergence_battery.json)):
         - `Iter 0` (Zero-Shot Pretrained): **`1/4 GREEN` (3 HARD FAILS)** — `F-RMSE = 153.16 meV/Å` (`Li₇PS₆ = 169.3`), `E-RMSE = 16.208 meV/at`, unbounded prior, **inverted halide physics** (`σ(Li₅) = 550.2 < σ(Li₇) = 822.3 mS/cm`, `D_Li5/D_Li7 = 0.84×`), and caged `300 K β = 0.544 < 0.75 (SCI-KILL-001)`.
         - `Iter 1` (Scoped 96-frame `Li₆PS₅Cl`-only seed · `CUDA v22` `0.301 s` / `0.302 s`): **`1/4 GREEN`** — exposes unseen `Li₅PS₄Cl₂` extrapolation (`F = 87.83 meV/Å`) and **Bootstrap Deep-Ensemble Committee on-trajectory `σ_F(MD) = 19.35 meV/Å` (`Li₅PS₄Cl₂ = 24.43 >= 18.0`)**!
         - `Iter 2` (MD-Feedback Unsupervised QBC Retrieval `+111 Li5 / +63 Li6 / +96 Li7 = 366` total frames — **just `6.1%` of the 6,000-frame pool!** · `CUDA v22` `0.540 s` · `R = 0.9992`, `0` recompiles): **`4/4 ALL GREEN → AUTO-EARLY-STOP!`** (`F-RMSE = 65.51 meV/Å`, `E-RMSE(sh) = 2.463 meV/at`, `σ_F(MD) = 12.11 < 14.0`, `NVE < 1e-6`, `FW < 0.80 Å²`, halide enhancement cured `Li₅ 702.3 > Li₇ 636.0 mS/cm`, `R² = 0.9967`, `300 K β = 0.806`, `19.47 ns` live MD) → distilled **AutoSkill #14 (`skills/science-iterative-md-convergence/SKILL.md`)**!
       - **Scenario #2 — Cross-Domain Covalent Liquid Water (`Official DeepModeling H2O-PBE0TS-MD`, `512` H₂O / `1,536` atoms @ `300 K`, `dt = 0.5 fs`, Unseen Element #22 `H Z=1`, `0` Recompiles!)** ([swarm_b_iterative_md_convergence_water.json](evidence/swarm_b_iterative_md_convergence_water.json)):
         - `Iter 0` (Zero-Shot Pretrained): **`0/4 GREEN` (CATASTROPHIC ZERO-SHOT FAILURE)** — `F-RMSE = 466.88 meV/Å`, `E-RMSE(sh) = 2.444 meV/at`, **only `81.25%` intact H₂O** (`O–H` dissociation!), collapsed H-bond `g_OO(r)` (`r₁ = 2.425 Å`), glassy `D_H2O = 0.084 × 10⁻⁵ cm²/s`.
         - `Iter 1 → Iter 3` (Bootstrap Committee QBC retrieval `12 → 60 → 132` frames, `CUDA v22` `0.26–1.86 s`): `F-RMSE` drops `107.29 → 85.43 → 52.23 meV/Å`, `100.0%` intact H₂O restored, `W4` catches remaining `σ_F(MD) = 37.29 >= 32.0 meV/Å`.
         - `Iter 4` (`240/240` real PBE0+TS DFT frames, `12k` `CUDA v22` steps in `2.799 s`, `R = 1.0111`, `0` recompiles): **`4/4 ALL GREEN → AUTO-EARLY-STOP!`** (**`F-RMSE = 42.85 meV/Å`** [`10.9×` drop!], **`E-RMSE(sh) = 0.375 meV/at`**, **`0.0%` broken O–H / `100.0%` intact H₂O** [`d_OH = 0.981 Å`], **textbook PRL-2018 PBE0+TS `g_OO(r)` [`r₁ = 2.725 Å, g₁ = 3.021, r_min = 3.325 Å`]**, `NVE = 5.96e-6 eV/at/ps`, `σ_F(MD) = 15.94 meV/Å`) → distilled **AutoSkill #15 (`skills/science-liquid-water-hbond-md/SKILL.md`)**!
       - **Live End-to-End `evomatter run-swarms` (`53.95 s`, `3/3` stages `exit_code=0`, `15` Science AutoSkills)**: Runs Swarm A `v13/v14` + Swarm A `v22` + Swarm B **live Iter 0→Iter 2 FT⇄MD Convergence micro-loop** (`153.2 → 84.6 → 64.1 meV/Å`, `NVE = 7.5e-7`, `ALL GREEN`) + 3-Class Zero-Shot Screening + Anti-Hallucination Trap ([hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json), [e2e_dual_swarm_demo_trace_pro6000.json](evidence/e2e_dual_swarm_demo_trace_pro6000.json))!
     - **Swarm B Universal Foundation Zero-Shot Generalization Atlas (`293.53 ns` Cumulative Verified Real MD across `11` Material Classes + `2` Solid-Solid Battery Interfaces · `22` Elements · `4×` Rubric Self-Correction · `15` Science AutoSkills · `0` Recompiles)**:
       - **Wave 11 — Full-Cell 21-Element Atlas (`53.82 ns` → `273.38 ns` Zero-Shot Atlas; `293.53 ns` Total!)**: Class #10 `ccp-Li₃InCl₆` (`In Z=49`, `Eₐ=0.296 eV`) & `ccp-Li₃ScCl₆` (`Sc Z=21`, `Eₐ=0.469 eV`) monotonic `Sc < In < Y` periodic law (`6/6 PASS`), All-Solid-State Cathode Interface `LiCoO₂|ccp-Li₃InCl₆` (`Co Z=27 = 21st` elem, **Self-Correction #4 `SCI-KILL-009` `<=450 K`**), and live `0.773 s` `v21` 5k FT + `32.64 ns` `300 K` Strain Volcano peaking at **`+2%` tensile strain (`178.1 mS/cm = +89.8%`)** ([swarm_b_pro6000_wave11_fullcell_21elem_strain.json](evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json))!
       - **Wave 10 GRAND FINALE — SHATTERED `200 ns` (`72.46 ns` → `219.55 ns` Cumulative!) & `10,000×` LAMMPS (`12,215 ns/day = 10,278×` LAMMPS!): Class #9 Commercial LATP, First 6-Element Solid-Solid Interface & First 300 K Room-Temp Na⁺ MD!** ([swarm_b_pro6000_wave10_latp_interface_200ns.json](evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json)):
         - **Study V (Material Class #9 Commercial Oxide Phosphate `LATP` `Li₁₊ₓAlₓTi₂₋ₓ(PO₄)₃`, `R-3c`, Pure Zero-Shot Unseen `Ti Z=22` & `Al Z=13` = `17th & 18th` Elements, `0` Recompiles)**: Autonomous `Al³⁺ + Li⁺ ↔ Ti⁴⁺` interstitial doping boosts conductivity **`10.1×` (`+908.6%`)** from pristine `LiTi₂(PO₄)₃` (`21.28 mS/cm @ 800 K`) to **`Li₁.₅₀Al₀.₅₀Ti₁.₅₀(PO₄)₃` (`214.63 mS/cm`, `FW = 0.234 Å²`)**; Round-2 `R=20` Arrhenius (`600–1,000 K × 4 seeds × 250 ps`) certifies **`Eₐ = 0.1945 eV` (`R² = 0.9799`)**, `3D D_z/D_xy = 1.213×`, `NVE = 4.02e-6`, ultra-rigid `FW <= 0.330 Å²` even at `1,000 K`, **`6/6 PhysicsRubric PASS`** → distilled **AutoSkill #10 (`skills/science-latp-oxide-phosphate/SKILL.md`)**!
         - **Study W (First All-Solid-State Epitaxial Heterojunction `LGPS | ccp-Li₃YBr₆`, `1.77%` Strain, `380` Atoms, `T_act = 6` SIX Elements `Li/Ge/P/S/Y/Br`, `0` Recompiles) & Autonomous Rubric Self-Correction #3 (`SCI-KILL-007`)**: Independent `PhysicsRubricGrader` **REJECTED R1** (`600–800 K` `S²⁻/Br⁻` anion intermixing `FW_LYB = 7.80 → 40.49 Å²`) AND **REJECTED R2** (`500 K` incipient boundary softening `FW_LYB = 2.556 Å² > 2.50 Å²`), pinpointing the exact solid-solid interfacial stability ceiling at **`<= 480 K (207 °C)`** (`>300 K` below bulk `ccp-Li₃YBr₆`!). Tightening R3 to `380–480 K × 4 seeds × 300 ps` achieved **`6/6 PhysicsRubric PASS`**: **`51.1%` (`68.5/134`) `Li⁺` physically crossed the solid-solid interface**, **`Eₐ = 0.2304 eV` (`R² = 0.9825`)**, `FW <= 2.491 Å²`, `NVE = 1.35e-6` → distilled **AutoSkill #11 (`skills/science-solid-solid-interface/SKILL.md`)**!
         - **Study X (New Peak `12,214.6 ns/day = 10,278×` LAMMPS, Honest Low-T Vacancy-Trapping Trade-Off `SCI-KILL-008`, & First `1.0 ns × 8 seeds` Room-Temp `300 K` Sodium-Ion MD!)**: `Li₅PS₄Cl₂` crushes `Li₆PS₅Cl` by **`+122.2%`** at `350 K` (`438.6` vs `197.4 mS/cm`, `β = 0.985`), while direct `1.0 ns` low-T MD honestly exposes `Cl⁻–V_Li'` electrostatic trapping below `325 K` (`β = 0.335–0.426`, reproducing Kraft 2018 / Zhou 2019 *JACS*). Simultaneously, Study X2 delivers our first **`1.0 ns × 8 seeds` `300 K (27 °C)` room-temperature Sodium-ion MD** (`Na₂.₅PS₃.₅Cl₀.₅`, `16.32 ns @ 10,152 ns/day`): **`σ_Na = 36.19 mS/cm, β = 0.875` (fully diffusive at `27 °C`!), `MSD = 26.85 Å²`, `FW = 0.137 Å²`**!
       - **Wave 9 — `2×2` Halide Polymorph Law & Material Class #8 Cubic Antiperovskite `Li₃OCl` Melting-Point Self-Correction (`26.43 ns` → `147.10 ns` Cumulative Verified MD!)** ([swarm_b_pro6000_wave9_polymorph_antiperovskite.json](evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json)):
         - **Study T (`2×2` Halide Polymorph Selection Law `hcp P-3m1` vs `ccp C2/m` × `Cl⁻`/`Br⁻`, Zero-Shot, `0` Recompiles)**: Switching anion sublattice stacking from `hcp` (`ABAB` face-sharing octahedra) to `ccp` (`ABCABC` rocksalt-ordered `C2/m`, 360 atoms) universally transforms transport dimensionality from **`1D c-axis` (`3.25×` Cl / `1.74×` Br)** to **`3D isotropic` (`1.04×` Cl / `0.86×` Br)** while raising tetrahedral saddle-point migration barriers: **`ccp-Li₃YCl₆` `Eₐ = 0.2485 eV` (`R² = 0.9949`, NVE `1.50e-6`, 6/6 PASS)** and **`ccp-Li₃YBr₆` `Eₐ = 0.2985 eV` (`R² = 0.9961`, NVE `7.81e-7`, 6/6 PASS)**!
         - **Study U (Material Class #8: Cubic Antiperovskite `Li₃OCl` `Pm-3m`, Zhao & Daemen 2012 *JACS*) & Autonomous Melting-Point Self-Correction #2 (`SCI-KILL-006`)**: Pure zero-shot screen proves pristine `Li₃OCl` (`x=0`) is vacancy-starved/frozen (`0.03 mS/cm, β=-0.008, hops=0%`), rejects over-vacancy melted `x=0.25` (`FW=10.88 Å²`), and selects crystalline winner **`Li₂.₈₇₅OCl₀.₈₇₅` (`971×` boost to `29.12 mS/cm @ 800 K`)**. When Round-2 (`600–1,000 K`) melted at `900–1,000 K` (`FW=5.44–20.05 Å²`), independent `PhysicsRubricGrader` **REJECTED R2 (`P2_FRAMEWORK_INTEGRITY`)** → Swarm B autonomously tightened Round-3 strictly below melting (`680–805 K × 4 seeds × 350 ps = 7.45 ns`), achieving **`6/6 PhysicsRubric PASS`** (`NVE 1.31e-6`, `FW <= 1.628 Å²`, `3D` cubic `D_z/D_xy = 0.977×`, solid-state **`Eₐ = 0.571 eV`**) → distilled **AutoSkill #8 (`skills/science-antiperovskite-li3ocl/SKILL.md`)**! Completes the **Four-Framework Solid-State Barrier Ladder**: Soft Sulfide (`0.130–0.145 eV`) < Halide (`0.210–0.298 eV`) < Refractory Oxide (`0.234–0.249 eV`) < Oxyhalide Antiperovskite (`0.571 eV, T_m < 900 K`).
       - **Wave 8 — FIRST Sub-Second Closed-Loop Query-by-Committee (QBC) Active Learning (`2×` DFT Savings!) & `hcp Li₃Y(Cl₁₋ₓBrₓ)₆` (`11.51 ns` in `131.2 s`)** ([swarm_b_pro6000_wave8_active_learning_halide_br.json](evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json)):
         - **Study R (Sub-Second QBC Active Learning, `0.43–0.44 s/model` via `CUDA v19`, Zero Label Leakage)**: Using strictly unsupervised 2-member committee force disagreement `σ_F(x) = RMS(F_A - F_B)`, **50% DFT labels (`360` frames)** achieved held-out Test F-RMSE = **`79.93 meV/Å`** vs **`81.92 meV/Å`** equal-budget random — **beating even `100%` random labeling (`82.69 meV/Å`, `-2.76 meV/Å` better!) for a `2×` DFT cost reduction**, with `R = 0.966–0.993` and `0` recompiles → distilled **AutoSkill #9 (`skills/science-qbc-active-learning/SKILL.md`)**!
         - **Study S (`hcp P-3m1 Li₃Y(Cl₁₋ₓBrₓ)₆`, Zero-Shot `Br Z=35`)**: `hcp-Li₃YBr₆` (`Eₐ = 0.2404 eV`, `R² = 0.9647`, NVE `3.96e-7`, 6/6 PASS) directly motivated Swarm B's Wave 9 `ccp C2/m` polymorph hypothesis!
       - **Wave 7 — SHATTERED 100 ns MILESTONE (`41.29 ns` in `327.5 s` → `109.16 ns` Cumulative Verified MD!)**: Material Class #7 **Halide Catholyte `Li₃YCl₆`** & `32.64 ns` Single-Shot `R=32` Winter Diffusive Onset ([swarm_b_pro6000_wave7_halide_lyc_100ns.json](evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json)):
         - **Material Class #7 (3rd Battery Anion Family!): Trigonal `P-3m1` Halide Catholyte `Li₃YCl₆` (`360` atoms, Pure Zero-Shot `Y Z=39` = 16th Element, `0` Recompiles)**: Discovers extreme low-T 1D `c`-axis face-sharing octahedral channel conduction (**`D_z/D_xy = 6.04× @ 400 K → 1.95× @ 800 K`**, thermally activated 1D→3D crossover!) and reproduces textbook `Y³⁺` anti-site channel blocking (`D_z/D_xy` collapses `2.44× → 1.06×`, `σ` drops `190.6 → 70.4–98.1 mS/cm`). Round-2 Arrhenius (`400–800 K × 4 seeds × 250 ps`, NVE `5.74e-7 eV/atom/ps`) certifies **`Eₐ = 0.2102 eV` (`R² = 0.9989`)**, `FW_MSD <= 0.360 Å²`, 6/6 PASS → distilled **AutoSkill #7 (`skills/science-halide-catholyte-lyc/SKILL.md`)**! Completes the **Full Tri-Anion Solid-State Battery Barrier Ladder** pure zero-shot: Soft Sulfide (`0.130–0.145 eV`) < Intermediate Halide (`0.210 eV`) < Stiff Oxide (`0.234–0.249 eV`)!
         - **Live `0.855 s` `CUDA v19` 5k FT + `32.64 ns` Single-Shot `R=32` Winter-to-Room-Temp Crossover (`245.0 s` = `11,511.4 ns/day` = `9,686×` LAMMPS!)**: Across `8 × 1.0 ns` replicas per temperature, pinpoints the exact diffusive onset (`β >= 0.75`) of `Li₆PS₅Cl` right at **`275 K (+1.9 °C)`**: `250 K (-23 °C)` caged (`β=0.629, σ=27.2 mS/cm`) → **`275 K (+1.9 °C)` exact onset (`β=0.764, σ=49.3 mS/cm`)** → `300 K` (`β=0.855, σ=84.0`) → `350 K` (`β=0.888, σ=197.4`, all `FW <= 0.296 Å²`).
       - **Wave 6 — Material Class #6 Cubic Sulfide `Na₃PS₄` Cl-Vacancy Activation & True 3-Round Closed-Loop Adaptive GP-UCB Bayesian Co-Doping (`20.70 ns` in `436.3 s`, 6/6 Rubric PASS × 2)** ([swarm_b_pro6000_wave6_na3ps4_gpucb.json](evidence/swarm_b_pro6000_wave6_na3ps4_gpucb.json)):
         - **Material Class #6 (Sulfide `Na⁺`): Cubic `I-43m Na₃PS₄` Aliovalent Cl-Vacancy Activation (`Na₃₋ₓPS₄₋ₓClₓ`, Pure Zero-Shot `Na/P/S/Cl`)**: Pristine `Na₃PS₄` (100% occupied `6b` Na sites) is frozen (`0.04 mS/cm`, `β = -0.001`, `0%` hops), while charge-balanced `Cl⁻/V_Na'` doping surges conductivity **`>3,620×`** to **`362.04 mS/cm`** at `x*=0.50` (`Na₂.₅PS₃.₅Cl₀.₅`, `β = 0.959`, `hops = 46.9%`); Round-2 Arrhenius (`400–800 K × 4 seeds × 250 ps`, NVE `6.58e-7 eV/atom/ps`) certifies **`Eₐ(Na⁺) = 0.1447 eV` (`R² = 0.9912`)**, 3D cubic isotropy (`D_z/D_xy = 0.968×`), crystalline `PS₄³⁻` (`FW_MSD <= 0.345 Å²`), 6/6 PASS → distilled **AutoSkill #6 (`skills/science-sulfide-sodium-electrolyte/SKILL.md`)**! Together with Class #1–#5, this completes the **Universal `2×2` Ion (`Li⁺`/`Na⁺`) × Anion (`Sulfide`/`Oxide`) Law** pure zero-shot: soft `S²⁻` lowers `Eₐ` vs stiff `O²⁻` for BOTH `Li⁺` (`0.130` vs `0.234 eV`) and `Na⁺` (`0.145` vs `0.181 eV`)!
         - **True 3-Round Closed-Loop Adaptive GP-UCB Bayesian Co-Doping (`25`-point 2D Argyrodite Space `Li₆₋ₓPS₅₋ₓ(Cl₁₋ᵧBrᵧ)₁₊ₓ`)**: Exact RBF Gaussian Process + Kriging-Believer Batch UCB sampled only **`12/25` grid points (`48%` sampling efficiency, `52%` compute saved)** in `196.0 s` across 3 adaptive rounds (GP pred matched unobserved mixed-halide MD to `<1%`: `1,469` vs `1,467.4 mS/cm`), certifying champion **`Li₅PS₄Cl₂` (`1,874.5 mS/cm` = `+62.3%` vs `Li₆PS₅Cl`, `Eₐ = 0.1304 eV`, `R² = 0.9998`, NVE `9.48e-7`, 6/6 PASS)** + low-strain mixed-halide runner-up `Li₅PS₄Cl₁.₅Br₀.₅` (`1,851.2 mS/cm`, `FW_MSD = 0.633` vs `0.737 Å²`).
       - **Wave 5 — Beyond Lithium! Material Class #5 Sodium-Ion NASICON `Na₃Zr₂Si₂PO₁₂` & Autonomous `Ta⁵⁺`-Doped LLZTO (`13.70 ns` in `157.3 s`, 6/6 Rubric PASS × 2)** ([swarm_b_pro6000_wave5_llzto_nasicon.json](evidence/swarm_b_pro6000_wave5_llzto_nasicon.json)):
         - **Autonomous Aliovalent `Ta⁵⁺` Dopant Discovery (`Li₇₋ₓLa₃Zr₂₋ₓTaₓO₁₂`, Pure Zero-Shot `Ta Z=73`)**: Round-1 5-stoichiometry screen (`x=0..1 @ 800 K`) autonomously discovered the volcano peak **`Li₆.₂₅La₃Zr₁.₂₅Ta₀.₇₅O₁₂` (`x*=0.75`, `+43.75% σ` vs undoped `213 → 306 mS/cm`, turning over at `x=1.00`)**; Round-2 Arrhenius certification (`600–1,000 K × 4 seeds × 250 ps`, NVE `2.66e-6`) lowered `Eₐ` **`0.2487 → 0.2341 eV` (`R² = 0.9933`)** and nearly doubled `1,000 K` conductivity to **`450.3 mS/cm`** while keeping oxide `FW_MSD <= 0.146 Å²` (6/6 PASS).
         - **Material Class #5 (Beyond Lithium!): Sodium-Ion (`Na⁺`) NASICON `Na₃Zr₂Si₂PO₁₂` (`R-3c` No. 167 → Exact Orthorhombic C-Cell `480` atoms, Pure Zero-Shot `Na Z=11 & Si Z=14`)**: Passes `4×10 ps` NVE audit (`3.00e-6 eV/atom/ps`) and `600–1,000 K × 4 seeds × 250 ps` Arrhenius sweep (`σ_Na = 103.9 → 248.7 mS/cm`, **`Eₐ(Na⁺) = 0.1813 eV, R² = 0.9818`**, `D_z/D_xy = 1.418×`, `FW_MSD <= 0.244 Å² @ 1,000 K`, 6/6 PASS) → distilled **AutoSkill #5 (`skills/science-nasicon-sodium-electrolyte/SKILL.md`)**!
       - **Full Live End-to-End `evomatter run-swarms` (`24.51 s`, `3/3` stages `exit_code=0`)** ([hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json), [e2e_dual_swarm_demo_trace_pro6000.json](evidence/e2e_dual_swarm_demo_trace_pro6000.json)): Executes Swarm A Infer + **Swarm A Train `CUDA v19` (`5,000` real PBEsol steps in `0.893 s` TOTAL!)** + **Swarm B Protagonist** (`32` obs, `7` AutoSkills, `R = 1.0011` zero-recompile handoff, `300 K SCI-KILL-001` scout -> `ComputeDemandSignal` -> ROI `+522.9 s` -> `990 ps` live 3-class screening -> Anti-Hallucination trap caught!).
       - **Material Class #4: Cubic Oxide Garnet LLZO `Li₇La₃Zr₂O₁₂` (`Ia-3d` No. 230, 384 atoms, Zero-Shot `La/Zr/O`) & Autonomous R1→R2 Rubric Self-Correction** ([swarm_b_pro6000_llzo_and_16ns_batched.json](evidence/swarm_b_pro6000_llzo_and_16ns_batched.json)): Independent `PhysicsRubricGrader` **REJECTED Round-1** (`60 ps × 4 seeds`: `R² = 0.6849 < 0.90`) → Swarm B autonomously escalated `4.2×` via `CUDA v14_batch_md` (`R=20`, **`5.40 ns` in `80.32 s` = `5,808 ns/day`**) → recovered textbook oxide garnet **`Eₐ = 0.2487 eV` (`R² = 0.9955`, 6/6 Rubric PASS)**, **3D isotropic transport (`D_z/D_xy = 0.976×` vs LGPS 1D `2.80×`)**, and **ultra-rigid `ZrO₆/LaO₈` lattice (`FW_MSD = 0.178 Å²` even at `1,000 K`, `>10×` stiffer than sulfide argyrodite!)** → distilled **AutoSkill #4 (`skills/science-garnet-oxide-electrolyte/SKILL.md`)**!
       - **`16.32 ns` Batched Winter `250 K` vs Room-Temp `300 K` Marathon (`148.56 s` = `9,491 ns/day`, `R=16`)**: At `1.0 ns` (`8` seeds each), `300 K` converges diffusively (`MSD = 28.26 Å²`, `σ = 60.4 mS/cm`, `β = 0.777`, `hops = 21.7%`), whereas `-23 °C (250 K)` remains sub-diffusive/cage-correlated even at `1.0 ns` (`MSD = 10.58 Å²`, `σ = 23.8 mS/cm`, `β = 0.588`, `hops = 6.9%`, `FW_MSD = 0.316 Å²`).
       - **Material Class #3 (Tetragonal LGPS `D_z/D_xy = 2.49–3.24×`, `Eₐ = 0.145 eV`, `R² = 0.9973`) + 7-Phase Cl/Br/I Volcano + Vacancy Doping (`Li₅.₅PS₄.₅Cl₁.₅` `1,106` → `Li₅PS₄Cl₂` `1,358 mS/cm`) + Live Closed-Loop RSI (`N=3,328`, `24.66×` E2E MD)** ([swarm_b_pro6000_material_class3_lgps_he.json](evidence/swarm_b_pro6000_material_class3_lgps_he.json), [swarm_b_pro6000_roomtemp_3ns_volcano.json](evidence/swarm_b_pro6000_roomtemp_3ns_volcano.json), [closed_loop_demand_rsi_pro6000.json](evidence/closed_loop_demand_rsi_pro6000.json)).
   - **4-Chip Live Verification Status**: **Huawei Ascend 910C** (CANN 9.2.0 `28.71×` / `913→2` kernels), **Huawei Ascend 910B4** (CANN 9.0.0 `bisheng` + **pure-ACL `v8_AscendC` zero-`torch_npu` ALL `16/16` Chemistries across `10` Material Classes + `2` Solid-Solid Battery Interfaces (`21` Elements, `dw_e0e1 == 0.0`, `0` recompiles) + `14×` 1,000-step NVE MD PASS incl. `LiCoO₂|ccp-Li₃InCl₆` `1.08e-7 eV/at/ps`**, [ascend_910b4_v8_16chem_21elem.json](evidence/ascend_910b4_v8_16chem_21elem.json)), **Moore Threads MTT S5000** (`141.4925×`, `Attempt #174184`), and **NVIDIA RTX PRO 6000 Blackwell** (**Dual-Domain Iterative FT⇄MD Convergence `2/2` ALL 4/4 GREEN** + **`12,215 ns/day = 10,278×` LAMMPS!** / `CUDA v22_train` **`149.28× B=8` / `140.61× A08` / `99.48× B=32` / `0.809 s` 5k FT [0B spill]** / **`293.53 ns`** total verified MD across 11 Classes + 2 Interfaces & 22 Elements). All **`18/18` `pytest` suites**, **`evomatter demo`** turnkey CLI, **`9/9` real `hmz-core` flows**, **`19` registered engines**, **`16/16` dynamic SOL tasks**, **`15` Science AutoSkills (`19` total skills)**, **`49` KB entries**, **`102` QD elites**, **`61` observations (`12` kill lessons)**, and **`37/37` live Web integrity audits** (plus **Guided 5-Act Interactive Web Demo**) pass cleanly.

---

## Materials & Completion Index

| Category | Key Paths | Description | Status |
|---|---|---|---|
| **Weekly Progress & Blocker Log** | [PROGRESS.md](PROGRESS.md) | Weekly milestones, domestic-GPU pitfalls (`KILL-008`, `OPT-INF-005`, UB tiling) & roadmap | **Active (W1–W2)** |
| **Architecture Whitepaper & 4K Diagrams** | [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md), [docs/assets/EvoMatter-en-16x9.png](docs/assets/EvoMatter-en-16x9.png) | Formal layered Dual-RSI specification, 4-chip matrix, decoupling theorem & EN/ZH 4K diagrams | **100% Complete** |
| **Core Package & Immutable Judge** | [pyproject.toml](pyproject.toml), [src/evomatter/](src/evomatter/) | `evomatter` (`demo`/`audit`/`run-swarms`) & `accel-run` CLIs, SHA-256 locked `judge/`, OCI layers & memory | **100% Complete & Audited** |
| **Isolated Launcher & 9-Flow Flowverse** | [launcher/](launcher/), [workflows/](workflows/), [tasks/](tasks/), [skills/](skills/) | KDA `tightened()` fence, exclusive chip broker, 9 `hmz` flows & 19 modular skills (incl. 15 Science AutoSkills) | **100% Complete (`hmz-core` Verified)** |
| **Cross-Chip Native Kernels** | [engines/ascend_cann/](engines/ascend_cann/), [engines/common/](engines/common/), [engines/nvidia_cuda/](engines/nvidia_cuda/) | Ascend `v8_AscendC` + `adam_fused17` (910C + 910B4 CANN 9.0.0 **16/16 Chem [10 Classes + 2 Interfaces] & 14× NVE** pure-ACL); NVIDIA `v13`, `v14_batch_md` (**`12,215 ns/day = 10,278×` LAMMPS!**) + `v22_train` (**`149.3× B=8 / 140.6× A08 / 99.5× B=32 / 0.809 s` 5k FT, 0B spill**) | **4 Live Chips 100% Verified** |
| **Autonomous Science & Knowledge** | [science/](science/), [knowledge/](knowledge/) | **Dual-Domain Iterative FT⇄MD Convergence (Battery + `H2O-PBE0TS`, `2/2` ALL 4/4 GREEN!)** + **`293.53 ns`** Atlas across **11 Classes + 2 Interfaces & 22 Elements**, 49-entry EvoKernel KB, 61-node Observation Graph & 15 Science AutoSkills | **100% Complete** |
| **Silicon Evidence & 3D Trajectories** | [evidence/](evidence/) | Timestamped real-silicon JSON receipts (S5000, Ascend 910C/910B4, PRO 6000), 102-niche QD archive, Live E2E `53.95 s` Dual-Swarm trace & 38 3D trajectories (incl. `Iter 0` vs `Final Iter` Battery & `H2O`) | **100% Complete** |
| **Zero-Install 5-Page 3D Web App** | [web/](web/) (`node web/server.mjs`) | Protagonist Iterative FT⇄MD Dashboard on Home + Side-by-Side `Iter 0` vs `Final Iter` 3D Lab + **5-Act Guided Stage Demo** + Universal 11-Class Atlas | **100% Complete (37/37 Audits Green)** |
| **Unified Automated Test Suite** | [tests/test_core_platform.py](tests/test_core_platform.py), [tests/test_hmz_flows.py](tests/test_hmz_flows.py) | 18 automated tests covering anti-hack gates, OCI layers, physics rubric, live `hmz` runtime, 15 Science AutoSkills, Dual-Domain Convergence Loops, `v22_train`, 910B4 `16/16 + 14× NVE` & `evomatter demo` | **18/18 PASS** |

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
