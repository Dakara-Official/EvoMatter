# EvoMatter Campaign Chronicle: Real-Silicon Compute & Autonomous Discovery Ledger

> Table-driven archive of every verified real-silicon benchmark, cross-chip scaling curve, and autonomous scientific discovery wave produced by **EvoMatter** across **4 live accelerator SKUs**.  
> Executive summary: [README.md](../README.md) ([简体中文](../README.zh-CN.md)) · Formal spec: [DUAL_RSI_ARCHITECTURE_SPEC.md](DUAL_RSI_ARCHITECTURE_SPEC.md).

---

## 1. Cumulative Real-MD & Verification Ledger (`293.53 ns`)

All production molecular dynamics (MD) trajectories and finetuning runs are measured directly on real silicon with zero synthetic labels, zero test leakage, and zero kernel recompilations across chemistry changes.

| Campaign Block | Hardware / Engine | Real MD (`ns`) | Scope & Highlights | Evidence Receipt |
|---|---|---:|---|---|
| **Ascend 910C Production** | Ascend `910_9382` (`v8_AscendC`) | `0.981` | `540 ps` 6-T `Li₆PS₅Cl` + `297 ps` 3-phase halide doping + `144 ps` `2000 K` `AgPd` | [swarm_b_science_results.json](../evidence/swarm_b_science_results.json), [argyrodite_halide_doping_v8_long.json](../evidence/argyrodite_halide_doping_v8_long.json) |
| **PRO 6000 Wave 0 & Live E2E** | RTX PRO 6000 (`v9`/`v13`/`v14`) | `1.226` | `204 ps` initial 4-T `Li₆PS₅Cl` + `32 ps` closed-loop RSI + `990 ps` live E2E 3-class screen | [swarm_b_nvidia_pro6000.json](../evidence/swarm_b_nvidia_pro6000.json), [closed_loop_demand_rsi_pro6000.json](../evidence/closed_loop_demand_rsi_pro6000.json), [e2e_dual_swarm_demo_trace_pro6000.json](../evidence/e2e_dual_swarm_demo_trace_pro6000.json) |
| **PRO 6000 Waves 1–11 Atlas** | RTX PRO 6000 (`v13`/`v14_batch_md`) | `271.170` | `10` solid-state & liquid-alloy classes + `2` solid-solid battery interfaces (`21` elements) | Waves 1–11 table below |
| **Subtotal: Zero-Shot Generalization Atlas** | **Ascend 910C + PRO 6000** | **`273.377`** | **`273.38 ns`** across `10` classes + `2` interfaces, `21` elements, `4×` Rubric self-corrections | [swarm_b_pro6000_wave11_fullcell_21elem_strain.json](../evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json) |
| **Convergence Loop #1 (Battery)** | RTX PRO 6000 (`v22` + `v14_batch_md`) | `19.472` | `Iter 0 → Iter 2` (`4/4 ALL GREEN` auto-early-stop), `366` frames (`6.1%` pool) | [swarm_b_iterative_md_convergence_battery.json](../evidence/swarm_b_iterative_md_convergence_battery.json) |
| **Convergence Loop #2 (Liquid Water)** | RTX PRO 6000 (`v22` + `v14_batch_md`) | `0.680` | `Iter 0 → Iter 4` (`4/4 ALL GREEN` auto-early-stop), `512` H₂O / `1,536` atoms, Element #22 `H` | [swarm_b_iterative_md_convergence_water.json](../evidence/swarm_b_iterative_md_convergence_water.json) |
| **Grand Total Verified Real MD** | **All Live Chips** | **`293.529`** | **`293.53 ns`** · `11` classes + `2` interfaces · `22` elements · `15` Science AutoSkills · `61` obs | [manifest_metrics.json](../evidence/manifest_metrics.json) |

---

## 2. Swarm B Protagonist: Dual-Domain Iterative FT ⇄ MD Convergence

Both closed-loop scenarios run `100%` real DFT datasets with zero synthetic labels, zero test leakage, zero kernel recompiles (`R ≈ 1.00`), and autonomous early-stopping only when all 4 physical + accuracy gates turn `GREEN`.

### 2.1 Scenario #1 — Solid-State Battery Electrolytes (`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`)

- **Dataset**: Zenodo `18902499` PBEsol real DFT pool (`28,100` frames; `6,000`-frame candidate pool).
- **Engines**: `CUDA v22` training (`1.685 s` total FT wall across all iterations) + `CUDA v14_batch_md` (`19.472 ns` live MD, `266.22 s` total campaign wall).
- **Evidence**: [battery receipt](../evidence/swarm_b_iterative_md_convergence_battery.json) · **AutoSkill #14**: [science-iterative-md-convergence](../skills/science-iterative-md-convergence/SKILL.md).

| Iteration | Training Set (`%` of 6k Pool) | `CUDA v22` FT Wall | Force RMSE (`meV/Å`) | Energy RMSE (`meV/at`) | On-Traj `σ_F(MD)` (`meV/Å`) | Key Physical Diagnostics | Gates & Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **Iter 0** (Zero-Shot) | `0` (`0.0%`) | `—` | `153.16` (`Li₇=169.3`) | `16.208` (`sh: 12.982`) | Unbounded prior | Inverted halide order (`Li₅ 550.2 < Li₇ 822.3 mS/cm`, `D_Li5/D_Li7 = 0.84×`); `300 K β = 0.544 < 0.75` (`SCI-KILL-001`) | **`1/4 GREEN`** (3 HARD FAILS) |
| **Iter 1** (Scoped Seed) | `96` `Li₆PS₅Cl` only (`1.6%`) | `0.301 s` / `0.302 s` | `Li₅ = 87.83` (worst) | `4.337` | `19.35` (`Li₅ = 24.43 ≥ 18.0`) | Bootstrap Deep-Ensemble committee catches unseen `Li₅PS₄Cl₂` extrapolation spike & failed halide gate | **`1/4 GREEN`** (triggers QBC) |
| **Iter 2** (MD-Feedback QBC) | `366` (`+111 Li₅ / +63 Li₆ / +96 Li₇`, **`6.1%`**) | `0.540 s` (`R = 0.9992`, `0` recomp.) | **`65.51`** | **`2.463`** (shifted) | **`12.11 < 14.0`** | Halide order cured (`Li₅ 702.3 > Li₇ 636.0 mS/cm`); `R² = 0.9967`; `300 K β = 0.806`; `NVE < 1e-6`; `FW < 0.80 Å²` | **`4/4 ALL GREEN` → AUTO-EARLY-STOP** |

### 2.2 Scenario #2 — Cross-Domain Covalent Liquid Water (`H2O-PBE0TS-MD`)

- **Dataset**: Official DeepModeling `H2O-PBE0TS-MD` (`512` H₂O / `1,536` atoms @ `300 K`, `dt = 0.5 fs`, unseen Element #22 `H Z=1`).
- **Engines**: `CUDA v22` training (`11.675 s` total FT wall across iterations) + `CUDA v14_batch_md` (`0.680 ns` live MD, `103.28 s` total campaign wall).
- **Evidence**: [swarm_b_iterative_md_convergence_water.json](../evidence/swarm_b_iterative_md_convergence_water.json) · Distilled **AutoSkill #15**: [science-liquid-water-hbond-md/SKILL.md](../skills/science-liquid-water-hbond-md/SKILL.md).

| Iteration | Real DFT Frames | `CUDA v22` FT Wall | Force RMSE (`meV/Å`) | Shifted `E-RMSE` (`meV/at`) | Intact H₂O (`%`) | On-Traj `σ_F(MD)` (`meV/Å`) | H-Bond Structure `g_OO(r)` & Dynamics | Gates & Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Iter 0** (Zero-Shot) | `0` | `—` | `466.88` | `2.444` | `81.25%` (O–H breaks) | Unbounded | Collapsed `r₁ = 2.425 Å`; glassy `D_H2O = 0.084 × 10⁻⁵ cm²/s` | **`0/4 GREEN`** (CATASTROPHIC FAIL) |
| **Iter 1** (Cold Seed) | `12` (`data_0`) | `0.26 s` | `107.29` | — | `99.80%` | `42.71 ≥ 32.0` | Failed `W1`, `W2`, `W4` → retrieve `+48` top-`σ_F` frames | Fail → QBC |
| **Iter 2** (QBC Round 1) | `60` | — | `85.43` | — | `98.86%` | `89.60 ≥ 32.0` | `r_min = 4.075 Å` outside `[3.05, 3.75]` → retrieve `+72` frames | Fail → QBC |
| **Iter 3** (QBC Round 2) | `132` | `1.86 s` | `52.23` | — | `100.0%` | `37.29 ≥ 32.0` | `W1/W2/W3` pass; `W4` catches remaining `σ_F(MD) = 37.29` | **`3/4 GREEN`** → QBC |
| **Iter 4** (QBC Round 3) | `240 / 240` | `2.799 s` (`12k` steps, `R = 1.0111`) | **`42.85`** (`10.9×` drop) | **`0.375`** | **`100.0%`** (`0.0%` broken, `d_OH = 0.981 Å`) | **`15.94 < 32.0`** | Textbook PRL-2018 PBE0+TS: **`r₁ = 2.725 Å, g₁ = 3.021, r_min = 3.325 Å`**; `NVE = 5.96e-6 eV/at/ps` | **`4/4 ALL GREEN` → AUTO-EARLY-STOP** |

### 2.3 Live End-to-End `evomatter run-swarms` Trace (`53.95 s`, `3/3` Stages `exit_code=0`)

- Executed under real `hmz-core` (`187` symbols, `9/9` workflows, KDA `tightened()` fence, OCI layers) on RTX PRO 6000 ([hmz receipt](../evidence/hmz_live_dual_swarm_nvidia_pro6000.json), [trace](../evidence/e2e_dual_swarm_demo_trace_pro6000.json)):
  - **Stage 1**: Swarm A Inference (`CUDA v13 / v14_batch_md`).
  - **Stage 2**: Swarm A Training (`CUDA v22`, sub-second 5,000-step PBEsol FT).
  - **Stage 3**: Swarm B live `Iter 0 → Iter 2` FT⇄MD convergence micro-loop (`153.2 → 84.6 → 64.1 meV/Å`, `NVE = 7.5e-7`, `ALL GREEN`) + 3-class zero-shot screening (`990 ps`) + anti-hallucination trap caught.

---

## 3. Swarm B Universal Zero-Shot Generalization Atlas (Waves 0–11, `273.38 ns`)

### 3.1 Master Wave Progression Table

| Wave | Real MD (`ns`) | Cumul. Atlas (`ns`) | Wall Time (`s`) | New Classes / Interfaces (Cumul. Elems) | Headline Discovery & Physics Rubric Outcome | Evidence Receipt |
|---|---:|---:|---:|---|---|---|
| **Ascend Base** | `0.981` | `0.981` | — | Class #1 `Li₆PS₅Cl`, Class #2 `AgPd` (`6`) | `300–700 K` `Eₐ = 0.130 eV` (`R² = 0.9801`), `Li₇→Li₆→Li₅` `+29–34%`, `2000 K` `AgPd`, `R = 0.996–1.006` | [swarm_b_science_results.json](../evidence/swarm_b_science_results.json) |
| **Wave 0** | `0.204` | `1.185` | `14.18` | PRO 6000 `v9/v7` (`6`) | `4T × 3` seeds `Li₆PS₅Cl` (`Eₐ = 0.2391 eV`, `R² = 0.9915`, `R = 1.0003–1.0031`, `6/6 PASS`) | [swarm_b_nvidia_pro6000.json](../evidence/swarm_b_nvidia_pro6000.json) |
| **Wave 1** | `2.001` | `3.186` | `94.84` | Br-doped argyrodite (`7`) | `Li₆PS₅Cl₀.₅Br₀.₅` peak `1,025.1 mS/cm @ 600 K` (`+44.6%`); `N=3,328` CI `±37.3% → ±6.4%`; `800 K` alert `SCI-KILL-003`; live closed-loop RSI `24.66×` | [swarm_b_pro6000_mega_science.json](../evidence/swarm_b_pro6000_mega_science.json) |
| **Wave 2** | `4.404` | `7.590` | `183.77` | `7`-phase Cl/Br/I (`8`) | Caught Langevin COM drift (`SCI-KILL-004`, `54×` drop to `0.371 Å²`); `3.0 ns @ 300 K` beats `SCI-KILL-001` (`β = 0.834`, `σ = 65.4 mS/cm`, `6/6 PASS`) | [swarm_b_pro6000_roomtemp_3ns_volcano.json](../evidence/swarm_b_pro6000_roomtemp_3ns_volcano.json) |
| **Wave 3** | `1.693` | `9.283` | `75.82` | Class #3 Tetragonal `LGPS` (`9`: `Ge`) | 1D $c$-axis anisotropy `D_z/D_xy = 2.49–3.24×`, `Eₐ = 0.145 eV` (`R² = 0.9973`, `6/6 PASS`, AutoSkill #3); `Li₅PS₄Cl₂` `1,358 mS/cm` (`+57.8%`) | [swarm_b_pro6000_material_class3_lgps_he.json](../evidence/swarm_b_pro6000_material_class3_lgps_he.json) |
| **Wave 4** | `23.172` | `32.455` | `244.66` | Class #4 Cubic Oxide `LLZO` (`12`: `La/Zr/O`) | **Self-Correction #1 (`SCI-KILL-005`)**: R1 `60 ps` rejected (`R²=0.685`) → R2 `5.40 ns` (`R=20`) `Eₐ = 0.2487 eV` (`R²=0.9955`, `3D 0.976×`, `FW=0.178 Å²`, AutoSkill #4); `16.32 ns` `250 K` vs `300 K` marathon (`9,491 ns/day`) | [swarm_b_pro6000_llzo_and_16ns_batched.json](../evidence/swarm_b_pro6000_llzo_and_16ns_batched.json) |
| **Wave 5** | `13.696` | `46.151` | `157.30` | Class #5 `Na⁺` `NASICON` (`15`: `Ta/Na/Si`) | `Ta⁵⁺`-LLZTO peak `x*=0.75` (`+43.75% σ`, `Eₐ 0.249 → 0.234 eV`, `450.3 mS/cm @ 1000 K`); Beyond-Li `Na₃Zr₂Si₂PO₁₂` `Eₐ(Na⁺) = 0.1813 eV` (`R²=0.9818`, `6/6 PASS`, AutoSkill #5) | [swarm_b_pro6000_wave5_llzto_nasicon.json](../evidence/swarm_b_pro6000_wave5_llzto_nasicon.json) |
| **Wave 6** | `20.696` | `66.847` | `436.30` | Class #6 Cubic `Na₃PS₄-Cl` (`15`) | `Na₂.₅PS₃.₅Cl₀.₅` `>3,620×` activation (`362.0 mS/cm`, `Eₐ = 0.1447 eV`, AutoSkill #6) → `2×2` Ion×Anion Law; 3-Round GP-UCB (`12/25` pts = `52%` saved, `<1%` pred err) crowns `Li₅PS₄Cl₂` (`1,874.5 mS/cm`, `+62.3%`, `R²=0.9998`) | [swarm_b_pro6000_wave6_na3ps4_gpucb.json](../evidence/swarm_b_pro6000_wave6_na3ps4_gpucb.json) |
| **Wave 7** | `41.288` | `108.135` | `327.50` | Class #7 Halide `Li₃YCl₆` (`16`: `Y`) | Extreme 1D→3D (`6.04× @ 400 K → 1.95× @ 800 K`), `Y³⁺` anti-site blocking, `Eₐ = 0.2102 eV` (`R²=0.9989`, AutoSkill #7); `32.64 ns` `R=32` (`11,511 ns/day`) pinpoints diffusive onset at **`275 K (+1.9 °C, β=0.764)`** | [swarm_b_pro6000_wave7_halide_lyc_100ns.json](../evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json) |
| **Wave 8** | `11.508` | `119.643` | `131.20` | `hcp-Li₃Y(Cl,Br)₆` (`16`) | Sub-second QBC Active Learning (`0.43–0.44 s/model`, `50%` DFT `79.93` beats `100%` random `82.69 meV/Å` = `2×` DFT savings, AutoSkill #9); `hcp-Li₃YBr₆` `Eₐ = 0.2404 eV` (`6/6 PASS`) | [swarm_b_pro6000_wave8_active_learning_halide_br.json](../evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json) |
| **Wave 9** | `26.432` | `146.075` | — | Class #8 Antiperovskite `Li₃OCl` (`16`) | `2×2` Halide Polymorph Law (`hcp 1D → ccp 3D`: `ccp-Cl 0.2485 eV`, `ccp-Br 0.2985 eV`); **Self-Correction #2 (`SCI-KILL-006`)**: `Li₂.₈₇₅OCl₀.₈₇₅` `971×` boost, R2 `900–1000 K` melt rejected → R3 `680–805 K` `Eₐ = 0.571 eV` (`6/6 PASS`, AutoSkill #8) | [swarm_b_pro6000_wave9_polymorph_antiperovskite.json](../evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json) |
| **Wave 10** | `72.456` | `218.531` | `518.20` | Class #9 `LATP` + Interface #1 `LGPS\|LYB` (`18`: `Ti/Al`) | `LATP` `10.1×` boost (`214.6 mS/cm`, `Eₐ=0.1945 eV`, AutoSkill #10); **Self-Correction #3 (`SCI-KILL-007`)**: `LGPS\|ccp-Li₃YBr₆` (`T_act=6`) R1 & R2 rejected → R3 `≤480 K` (`51.1% Li⁺` crossed, `Eₐ=0.2304 eV`, AutoSkill #11); **`12,214.6 ns/day = 10,278×` LAMMPS**; `Li₅` low-T trapping (`SCI-KILL-008`); first `300 K` `Na⁺` MD (`36.19 mS/cm, β=0.875`) | [swarm_b_pro6000_wave10_latp_interface_200ns.json](../evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json) |
| **Wave 11** | `53.824` | `272.355` | `569.46` | Class #10 `ccp-Li₃(In,Sc)Cl₆` + Interface #2 `LCO\|LIC` (`21`: `In/Sc/Co`) | Monotonic `Sc (0.469 eV) < In (0.296 eV) < Y` periodic law (AutoSkill #12); **Self-Correction #4 (`SCI-KILL-009`)**: `LiCoO₂\|ccp-Li₃InCl₆` cathode interface `≤450 K` (AutoSkill #13); `0.773 s` `v21` 5k FT + `32.64 ns` `300 K` strain volcano peaking at **`+2%` tensile strain (`178.1 mS/cm = +89.8%`)** | [swarm_b_pro6000_wave11_fullcell_21elem_strain.json](../evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json) |
| **+ Live E2E / Closed-Loop** | `+1.022` | **`273.377`** | — | Consolidated Atlas (`21` elements) | `990 ps` live 3-class screening (`evomatter run-swarms`) + `32 ps` closed-loop `N=3,328` RSI proof | [e2e_dual_swarm_demo_trace_pro6000.json](../evidence/e2e_dual_swarm_demo_trace_pro6000.json) |

### 3.2 Emergent Zero-Shot Scientific Laws Discovered Without Retraining

1. **Four-Framework Solid-State Barrier Ladder**:
   - Soft Sulfides (`Li₆PS₅Cl 0.130`, `Na₂.₅PS₃.₅Cl₀.₅ 0.145`, `LGPS 0.145 eV`) `<` Halides (`hcp-Li₃YCl₆ 0.210`, `ccp-Li₃YCl₆ 0.249`, `ccp-Li₃InCl₆ 0.296`, `ccp-Li₃YBr₆ 0.299`, `ccp-Li₃ScCl₆ 0.469 eV`).
   - Followed by Refractory Oxides (`LATP 0.195`, `NASICON Na⁺ 0.181`, `Ta-LLZTO 0.234`, `LLZO 0.249 eV`) `<` Oxyhalide Antiperovskite (`Li₂.₈₇₅OCl₀.₈₇₅ 0.571 eV, T_m < 900 K`).
2. **Universal `2×2` Mobile Ion (`Li⁺`/`Na⁺`) × Anion (`S²⁻`/`O²⁻`) Law**:
   - Replacing stiff `O²⁻` with polarizable `S²⁻` lowers migration `Eₐ` identically for both `Li⁺` (`0.234 → 0.130 eV`) and `Na⁺` (`0.181 → 0.145 eV`).
3. **`2×2` Halide Polymorph Dimensionality Law (`hcp P-3m1` vs `ccp C2/m`)**:
   - Switching `ABAB` (`hcp`) to `ABCABC` (`ccp`) converts transport from **1D $c$-axis** (`3.25×` Cl / `1.74×` Br) to **3D isotropic** (`1.04×` Cl / `0.86×` Br) across both anions while raising tetrahedral saddle-point `Eₐ`.
4. **Four Autonomous Physics Rubric Self-Corrections**:
   - **#1 `SCI-KILL-005` (`LLZO`)**: Rejected `60 ps` (`R²=0.6849`) → escalated `4.2×` to `5.40 ns` (`R²=0.9955`).
   - **#2 `SCI-KILL-006` (`Li₃OCl`)**: Rejected `900–1,000 K` melting (`FW = 20.05 Å²`) → tightened to `680–805 K` (`FW ≤ 1.628 Å²`).
   - **#3 `SCI-KILL-007` (`LGPS | ccp-Li₃YBr₆`)**: Rejected R1 (`600–800 K`, `FW = 40.49 Å²`) & R2 (`500 K`, `FW = 2.556 Å²`) → converged at `≤ 480 K` (`51.1%` Li⁺ crossing).
   - **#4 `SCI-KILL-009` (`LiCoO₂ | ccp-Li₃InCl₆`)**: Rejected high-T cathode interfacial degradation → converged at `≤ 450 K`.

---

## 4. Swarm A Evolution: NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA `v9 → v22`)

### 4.1 Inference & Multi-Replica Batched MD (`v0 → v13` & `v14_batch_md`)

- **Evolution Path**: Eager `v0` → Triton Q26 spline (`v7/v8`, `9.51×`, `dw=0.0`) → Native CUDA 2-kernel (`v9`, `162.6×`) → Multi-atom `APB` + $O(N)$ Linked-Cell Verlet (`v10`, `0.34 ms`) → **`v13`** (`LDG.E.128` `float4` + `adj44` + parity K2 + `APB=8`).
- **Evidence**: [swarm_a_nvidia_v10_scale.json](../evidence/swarm_a_nvidia_v10_scale.json), [swarm_a_nvidia_v13_scale.json](../evidence/swarm_a_nvidia_v13_scale.json), [swarm_a_nvidia_v14_batch_md.json](../evidence/swarm_a_nvidia_v14_batch_md.json).

| Scale (`v13`, Pure FP32, `dw=0.0`) | Atoms `N` | Edges `E` | Best `APB` | `v13` Latency (`ms`) | vs `v9` | vs `v0` | 5-Step NVE E2E (`ms/step`) | vs LAMMPS (`72.7 ms`) | NVE Drift (`eV/at/ps`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OddN_13` | `13` | `122` | `1` | **`0.0246`** | `1.08×` | — | — | — | — |
| `A08-S_256` | `256` | `17,308` | `1` | **`0.0307`** | `1.07×` | `193.5×` | `0.0356` (`2.43 ns/d`) | **`2,044.3×`** | `7.90e-6` |
| `Li₆PS₅Cl_416` | `416` | `21,728` | `1` | **`0.0304`** | `1.14×` | `197.7×` | `0.0373` (`2.32 ns/d`) | **`1,950.0×`** | `1.70e-6` |
| `Li₆PS₅Cl_1664` | `1,664` | `86,912` | `4` | **`0.0492`** | `1.66×` | — | — | — | — |
| `Li₆PS₅Cl_3328` | `3,328` | `173,824` | `8` | **`0.0841`** | `1.52×` | `172.4×` | `0.1092` (`0.79 ns/d`) | **`665.7×`** | `2.25e-6` |
| `AgPd_8192` | `8,192` | `553,856` | `8` | **`0.1757`** | `1.68×` | — | — | — | — |
| `AgPd_16385` | `16,385` | `1,107,844` | `8` | **`0.2951`** | `1.88×` | **`264.3×`** | — | — | — |

**Multi-Replica Batched Zero-COM MD (`CUDA v14_batch_md`, `Li₆PS₅Cl_416` Ladder & Wave 10 Peak)**:
- Cross-replica isolation error `6.08e-6 eV/Å`, `dw_e0e1 == 0.0`, 8-rep NVE drift `8.97e-6 eV/at/ps`, on-GPU Zero-COM drift `2.59e-6 Å`, `1` graph capture across `170` rebuilds.

| Replicas `R` | Total Atoms `N_tot` | `APB` | Batch Step (`ms`) | Eff. `ms/rep·step` | Aggregate Throughput | Speedup vs LAMMPS |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `416` | `2` | `0.0400` | `0.04002` | `2,159.0 ns/day` | `1,816.7×` |
| `4` | `1,664` | `4` | `0.0626` | `0.01565` | `5,520.4 ns/day` | `4,645.0×` |
| `8` | `3,328` | `4` | `0.1046` | `0.01307` | `6,608.4 ns/day` | `5,560.5×` |
| `16` | `6,656` | `8` | `0.1543` | `0.00964` | `8,958.5 ns/day` | `7,538.0×` |
| `24` | `9,984` | `8` | `0.1977` | `0.00824` | `10,486.7 ns/day` | `8,823.8×` |
| `32` (`Li₆PS₅Cl` bench) | `13,312` | `8` | `0.2492` | `0.00779` | `11,095.3 ns/day` | `9,336.0×` |
| `32` (`Wave 7` `32.64 ns`) | `13,312` | `8` | — | `0.00751` | `11,511.4 ns/day` | `9,686.0×` |
| **`32` (`Wave 10` `Li₅PS₄Cl₂`)** | **`13,312`** | **`8`** | — | **`0.00707`** | **`12,214.6 ns/day` (`12.21 µs/d`)** | **`10,278.0×`** |

### 4.2 Pure-IEEE-FP32 Native Training Evolution (`v7 → v12 → v22`)

Every version enforces `allow_tf32=False` (pure IEEE FP32) and 200-step trajectory parity (`conv_ratio = 0.999988–1.000000`).
Historical `v9..v21` checkpoints remain in Git history; production `engines/nvidia_cuda/dpa4c_v22_train_engine.py` consolidates the final winning stack.

| Version | Key Architectural Breakthrough | Launches / Step | `A08 (B=16)` | `Li₆PS₅Cl (B=8)` | `Li₆PS₅Cl (B=32)` | Real `5k` PBEsol FT Wall | Evidence Receipt |
|---|---|---:|---:|---:|---:|---:|---|
| `v7` (Inductor) | TorchInductor + `CUDAFusedAdam17` | `—` | `0.643 ms` (`27.8×`) | `0.760 ms` (`22.2×`) | `1.294 ms` | `~96.2 s` (`v0`) | [swarm_a_nvidia_v6_train.json](../evidence/swarm_a_nvidia_v6_train.json) |
| `v12` | Native CUDA FittingNet + Zero-cuBLAS Readout (`custom_op`) | `266–270` | `0.4216 ms` (`52.24×`) | `0.6019 ms` (`36.80×`) | `1.2876 ms` (`20.35×`) | `68.7 s` | [swarm_a_nvidia_v12_train.json](../evidence/swarm_a_nvidia_v12_train.json) |
| `v14` | Native CUDA Wigner-3j self-adjoint Readout 2nd-order Bwd | `104–110` | `0.2640 ms` (`62.76×`) | `0.3507 ms` (`62.99×`) | `0.6614 ms` (`38.63×`) | — | [swarm_a_nvidia_v14_train.json](../evidence/swarm_a_nvidia_v14_train.json) |
| `v15` | 120-CTA `CUDAFusedAdam17Direct` (`2.2 µs`) + 2D SMEM FitNet WGrad | `78–80` | `0.2022 ms` (`81.78×`) | `0.2783 ms` (`79.15×`) | `0.5983 ms` (`42.25×`) | — | [swarm_a_nvidia_v15_train.json](../evidence/swarm_a_nvidia_v15_train.json) |
| `v16` | Zero-cuBLAS `H_TILE=8 LDS.128` register-tiled RadMLP WGrad (`0B` spill) | `62–63` | `0.1802 ms` (`91.82×`) | `0.2299 ms` (`103.25×`) | `0.4135 ms` (`63.78×`) | — | [swarm_a_nvidia_v16_train.json](../evidence/swarm_a_nvidia_v16_train.json) |
| `v17` | 100% Native CUDA (0 Triton / Autograd / cuBLAS / JIT) + multi-stream DAG | `25–26` | `0.1648 ms` (`104.68×`) | `0.1874 ms` (`117.22×`) | `0.3017 ms` (`83.58×`) | `1.25 s` | [swarm_a_nvidia_v17_train.json](../evidence/swarm_a_nvidia_v17_train.json) |
| `v18 / v18.1` | Zero-`cudaMemsetAsync` 128-CTA transpose+zero (`<3 µs`) + L2 RBF cache | `14` | `0.1361 ms` (`133.81×`) | `0.1676 ms` (`136.65×`) | `0.3285 ms` (`77.19×`) | `1.143 s` | [swarm_a_nvidia_v18_train.json](../evidence/swarm_a_nvidia_v18_train.json) |
| `v19` | Wave-quantized 12-kernel fused 2nd-bwd + zero-copy device scheduler | `12–14` | `0.1354 ms` (`121.26×`) | `0.1674 ms` (`131.07×`) | `0.3284 ms` (`76.63×`) | `0.898 s` (`0.017+0.881`) | [swarm_a_nvidia_v19_train.json](../evidence/swarm_a_nvidia_v19_train.json) |
| `v20` | Blackwell `128 MiB` L2 RBF cache unlock + `0B` spill SMEM Readout | `12–14` | `0.1416 ms` (`116.87×`) | `0.1752 ms` (`126.61×`) | `0.2950 ms` (`86.49×`) | `0.892 s` | [swarm_a_nvidia_v20_train.json](../evidence/swarm_a_nvidia_v20_train.json) |
| `v21` | 4-lane/atom register Readout + 768-thread PairFiLM Bwd + adaptive Edge Bwd | `12–14` | `0.1353 ms` (`123.34×`) | `0.1598 ms` (`138.83×`) | `0.2715 ms` (`93.61×`) | `0.809 s` | [swarm_a_nvidia_v21_train.json](../evidence/swarm_a_nvidia_v21_train.json) |
| **`v22` (Prod)** | **`k_ro_bwd_adj_v22_4lane` (`5.0 KiB` SMEM, `4×` occ.) + `k_edge_bwd_v22_lowsmem_pf` (`0B` spill)** | **`14`** | **`0.1308 ms` (`140.61×`)** | **`0.1598 ms` (`149.28×`)** | **`0.2670 ms` (`99.48×`)** | **`0.809 s` (`84.9×` vs v12 / `118.9×` vs v0)** | [swarm_a_nvidia_v22_train.json](../evidence/swarm_a_nvidia_v22_train.json) |

---

## 5. Swarm A Evolution: Huawei Ascend 910C & 910B4 (`v0 → v8_AscendC` & `6 → 16` Chem)

### 5.1 Ascend 910C (`Ascend910_9382`, CANN 9.2.0) — Launch Collapse, Scale Crossover & Decoupling Proof

- **Launch Collapse**: Real `torch_npu.profiler` confirms `v8_AscendC` collapses **`913 → 2` kernel launches/step (`456.5×` reduction)** ([swarm_a_v8_flame_and_md_demo.json](../evidence/swarm_a_v8_flame_and_md_demo.json)).
- **Peak Speedups**: `A08-S (256)` = `0.736 ms` (`28.71×` / `98.75×` LAMMPS); `Li₆PS₅Cl (416)` = `1.085 ms` (`18.97×` / `67.01×` LAMMPS); `v6_train` = `5.29×` ([v8](../evidence/swarm_a_ascend_v8_ascendc.json), [v6_train](../evidence/swarm_a_ascend_v6_train.json)).
- **4-Arm Dual-RSI Ablation**: Full Dual-RSI beats cold-start search by **`6.06×`** E2E MD throughput (`50% → 100%` valid hit rate) ([ablation](../evidence/dual_rsi_4arm_arch_ablation_ascend.json)).
- **MAP-Elites Scale Crossover**: At `N = 3,328`, AI Cube `v6_half_edge` (`7.44 ms`) edges out AIV-only `v8` (`7.889 ms`), proving QD routing necessity ([crossover](../evidence/swarm_a_scale_crossover_ascend.json)).
- **Weight-Agnostic Proof**: Same `libdpa4c_v8_ascendc.so` (`0` recompiles) across 3 checkpoints yields **`R = 0.9960–1.0058`** (mean `0.9998`, `max|ΔF| ≤ 9.42e-6`, `dw=0.0`) ([v2 receipt](../evidence/swarm_b_v2_evoscientist_campaign.json)).

### 5.2 Ascend 910B4 (CANN 9.0.0 Pure `libascendcl.so`, Zero `torch_npu`) — `6 → 16` Chemistry Progression

A single `libdpa4c_v8_ascendc.so` (`0` recompiles) + `libadam_fused17.so` (`19.3 µs/step`, `1.70e-8` vs FP64) invoked over `libascendcl.so` verified **`16/16` chemistries (`10` classes + `2` interfaces, `21` elements)** and **`14×` 1,000-step NVE MD runs** (`dw=0.0`):

| Milestone Stage | Chemistries / Classes | Cumulative NVE Runs | Key Additions | Evidence Receipt |
|---|---:|---:|---|---|
| **Stage 1: Live Bench & Core NVE** | `4` scales + Adam17 | `2` (`A08-S`, `Li416`) | `A08-S` NVE `1.49e-7`, `Li416` NVE `3.12e-7 eV/at/ps` | [ascend_910b4_cann9_live_verify.json](../evidence/ascend_910b4_cann9_live_verify.json), [ascend_910b4_v8_live_bench.json](../evidence/ascend_910b4_v8_live_bench.json), [ascend_910b4_v8_live_nve_md.json](../evidence/ascend_910b4_v8_live_nve_md.json) |
| **Stage 2: 6-Class Generalization** | `6` / `6` classes | `2` | Added `LGPS`, `LLZO`, `NASICON Na⁺`, `Na₃PS₄-Cl` | [ascend_910b4_v8_6class_generalization.json](../evidence/ascend_910b4_v8_6class_generalization.json) |
| **Stage 3: 7-Class + Na⁺/Halide NVE** | `7` / `7` classes | `5` | Added `Li₃YCl₆` + 3 frontier 1k-step NVE (`NASICON`, `Na₃PS₄-Cl`, `Li₃YCl₆`) | [ascend_910b4_v8_7class_and_na_nve.json](../evidence/ascend_910b4_v8_7class_and_na_nve.json) |
| **Stage 4: 11 Chem / 8 Classes** | `11` / `8` classes | `9` | Added `hcp/ccp-Li₃YBr₆`, `Ta-LLZTO` (`5` elem), `Li₃OCl` + 4 NVE | [ascend_910b4_v8_11chem_8class.json](../evidence/ascend_910b4_v8_11chem_8class.json) |
| **Stage 5: 13 Chem + 6-Elem Interface** | `13` / `9` + `1` iface | `11` | Added `LATP`, `LGPS\|ccp-Li₃YBr₆` (`T_act=6`, NVE `1.15e-6`) | [ascend_910b4_v8_13chem_9class_interface.json](../evidence/ascend_910b4_v8_13chem_9class_interface.json) |
| **Stage 6: 16/16 Full-Cell 21 Elem** | **`16` / `10` + `2` ifaces** | **`14`** | Added `ccp-Li₃InCl₆`, `ccp-Li₃ScCl₆`, `LiCoO₂\|ccp-Li₃InCl₆` (NVE `1.08e-7`) | [ascend_910b4_v8_16chem_21elem.json](../evidence/ascend_910b4_v8_16chem_21elem.json) |

**Complete `16/16` Ascend 910B4 Pure-ACL Verification Matrix (`0` Recompiles, `dw_e0e1 == 0.0` on All `16/16`)**:

| # | Class / Interface | Formula | Atoms `N` | `T_act` | Edges `E` | Pure-ACL (`ms`) | FP64 FD Max Err (`eV/Å`) | 1,000-Step NVE Drift (`eV/at/ps`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Class #1 Argyrodite | `Li₆PS₅Cl` | `416` | `4` | `20,306` | `1.3798` | `1.80e-08` | `3.12e-07` (`live_nve`) |
| 2 | Class #2 Liquid Alloy | `Ag₅₀Pd₅₀` | `256` | `2` | `12,890` | `0.8721` | `2.46e-08` | `1.49e-07` (`A08-S`) |
| 3 | Class #3 LGPS (1D) | `Li₁₀GeP₂S₁₂` | `400` | `4` | `18,716` | `1.2624` | `1.52e-08` | — |
| 4 | Class #4 Garnet Oxide | `Li₇La₃Zr₂O₁₂` | `384` | `4` | `30,950` | `1.3659` | `3.55e-08` | — |
| 5 | Class #4b Ta-LLZTO | `Li₆.₂₅La₃Zr₁.₂₅Ta₀.₇₅O₁₂` | `372` | `5` | `29,124` | `1.3512` | `2.13e-08` | `2.87e-08` |
| 6 | Class #5 NASICON (`Na⁺`) | `Na₃Zr₂Si₂PO₁₂` | `480` | `5` | `34,276` | `1.6004` | `1.77e-08` | `7.91e-04` |
| 7 | Class #6 Sulfide `Na⁺` | `Na₂.₅PS₃.₅Cl₀.₅` | `405` | `4` | `15,082` | `1.3240` | `6.01e-09` | `3.08e-04` |
| 8 | Class #7 Halide (`hcp`) | `hcp-Li₃YCl₆` | `360` | `3` | `13,962` | `1.1028` | `1.61e-08` | `1.57e-04` |
| 9 | Class #7b Halide (`hcp`) | `hcp-Li₃YBr₆` | `360` | `3` | `11,042` | `1.0845` | `1.56e-08` | `4.96e-09` |
| 10 | Class #7c Halide (`ccp`) | `ccp-Li₃YBr₆` | `360` | `3` | `9,634` | `1.0757` | `4.15e-08` | `5.64e-04` |
| 11 | Class #8 Antiperovskite | `Li₃OCl` | `320` | `3` | `23,662` | `1.0998` | `1.37e-08` | `1.12e-05` |
| 12 | Class #9 Oxide Phosphate | `Li₁.₃₃Al₀.₃₃Ti₁.₆₇(PO₄)₃` | `440` | `5` | `32,936` | `1.4937` | `2.29e-08` | `1.32e-04` |
| 13 | Interface #1 (6-Elem) | `LGPS \| ccp-Li₃YBr₆` | `380` | `6` | `13,412` | `1.2007` | `3.33e-08` | `1.15e-06` |
| 14 | Class #10 Halide (`In`) | `ccp-Li₃InCl₆` | `320` | `3` | `14,796` | `0.9981` | `1.76e-08` | `2.63e-06` |
| 15 | Class #10 Halide (`Sc`) | `ccp-Li₃ScCl₆` | `320` | `3` | `14,826` | `0.9928` | `1.84e-08` | `2.63e-07` |
| 16 | Interface #2 (Cathode) | `LiCoO₂ \| ccp-Li₃InCl₆` | `376` | `5` | `25,506` | `1.3405` | `2.10e-08` | **`1.08e-07`** |

---

## 6. Swarm A Origin Knowledge Seed: Moore Threads MTT S5000 (`MUSA`)

- **Verified Cloud Milestone** ([replay_s5000.json](../evidence/replay_s5000.json)): Evolved `1× → 141.4925×` (`Attempt #174184`, `T = 612.12×`, `I = 32.71×`, `app = 95.30`, `dw = 0.0`).
- **Cross-Chip Transfer**: Distilled `14` `OPT-*` rules and `6` `KILL-*` guardrails (`KILL-001` spin barriers, `KILL-003` naive BF16, `KILL-006` register spills) into `knowledge/evokernel_kb_v1.json`.
