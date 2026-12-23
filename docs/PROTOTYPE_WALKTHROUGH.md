# EvoMatter Prototype Walkthrough (Hackbridge × neXus 2027 · Track 03)

> **Status**: Working end-to-end prototype (`雏形`) ready for team review (kept local — not yet pushed to GitHub per team plan).

## 1. Core Thesis
**EvoMatter** couples two Recursive Self-Improvement (RSI) agent swarms on top of our verified **DPA4C (118-element)** MLIP engine:

1. **Swarm A — AI Infra Engine Evolution** (*Humanize2 × KDA² × Kernaut × EvoKernel*, formalized in [DUAL_RSI_ARCHITECTURE_SPEC.md](DUAL_RSI_ARCHITECTURE_SPEC.md)):
   - Seeds an **EvoKernel** stage-aware value memory (`q_draft` vs `q_refine` + empirical **Kill Ledger**, **22 verified entries**) from our official **`141.4925×` Moore Threads MTT S5000** cloud run (`Attempt #174184`) and live **Huawei Ascend 910** synthesis.
   - Synthesizes **Native Ascend C `v8_AscendC`** (`dpa4c_v8_ascendc.asc`): collapses **`913` PyTorch ACLNN kernels → `2` UB-resident Ascend C kernels** (`456.5×` launch cut, real CANN profiler verified!), reaching **`28.71×` on A08-S (`98.75×` vs LAMMPS)**, **`18.97×` on `Li₆PS₅Cl_416` (`67.0×` vs LAMMPS)**, **`66.36×` on `52`-atom**, and **`157.3×` on `OddN_13`**, plus **`v6_half_edge` (`7.44 ms`)** winning at `N=3,328` (proving MAP-Elites QD multi-scale routing!) and **`v6_train` (`5.29×`)** Native Ascend C All-17 Fused Adam (`2.38e-7` 5-step parity).
   - Prepares full custom **OpenAI Triton Fwd+Bwd + CUDAGraph** suite (`engines/nvidia_cuda/triton_dpa4c_kernel.py` + `swarm_a_nvidia_triton_bench.py`) via headless `google-colab-cli`.
   - Enforces an **Immutable KDA² 6-Gate Anti-Reward-Hacking Verifier** (`dw_e0e1 == 0.0`, `Gate-3 < 1.2e-5`, `max|ΔF| < 1e-5`, 1,000-step NVE drift `1.314e-05 eV/atom/ps`) and maintains **41 verified Kernaut QD Elites** + **L3 Meta-Evolution** (`v1.0 → v2.0 → v3.0 → v4.0_coupled_ascendc_dual` + `v4.1` mandatory auto-rollback), validated by a **Live 4-Arm Dual-RSI Architecture Ablation (`6.06×` vs Arch-1 Cold)**.

2. **Swarm B — Autonomous Material Science Discovery (`981 ps` Total Real MD on Ascend 910)**:
   - **Public Flagship (`Li₆PS₅Cl` Solid-State Battery Electrolyte — *"Why do phones drain fast in winter?"*)**:
     - Deep-finetunes DPA4C for 5,000 steps (`198.1 s`) on real **Zenodo 18902499 PBEsol DFT** (`Li₆PS₅Cl`, `Li₅PS₄Cl₂`, `Li₇PS₆` — 28,100 frames): Test F-RMSE drops **`156.59 → 69.12 meV/Å` (`↓2.27×`)**, E-RMSE **`3.210 meV/atom`** (`1.777` shifted), **Speedup Retention `R = 1.029`**.
     - Runs a **3-Round Autonomous Loop (`R1 2 ps → R2 6 ps → R3 30 ps × 3 seeds`, `540 ps` total)** across 6 temperatures (`250–700 K`): diffusive `300–700 K` Arrhenius **`R² = 0.9801`, `Eₐ = 0.130 eV`**, Van Hove `G_s(r, 10 ps)` hops `> 2.5 Å` rising `2.8% → 48.7%`.
     - Runs **`297 ps` 3-Phase Halide-Doping Study (`v8_AscendC`, `1` graph capture)**: `Li₇PS₆ → Li₆PS₅Cl → Li₅PS₄Cl₂` boosts $D_{\mathrm{Li}}$ **`+29%` at `600 K`** and **`+34%` at `500 K`** (`+50–124%` inter-cage hops) while framework stays crystalline (`< 1.04 Å²`).
     - Fixed **20s Same-Budget Demo**: `v8_AscendC` achieves **`10.2 ps` (`3 seeds × 3.4 ps`) in `18.67 s`** with `512` neighbor rebuilds and **`0` recaptures**.
   - **Expert Flagship (Melt-Quench Liquid `AgPd` Alloy `A08` @ `2000 K`)**:
     - True melt-quench (`3500 K → 2000 K`) + `16 ps × 3 seeds` (`144 ps` total) across `25% / 50% / 75% Ag`, measuring true liquid $D_{\mathrm{Ag}}, D_{\mathrm{Pd}} \sim 1.5\text{–}2.5 \times 10^{-5}\;\mathrm{cm}^2/\mathrm{s}$ (`MSD = 17–22 Å²`) and partial RDFs $g(r)$.

---

## 2. Launching the Apple-Minimalist 5-Page 3D Web App

Zero `npm install` required (uses built-in Node.js HTTP + custom offline 60-FPS 3D Canvas renderer + SVG scientific charts):

```powershell
node C:\Users\dakara\Desktop\neXus-2027\evomatter\web\server.mjs
```
Then open **`http://127.0.0.1:8787`** in any browser:
- **01 · Home**: Rotating 3D `Li₆PS₅Cl` crystal + prompt bar + KPI tiles (`141.49×` S5000, `28.71×` Ascend `v8_AscendC`, `R²=0.980` Arrhenius, `41` Elites / `22` KB).
- **02 · Research**: Apple Configurator material/hardware selector + live EvoKernel KB retrieval + real Swarm B 3-round (`2 ps → 6 ps → 30 ps`) 6-T escalation table.
- **03 · Swarm**: Clickable Dual-Swarm SVG architecture + Live **4-Arm Dual-RSI Architecture Ablation (`6.06×`)** + 3-Arm KB Transfer Ablation + L3 Meta-Evolution (`v1→v4` + rollback) + `72`-event `events.jsonl` stream.
- **04 · Laboratory**: Synchronized dual 3D atomic trajectory player (`Li₆PS₅Cl` interactive `250 K` vs `300–700 K` selector & `2000 K` Melt-Quench `AgPd`) + synced MSD + Arrhenius $E_a$ / partial RDF + **Van Hove $G_s(r, 10\,\text{ps})$** + 3-column **20s Same-Budget (`v0 → v5 → v8_AscendC 10.2 ps`)** + **`297 ps` 3-Phase Halide-Doping (`500 K & 600 K`)**.
- **05 · Evolution**: 3-chip fleet cards + MTT S5000 Time Machine (`1× → 141.49×`) + **Real CANN Profiler Flame-Chart (`913 → 2` kernels)** + **Multi-Scale Crossover (`v8_AscendC` vs `v6_half_edge` @ `N=3,328`)** + Full Ascend ABBA Ladder + KDA² 6-Gate Scorecard + 41 QD Elites + 22 KB entries + `ALL LIVE AUDITS GREEN` Compare Audit.

---

## 3. Running Headless NVIDIA Colab GPU (`H100` / `G4 PRO 6000` / `A100`)

Once no external Colab GPU session (e.g. `infini-g4`) is occupying the account slot, execute one command from PowerShell:

```powershell
node C:\Users\dakara\Desktop\neXus-2027\evomatter\scripts\run_colab_h100.mjs
```

- Automatically checks `colab sessions` and defers politely if an external GPU session is active (hard-isolated to `evomatter-*` session prefix).
- Uploads a compact `260 KB` self-contained bundle, executes the exact same `swarm_a_bench.py` KDA² 6-Gate + 4-Leg ABBA ladder on CUDA (`v0 → v1_analytic → v2_inductor → v3_cudagraph_fp32/bf16`), saves `evidence/swarm_a_nvidia_v3_full.json`, and tears down the VM immediately in `finally`.
