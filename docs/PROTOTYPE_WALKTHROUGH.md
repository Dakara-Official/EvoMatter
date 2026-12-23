# EvoMatter Prototype Walkthrough (Hackbridge × neXus 2027 · Track 03)

> **Status**: Working end-to-end prototype (`雏形`) ready for team review (kept local — not yet pushed to GitHub per team plan).

## 1. Core Thesis
**EvoMatter** couples two Recursive Self-Improvement (RSI) agent swarms on top of our verified **DPA4C (118-element)** MLIP engine:

1. **Swarm A — AI Infra Engine Evolution** (*Humanize2 × KDA² × Kernaut × EvoKernel*):
   - Seeds an **EvoKernel** stage-aware value memory (`q_draft` vs `q_refine` + empirical **Kill Ledger**) from our official **`141.4925×` Moore Threads MTT S5000** cloud run (`Attempt #174184`).
   - Transfers hardware-agnostic & systems optimizations (`OPT-TRN-001..004`, `OPT-INF-001..004`) onto **Huawei Ascend 910** (`NPUGraph` + `torchair` + `K=10` unrolled Verlet MD) and **NVIDIA CUDA** (headless `google-colab-cli`).
   - Enforces an **Immutable KDA² 6-Gate Anti-Reward-Hacking Verifier** (dynamic salt, odd-N shape contract, fresh-tensor graph replay, cutoff & `eflag=0/1` parity, strict elementwise `max|ΔF|` & 17-parameter gradient parity, real NVE drift + 4-leg ABBA + Speedup Retention $R$).
   - Maintains a **Kernaut MAP-Elites Quality-Diversity (QD) Archive** and **L3 Meta-Evolution Engine** with mandatory rollback.

2. **Swarm B — Autonomous Material Science Discovery**:
   - **Public Flagship (`Li₆PS₅Cl` Solid-State Battery Electrolyte — *"Why do phones drain fast in winter?"*)**:
     - Converts real **Zenodo 18902499 PBEsol DFT** trajectories (`Li₆PS₅Cl`, `Li₅PS₄Cl₂`, `Li₇PS₆` — 28,100 frames) with zero external dependencies (`science/datasets/prepare_li6ps5cl.py`).
     - Evaluates Zero-Shot vs Finetuned `DPA4C` on held-out Test frames and checks **Finetuned Speedup Retention $R$**.
     - Runs a **2-Round Autonomous Experimental Loop** across `250 K / 300 K / 450 K / 600 K`: Round 1 scouts 1 seed -> `evaluate_diffusion_convergence()` detects winter sub-hopping (`MSD < 3 Å²`) & wide 95% CI -> Round 2 autonomously extends horizon & launches 3 independent seeds -> extracts Arrhenius activation energy $E_a$ and compares fixed wall-clock scientific confidence (`v0` vs `Swarm-A evolved v3`).
   - **Expert Flagship (Liquid `AgPd` Alloy `A08` Composition Response)**:
     - Runs 3-seed NVT MD at `1500 K` across `25% / 50% / 75% Ag`, computing $D_{\mathrm{Ag}}, D_{\mathrm{Pd}}$ with 95% CIs and partial radial distribution functions $g_{\mathrm{Ag-Ag}}(r), g_{\mathrm{Ag-Pd}}(r), g_{\mathrm{Pd-Pd}}(r)$.

---

## 2. Launching the Apple-Minimalist 5-Page 3D Web App

Zero `npm install` required (uses built-in Node.js HTTP + custom offline 60-FPS 3D Canvas renderer + SVG scientific charts):

```powershell
node C:\Users\dakara\Desktop\neXus-2027\evomatter\web\server.mjs
```
Then open **`http://127.0.0.1:8787`** in any browser:
- **01 · Home**: Rotating 3D `Li₆PS₅Cl` crystal + prompt bar + KPI tiles.
- **02 · Research**: Apple Configurator material/hardware selector + live EvoKernel KB retrieval + real Swarm B 2-round decision trace.
- **03 · Swarm**: Clickable Dual-Swarm SVG architecture + L3 Meta-Evolution topology diff & rollback audit + live `events.jsonl` stream.
- **04 · Laboratory**: Synchronized dual 3D atomic trajectory player (`Li₆PS₅Cl 250 K vs 600 K` & `AgPd 25% vs 75%`) + live synced MSD cursor + Arrhenius $E_a$ / partial RDF plots + Same-Budget Confidence comparison.
- **05 · Evolution**: 3-chip hardware fleet cards + MTT S5000 Time Machine (`1× → 141.49×`) + Ascend 910 4-Leg ABBA bars + KDA² 6-Gate Scorecard + Kernaut QD Archive + EvoKernel Q-value memory + Live Compare Integrity Audit.

---

## 3. Running Headless NVIDIA Colab GPU (`H100` / `G4 PRO 6000` / `A100`)

Once no external Colab GPU session (e.g. `infini-g4`) is occupying the account slot, execute one command from PowerShell:

```powershell
node C:\Users\dakara\Desktop\neXus-2027\evomatter\scripts\run_colab_h100.mjs
```

- Automatically checks `colab sessions` and defers politely if an external GPU session is active (hard-isolated to `evomatter-*` session prefix).
- Uploads a compact `260 KB` self-contained bundle, executes the exact same `swarm_a_bench.py` KDA² 6-Gate + 4-Leg ABBA ladder on CUDA (`v0 → v1_analytic → v2_inductor → v3_cudagraph_fp32/bf16`), saves `evidence/swarm_a_nvidia_v3_full.json`, and tears down the VM immediately in `finally`.
