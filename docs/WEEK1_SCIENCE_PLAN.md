# EvoMatter — Week 1 Science & Verification Plan (2026-12-23 to 2026-12-29)

Goal: Eliminate the #1 technical risk first — prove end-to-end that **one unified DPA4C backbone** delivers physically rigorous, visually compelling, reproducible results on BOTH **Li₆PS₅Cl solid-state battery electrolyte** (public scenario) and **AgPd liquid alloy** (expert scenario), on **Ascend (HiDevLab)** and **NVIDIA (Google AI Ultra)**, while passing **Platform Checkpoint 1**.

---

## 0. Verified Precondition (PASSED 2026-12-23)

Direct inspection of `pretrained-dev.pt` (`sha256: f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a`):
- Full **118-element periodic table** (`ntypes = 118`, `dpa4c`, `rcut = 6.0 Å`, `channels = 8`, `lmax = 2`, `n_radial = 16`, `fitting = [96, 96, 96]` SiLU).
- All argyrodite (`Li₆PS₅Cl`) and LGPS (`Li₁₀SnP₂S₁₂`) elements have rich non-zero pretrained embeddings & atomic energy biases:
  - `Li` (`idx=2`, norm `0.8998`, bias `-1.7412 eV`)
  - `P` (`idx=14`, norm `0.8866`, bias `-7.6777 eV`)
  - `S` (`idx=15`, norm `0.9291`, bias `-4.8768 eV`)
  - `Cl` (`idx=16`, norm `0.8433`, bias `-2.7971 eV`)
  - `Sn` (`idx=49`, norm `0.6318`, bias `-3.8815 eV`)
- **Implication**: Zero model architecture rewrite needed. Our existing DPA4C PyTorch/Triton/C++ engine designs generalize directly from `AgPd` to `Li₆PS₅Cl`.

---

## 1. Public Scenario Validation: Li₆PS₅Cl Solid-State Battery ("Why do phones drain fast in winter?")

### 1.1 Dataset Source (Verified Available, CC-BY-4.0)
- **Zenodo Record `18902499`**: *Training data and models for molecular dynamics of Li6PS5Cl* (A. Poletayev, 2026, DOI `10.5281/zenodo.18902499`).
- Direct download: `https://zenodo.org/api/records/18902499/files/datasets.zip/content` (`266.2 MB`).
- **Conversion pipeline (`science/datasets/prepare_li6ps5cl.py`)**:
  1. Unpack & inspect frame counts, atom counts, lattice vectors, energy/force units (`eV`, `eV/Å`), and stress/virial availability.
  2. Split cleanly into **Train (80%) / Val (10%) / Held-out Test (10%)** by trajectory/temperature group (strictly preventing temporal leakage!).
  3. Export to standard DeepMD format (`type.raw`, `type_map.raw = Li P S Cl`, `set.000/{coord,box,energy,force}.npy`) compatible with our `dataset.py` 118-element remapper.

### 1.2 Zero-Shot vs Finetuned Accuracy Gate (Track 03 Rigor)
| Stage | Evaluation | Pass Threshold |
|---|---|---|
| **Zero-Shot DPA4C** (`pretrained-dev.pt`) | Held-out `Li₆PS₅Cl` test set E-RMSE (`meV/atom`) & F-RMSE (`meV/Å`) | Record exact baseline |
| **Finetuned DPA4C** (2k / 10k / 30k steps) | Same held-out test set + `frozen.pt2` parity (`<1e-5 eV/atom`) | Significant E/F RMSE drop vs zero-shot; F-RMSE target `< 50–80 meV/Å` & stable NVE/NVT energy conservation |

### 1.3 Temperature-Dependent Li-Ion Diffusion Experiment (Visual + Quantitative)
- **Supercell**: `2×2×2` cubic `Li₆PS₅Cl` (`~416` atoms, `192` mobile Li⁺ + rigid `PS₄³⁻`/`Cl⁻` framework — fast enough for interactive 3D rendering AND large enough for clean statistics!).
- **Temperature Ladder (Scientific + Relatable)**:
  - **250 K (-23°C, Winter cold)** — sluggish Li⁺ cage rattling, minimal long-range hopping
  - **300 K (27°C, Room temperature)** — moderate interstitial hopping
  - **450 K / 600 K (Elevated temperature)** — rapid 3D percolating Li⁺ diffusion channels (clean Arrhenius linear fit `ln(D) vs 1000/T` to extract activation energy $E_a$ in `eV` and compare against literature `~0.25–0.38 eV`!).
- **Swarm B Closed-Loop Adaptive Decision Demo**:
  - **Round 1 (Short Budget, e.g. 20 ps × 1 seed)**: At 600 K, MSD is cleanly linear (`slope ≈ 1` in log-log); at 250–300 K, `Li⁺` hopping count is low and bootstrap 95% CI on $D(T)$ is wide (`relative CI > 30%`).
  - **Swarm B Statistical Validator triggers autonomous follow-up**: Allocates remaining compute budget selectively to low-T (`250 K` & `300 K`), extending trajectory (`20 ps → 100–200 ps`) + launching `3–5` independent velocity seeds until CI narrows or explicitly reports statistical uncertainty bounds.
- **Direct Link to Swarm A (The Killer Slide)**:
  - Measure on the exact same GPU + fixed wall-clock budget (e.g. `10 min` on A100 or 910B):
    - **Unoptimized baseline engine**: achieves only short trajectory → inconclusive low-T error bar.
    - **Swarm-A evolved engine**: achieves `N×` longer trajectory + multi-seed replicates in the same `10 min` → converged Arrhenius activation energy $E_a$!

---

## 2. Expert Scenario Upgrade: AgPd Liquid Alloy (`A08`)

Build directly on the verified `neXus001-A3/hour-1216` baseline (`25% Ag` vs `50% Ag`, 40,000 steps each, single-seed `6.6%` Ag diffusion difference):
1. Expand composition grid: **25% / 50% / 75% Ag** at `1500 K` (liquid alloy, `256` atoms).
2. Run **multi-seed replicates (`seed = 42, 101, 2026`)** + **block averaging** on `MSD(t)` and `RDF g(r)` (`Ag-Ag`, `Ag-Pd`, `Pd-Pd`).
3. Demonstrate Swarm B's exact scientific reasoning: *"Single-seed difference of 6.6% was statistically indistinguishable from thermal noise → Swarm B automatically launched 3 independent seeds + 2× longer production window to resolve true composition trend with 95% confidence intervals."*

---

## 3. Infrastructure & Swarm-A Transfer Milestones (Week 1)

| Day | Deliverable | Platform |
|---|---|---|
| **Day 1–2** (`12.23–24`) | Push `evomatter/` to a new **Public GitHub repo** + link on `app.nexushk.tech/#/project` → **Auto-pass CP1**; extract `knowledge/s5000_kb_v0.json` from `DPA_token_max`; activate Google AI Ultra Colab A100/L4 & confirm HiDevLab 910B/910C SSH. | Local + GitHub |
| **Day 3–4** (`12.25–26`) | Download & convert `Li₆PS₅Cl` (`Zenodo 18902499`), verify zero-shot vs finetuned DPA4C accuracy on **A100 (Colab)** & **Ascend (HiDevLab)**, run first 250 K / 300 K / 600 K MD trajectories. | A100 + Ascend |
| **Day 5–7** (`12.27–29`) | Build `orchestrator/` MVP (event bus + git worktree isolation + native `Codex CLI` / `Claude Code` / `AGY` adapter + immutable Verifier) and run first **Arm 0 (cold) vs Arm 1 (S5000 KB transfer)** Swarm-A mini-trial on A100 & Ascend; measure **finetuned speedup retention $R$** (`pretrained` vs `AgPd` vs `Li₆PS₅Cl`). | A100 + Ascend |
