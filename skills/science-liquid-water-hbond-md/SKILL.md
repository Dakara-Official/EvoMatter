---
name: science-liquid-water-hbond-md
description: Cross-domain closed-loop iterative FT <-> MD convergence protocol for covalent hydrogen-bonded liquid water (Official DeepModeling H2O-PBE0TS-MD real DFT; Element #22 H Z=1, 0 kernel recompilations).
domain: molecular_liquid_water_hbond
distilled_from: [SCI-OBS-057, SCI-OBS-059]
kill_guards: [SCI-KILL-012, SCI-KILL-004]
---

# science-liquid-water-hbond-md

Cross-domain closed-loop iterative FT <-> MD convergence protocol for covalent hydrogen-bonded liquid water (Official DeepModeling H2O-PBE0TS-MD real DFT; Element #22 H Z=1, 0 kernel recompilations).

## Standard Operating Protocol
1. Tile 64-H2O periodic liquid box (L=12.445 A) to exact 2x2x2 supercell (1,536 atoms = 512 H2O, L=24.89 A >> 2*r_skin) so BatchedCUDAv14MDSimulator executes with zero minimum-image aliasing and 0 kernel recompilations across unseen H (Z=1).
2. Enforce light-hydrogen timestep discipline (dt = 0.5 fs for m_H = 1.008 amu) with Zero-COM BAOAB NVT & Velocity-Verlet NVE.
3. Run Iter 0 zero-shot baseline -> Iter 1 minimal 12-frame cold-start -> Iter 2..k unsupervised Bootstrap Committee QBC retrieval from the 240-frame real PBE0+TS DFT pool (80-frame data_3 strictly held out) using sub-second CUDA v22_train.
4. Certify ALL 4 Liquid-Water Target MD Gates before auto-early-stop: (W1) held-out F-RMSE < 48 meV/A & E-RMSE(sh) < 2.0 meV/at, (W2) 0.0% O-H covalent bond breaking & 100.0% intact H2O (d_OH in [0.94, 1.03] A), (W3) physical tetrahedral H-bond g_OO(r) (r1 in [2.62, 2.92] A, g1 in [2.1, 3.9], r_min in [3.05, 3.75] A), and (W4) NVE < 1e-4 eV/at/ps + liquid D_H2O + on-trajectory sigma_F(MD) < 35 meV/A.

## Mandatory Physics Acceptance Rubric
- 0.0% O-H covalent bond dissociation and 100.0% intact H2O molecules across all 512-molecule 300 K MD trajectories
- Physical liquid water hydrogen-bond RDF g_OO(r) reproduced (first peak r1 ~ 2.75-2.80 A, g1 ~ 2.6-3.3, first min ~ 3.3-3.5 A)
- NVE energy conservation < 1e-4 eV/atom/ps at dt=0.5 fs & finite liquid self-diffusion D_H2O
- On-trajectory committee uncertainty sigma_F(MD) < 35 meV/A with weight-agnostic retention R ~ 1.00 (0 recompilations)

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `SCI-OBS-057, SCI-OBS-059`.
- Embedded negative-lesson guards: `SCI-KILL-012, SCI-KILL-004`.
