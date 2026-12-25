---
name: science-garnet-oxide-electrolyte
description: Verified zero-shot 118-element 3D-isotropic oxide garnet (cubic Ia-3d LLZO Li7La3Zr2O12) batched multi-replica MD protocol with autonomous PhysicsRubric R1->R2 horizon self-correction.
domain: cubic_oxide_garnet_electrolyte
distilled_from: [OBS-PRO6000-LLZO-GARNET-R2, OBS-LLZO-RUBRIC-ESCALATION-PROTOCOL, OBS-PRO6000-LLZTO-TA-VOLCANO]
kill_guards: [SCI-KILL-005, SCI-KILL-001, SCI-KILL-004]
---

# science-garnet-oxide-electrolyte

Verified zero-shot 118-element 3D-isotropic oxide garnet (cubic Ia-3d LLZO Li7La3Zr2O12) batched multi-replica MD protocol with autonomous PhysicsRubric R1->R2 horizon self-correction.

## Standard Operating Protocol
1. Construct exact Ia-3d (No. 230) cubic garnet Li7La3Zr2O12 supercell (384 atoms; Zr-O=2.10 A, La-O=2.53 A, Li-O=1.93 A, global min_dist > 1.90 A).
2. Zero-shot deploy universal 118-element DPA4C-Nano on Swarm-A CUDA v14_batch_md (0 recompilations across unseen La Z=57, Zr Z=40, O Z=8) with exact on-GPU Zero-COM Langevin projection.
3. Pass 4x10 ps NVE energy conservation audit (< 1e-3 eV/atom/ps; verified 2.13e-6 eV/atom/ps at 700 K) before batched NVT sweeps.
4. Run Round-1 scout (60 ps x 4 seeds); if independent PhysicsRubricGrader flags Arrhenius R^2 < 0.90 (P6) due to higher oxide barrier E_a ~ 0.25 eV, autonomously escalate >= 4x to 250 ps x 4 seeds across 600-1,000 K (R=20 batched replicas, 5.40 ns in ~80 s).
5. Certify 3D isotropic transport (D_z/D_xy in [0.80, 1.25], contrasting LGPS 1D c-axis ~2.8x), ultra-stiff ZrO6/LaO8 oxide crystallinity (FW_MSD < 0.25 A^2 even at 1,000 K), and Arrhenius R^2 >= 0.95 (6/6 PhysicsRubric PASS).

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 2.13e-6 eV/atom/ps @ 700 K)
- ZrO6/LaO8 oxide framework remains ultra-rigid (FW_MSD < 0.25 A^2 up to 1,000 K, >10x stiffer than sulfide argyrodite)
- 3D isotropic diffusion confirmed (mean D_z/D_xy ~ 0.98x vs LGPS 1D ~2.80x)
- Autonomous R1->R2 horizon escalation enforces Arrhenius R^2 >= 0.95 (verified E_a=0.249 eV, R^2=0.9955)

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T10:30:10Z`.
- Supporting observations: `OBS-PRO6000-LLZO-GARNET-R2, OBS-LLZO-RUBRIC-ESCALATION-PROTOCOL, OBS-PRO6000-LLZTO-TA-VOLCANO`.
- Embedded negative-lesson guards: `SCI-KILL-005, SCI-KILL-001, SCI-KILL-004`.
