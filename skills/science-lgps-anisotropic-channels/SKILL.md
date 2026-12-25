---
name: science-lgps-anisotropic-channels
description: Verified zero-shot 118-element anisotropic 1D c-axis vs 2D ab-plane Li+ superionic channel protocol for tetragonal LGPS (Li10GeP2S12, P4_2/nmc).
domain: tetragonal_superionic_lgps
distilled_from: [OBS-PRO6000-LGPS-ANISO, OBS-LGPS-ANISO-PROTOCOL]
kill_guards: [SCI-KILL-001, SCI-KILL-004]
---

# science-lgps-anisotropic-channels

Verified zero-shot 118-element anisotropic 1D c-axis vs 2D ab-plane Li+ superionic channel protocol for tetragonal LGPS (Li10GeP2S12, P4_2/nmc).

## Standard Operating Protocol
1. Construct exact P4_2/nmc (No. 137) tetragonal Li10GeP2S12 supercell (2x2x2 = 400 atoms; Ge-S=2.16 A, P-S=2.07 A, S-S > 3.3 A, global min_dist > 2.0 A).
2. Zero-shot deploy universal 118-element DPA4C-Nano on Swarm-A CUDA v13 (0 kernel recompilations across unseen Ge Z=32) with exact Zero-COM Langevin projection.
3. Pass 10 ps NVE energy conservation audit (< 1e-3 eV/atom/ps) before NVT production sweeps across 400-700 K (3 independent seeds/T).
4. Decompose framework-COM-referenced Li+ MSD into 1D c-axis D_z = slope(MSD_z)/2 and 2D ab-plane D_xy = slope(MSD_xy)/4 to quantify anisotropy D_z/D_xy.
5. Fit directional Arrhenius E_a(3D), E_a(1D c-axis), and E_a(2D ab-plane) strictly on diffusive temperatures (beta >= 0.75) and certify 6/6 PhysicsRubric.

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 1.02e-6 eV/atom/ps at 600 K)
- GeS4 + PS4 tetragonal framework remains strictly crystalline (FW_MSD < 0.5 A^2)
- Directional channel anisotropy D_z / D_xy > 1.5x reproduced consistently across 400-700 K
- Sub-diffusive temperatures (beta < 0.75) explicitly flagged and excluded from Arrhenius fit

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T03:51:05Z`.
- Supporting observations: `OBS-PRO6000-LGPS-ANISO, OBS-LGPS-ANISO-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-001, SCI-KILL-004`.
