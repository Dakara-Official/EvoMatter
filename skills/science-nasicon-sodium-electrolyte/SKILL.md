---
name: science-nasicon-sodium-electrolyte
description: Verified beyond-Lithium zero-shot 118-element Na+ superionic transport protocol for rhombohedral R-3c NASICON (Na3Zr2Si2PO12) in exact orthorhombic C-centered supercells.
domain: sodium_ion_nasicon_electrolyte
distilled_from: [OBS-PRO6000-NASICON-NA-CLASS5, OBS-NASICON-R3C-ORTHO-PROTOCOL]
kill_guards: [SCI-KILL-004, SCI-KILL-005]
---

# science-nasicon-sodium-electrolyte

Verified beyond-Lithium zero-shot 118-element Na+ superionic transport protocol for rhombohedral R-3c NASICON (Na3Zr2Si2PO12) in exact orthorhombic C-centered supercells.

## Standard Operating Protocol
1. Generate exact R-3c (No. 167, Boilot 1988) NASICON Na3Zr2Si2PO12 hexagonal unit cell (ZrO6 CN=6 2.09-2.12 A, (Si/P)O4 CN=4 1.57-1.58 A, O-O >= 2.52 A) and transform to exact orthorhombic C-centered 2x1x1 supercell (480 atoms, half-box >= 7.84 A > r_skin).
2. Zero-shot deploy universal 118-element DPA4C-Nano on Swarm-A CUDA v14_batch_md (0 recompilations across unseen Na Z=11 & Si Z=14) with on-GPU Zero-COM Langevin projection.
3. Pass 4x10 ps NVE energy conservation audit (< 1e-3 eV/atom/ps) at 700 K before batched multi-temperature NVT sweeps.
4. Run batched R=16 multi-temperature Na+ production sweep (>= 200 ps x 4 seeds across 600-900 K = 3.40 ns) to avoid short-horizon oxide/silicate rare-hop bias (SCI-KILL-005).
5. Measure framework-COM-referenced Na+ diffusivity D_Na(T), sigma_Na(T), 3D/directional D_z/D_xy, Zr-Si-P-O framework crystallinity (FW_MSD < 0.5 A^2), and certify 6/6 PhysicsRubric.

## Mandatory Physics Acceptance Rubric
- NVE energy conservation drift < 1e-3 eV/atom/ps @ 700 K
- ZrO6 + (Si/P)O4 covalent oxide-silicate framework remains crystalline (FW_MSD < 0.5 A^2 up to 900 K)
- Charge neutrality strictly verified (Na3Zr2Si2PO12 net formal charge == 0) with 0 atomic clashes
- All temperatures reported with 4 independent seeds, 95% CI, diffusive slope beta, and Arrhenius R^2

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-PRO6000-NASICON-NA-CLASS5, OBS-NASICON-R3C-ORTHO-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-004, SCI-KILL-005`.
