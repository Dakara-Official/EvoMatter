---
name: science-halide-catholyte-lyc
description: Verified zero-shot 118-element 1D->3D cation-disorder & anisotropic transport protocol for trigonal P-3m1 halide catholyte Li3YCl6 (unseen Y Z=39).
domain: trigonal_halide_catholyte
distilled_from: [OBS-PRO6000-LI3YCL6-CLASS7-HALIDE-1D3D, OBS-LI3YCL6-P3M1-PROTOCOL, OBS-PRO6000-HALIDE-POLYMORPH-2X2]
kill_guards: [SCI-KILL-001, SCI-KILL-004]
---

# science-halide-catholyte-lyc

Verified zero-shot 118-element 1D->3D cation-disorder & anisotropic transport protocol for trigonal P-3m1 halide catholyte Li3YCl6 (unseen Y Z=39).

## Standard Operating Protocol
1. Construct exact P-3m1 (No. 164, Asano 2018, a=11.206 A, c=6.035 A) hcp-Cl Li3YCl6 in exact orthorhombic C-centered 2x1x3 supercell (360 atoms; perfect YCl6/LiCl6 CN=6 octahedra, d_M-Cl=2.632 A, min_half_box=9.05 A).
2. Screen octahedral Y3+ cation-disorder fractions (f_dis in [0, 1], prohibiting face-sharing Y-Y dimers d_YY > 3.5 A) at 600 K (4 seeds x 150 ps) on zero-shot CUDA v14_batch_md (0 recompiles across unseen Y Z=39).
3. Diagnose the 1D c-axis face-sharing octahedral channel mechanism: ordered P-3m1 exhibits strong 1D c-axis transport (D_z/D_xy = 6.04x @ 400 K -> 1.95x @ 800 K, mean 3.25x), whereas random Y3+ anti-site disorder clogs c-channels and drives a 1D->3D percolation crossover (2.44x -> 1.06x @ 600 K).
4. Pass 4x10 ps NVE conservation audit (< 1e-3 eV/atom/ps; verified 5.74e-7 eV/atom/ps @ 500 K) and certify R=20 batched Arrhenius (400-800 K x 4 seeds x 250 ps) with explicit flagging of any sub-diffusive temperatures (beta < 0.75).
5. Verify intermediate halide activation barrier (E_a = 0.2102 eV, strictly between soft sulfide ~0.13-0.15 eV and stiff oxide ~0.23-0.25 eV), rigid YCl63- framework (FW_MSD <= 0.36 A^2), and 6/6 PhysicsRubric PASS.

## Mandatory Physics Acceptance Rubric
- NVE energy conservation drift < 1e-3 eV/atom/ps (verified 5.74e-7 eV/atom/ps @ 500 K)
- YCl63- hcp-Cl framework remains crystalline (FW_MSD <= 0.36 A^2 up to 800 K)
- 1D c-axis anisotropy (D_z/D_xy = 6.04x @ 400 K -> 1.95x @ 800 K) and Y-disorder 1D->3D crossover quantified
- All diffusive temperatures (beta >= 0.75) yield Arrhenius R^2 >= 0.95 (verified E_a=0.2102 eV, R^2=0.9989)

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T09:42:36Z`.
- Supporting observations: `OBS-PRO6000-LI3YCL6-CLASS7-HALIDE-1D3D, OBS-LI3YCL6-P3M1-PROTOCOL, OBS-PRO6000-HALIDE-POLYMORPH-2X2`.
- Embedded negative-lesson guards: `SCI-KILL-001, SCI-KILL-004`.
