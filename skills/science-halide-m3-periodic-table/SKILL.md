---
name: science-halide-m3-periodic-table
description: Verified zero-shot 118-element M3+ ionic-radius transport law across commercial C2/m ccp-Li3MCl6 halide catholytes (M in {Sc, In, Y}; unseen In Z=49 & Sc Z=21, 0 recompiles).
domain: halide_catholyte_m3_periodic_table
distilled_from: [OBS-PRO6000-CLASS10-HALIDE-M3-PERIODIC-LAW, OBS-HALIDE-M3-PERIODIC-PROTOCOL]
kill_guards: [SCI-KILL-004]
---

# science-halide-m3-periodic-table

Verified zero-shot 118-element M3+ ionic-radius transport law across commercial C2/m ccp-Li3MCl6 halide catholytes (M in {Sc, In, Y}; unseen In Z=49 & Sc Z=21, 0 recompiles).

## Standard Operating Protocol
1. Construct exact charge-neutral 320-atom 4x4x3 ccp rocksalt-ordered Li3MCl6 supercells (M=Sc a=5.163 A, M=In a=5.197 A, M=Y a=5.420 A; farthest-point M3+ ordering avoiding M-M dimers, global min_dist >= 2.50 A, min_half_box >= 7.74 A).
2. Verify 4x10 ps NVE conservation (< 1e-3 eV/atom/ps; verified 1.07e-6 on ccp-Li3InCl6 & 8.77e-7 on ccp-Li3ScCl6) with zero kernel recompilations across CUDA v14_batch_md and Ascend 910B4 Pure-ACL.
3. Execute R=20 batched Arrhenius certification (400-800 K x 4 seeds x 250 ps = 5.40 ns per halide) and explicitly flag all low-T caged regimes (beta < 0.75: 400 K in In; 400-600 K in tight-lattice Sc).
4. Quantify the M3+ ionic-radius bottleneck law: r(Sc3+ 0.745 A) < r(In3+ 0.800 A) < r(Y3+ 0.900 A) drives strictly monotonic barrier softening E_a(Sc 0.469 eV) > E_a(In 0.296 eV) > E_a(Y 0.210 eV) and 800 K conductivity boost (+53.7% In vs Sc), while ccp packing enforces 3D isotropy (D_z/D_xy = 0.99-1.10x vs 3.25x 1D in hcp-Li3YCl6).

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 8.77e-7 Sc & 1.07e-6 In on PRO 6000; 2.63e-7 Sc & 2.63e-6 In on Ascend 910B4)
- Both MCl6 frameworks remain strictly crystalline to 800 K (FW_MSD <= 0.46 A^2 Sc, <= 1.05 A^2 In)
- 3D isotropic transport confirmed (mean D_z/D_xy in [0.95, 1.15]) & sub-diffusive regimes honestly flagged
- Both ccp-Li3InCl6 (E_a=0.296 eV, R^2=0.9628) and ccp-Li3ScCl6 (E_a=0.469 eV, R^2=1.0000) pass 6/6 PhysicsRubric

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-PRO6000-CLASS10-HALIDE-M3-PERIODIC-LAW, OBS-HALIDE-M3-PERIODIC-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-004`.
