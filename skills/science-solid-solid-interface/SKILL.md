---
name: science-solid-solid-interface
description: Verified zero-shot 6-element solid-solid heterojunction interface protocol (LGPS | ccp-Li3YBr6, 1.75% epitaxial strain) quantifying cross-interface Li+ percolation and thermal degradation ceilings.
domain: solid_solid_heterojunction_interface
distilled_from: [OBS-PRO6000-INTERFACE-LGPS-LYB-6ELEM, OBS-INTERFACE-HETEROJUNCTION-PROTOCOL, OBS-ASCEND-910B4-13CHEM-9CLASS-INTERFACE, OBS-ASCEND-910B4-16CHEM-21ELEM-14NVE]
kill_guards: [SCI-KILL-007, SCI-KILL-004]
---

# science-solid-solid-interface

Verified zero-shot 6-element solid-solid heterojunction interface protocol (LGPS | ccp-Li3YBr6, 1.75% epitaxial strain) quantifying cross-interface Li+ percolation and thermal degradation ceilings.

## Standard Operating Protocol
1. Construct a coherent near-zero-strain epitaxial bilayer (LGPS 2x2x1 | ccp-Li3YBr6 3x3x3, 1.75% xy mismatch, 380 atoms, T_act=6, 2.4 A vdW contact spacing, global min_dist > 1.8 A).
2. Pass 4x10 ps NVE audit (< 1e-3 eV/atom/ps; verified 1.35e-6 eV/atom/ps) with zero recompilations on CUDA v14_batch_md and Ascend 910B4 Pure-ACL (T_act=6!).
3. Enforce SCI-KILL-007 Interfacial Thermal Degradation Guard: sulfide|halide interfaces undergo S2-/Br- anion intermixing & halide amorphization above ~480-500 K (FW_LYB=7.80-40.49 A^2 at 600-800 K); bound solid-state interfacial MD strictly <= 480 K.
4. Track slab-resolved framework MSD (FW_LGPS & FW_LYB < 2.5 A^2), layer-resolved D_Li(sulfide) vs D_Li(halide), and direct cross-interface Li+ hopping counts across the z-boundary; certify 6/6 PhysicsRubric PASS.

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 1.35e-6 eV/atom/ps on PRO 6000 & 1.15e-6 on Ascend 910B4)
- BOTH sulfide (Ge-P-S) and halide (Y-Br) host sublattices remain crystalline (< 2.5 A^2) with zero anion intermixing
- Cross-interface Li+ ion percolation directly measured across the z-boundary (>= 30% mobile Li+ crossing)
- Interfacial thermal degradation ceiling (<= 480 K per SCI-KILL-007) strictly enforced by PhysicsRubric

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-PRO6000-INTERFACE-LGPS-LYB-6ELEM, OBS-INTERFACE-HETEROJUNCTION-PROTOCOL, OBS-ASCEND-910B4-13CHEM-9CLASS-INTERFACE, OBS-ASCEND-910B4-16CHEM-21ELEM-14NVE`.
- Embedded negative-lesson guards: `SCI-KILL-007, SCI-KILL-004`.
