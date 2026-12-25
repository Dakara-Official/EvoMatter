---
name: science-sulfide-sodium-electrolyte
description: Verified zero-shot 118-element aliovalent Cl-vacancy activation protocol for cubic I-43m Na3PS4 / Na_{3-x}PS_{4-x}Cl_x sulfide sodium-ion electrolytes.
domain: cubic_sulfide_sodium_electrolyte
distilled_from: [OBS-PRO6000-NA3PS4-CLASS6-CL-ACTIVATION, OBS-NA3PS4-I43M-PROTOCOL, OBS-PRO6000-219NS-10278X-ROOMTEMP-NA]
kill_guards: [SCI-KILL-004]
---

# science-sulfide-sodium-electrolyte

Verified zero-shot 118-element aliovalent Cl-vacancy activation protocol for cubic I-43m Na3PS4 / Na_{3-x}PS_{4-x}Cl_x sulfide sodium-ion electrolytes.

## Standard Operating Protocol
1. Construct exact I-43m (No. 217, a=6.9965 A, u_S=0.170) cubic Na3PS4 3x3x3 supercell (432 atoms; PS43- P-S=2.060 A, Na-S=2.857 A, net formal charge=0).
2. Verify pristine stoichiometric Na3PS4 (100% occupied 6b Na sites) is vacancy-starved/frozen (beta ~ 0), confirming aliovalent Na-vacancy activation is mandatory.
3. Introduce charge-balanced aliovalent Cl- doping (S2- + Na+ -> Cl- + V_Na', max 1 Cl per PS4 tetrahedron + farthest-point Na vacancies) across x in [0, 0.50] via zero-shot CUDA v14_batch_md (0 recompiles).
4. Run 4x10 ps NVE audit (< 1e-3 eV/atom/ps; verified 6.58e-7 eV/atom/ps) and R=20 batched Arrhenius (400-800 K x 4 seeds x 250 ps = 5.40 ns) on the top crystalline winner.
5. Verify 3D cubic isotropy (D_z/D_xy ~ 0.97x), ultra-stiff PS43- crystallinity (FW_MSD <= 0.35 A^2), lower sulfide barrier (0.145 eV) vs oxide NASICON (0.181 eV), and 6/6 PhysicsRubric PASS.

## Mandatory Physics Acceptance Rubric
- NVE energy conservation drift < 1e-3 eV/atom/ps (verified 6.58e-7 eV/atom/ps @ 500 K)
- PS43- thiophosphate framework remains strictly crystalline (FW_MSD < 0.5 A^2 up to 800 K)
- Vacancy activation jump (>3,620x conductivity boost from pristine Na3PS4 to Na2.5PS3.5Cl0.5) reproduced with 4 seeds
- 3D cubic isotropic Na+ transport (D_z/D_xy in [0.85, 1.20]) and Arrhenius R^2 >= 0.95 (verified 0.9912) certified

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T10:30:10Z`.
- Supporting observations: `OBS-PRO6000-NA3PS4-CLASS6-CL-ACTIVATION, OBS-NA3PS4-I43M-PROTOCOL, OBS-PRO6000-219NS-10278X-ROOMTEMP-NA`.
- Embedded negative-lesson guards: `SCI-KILL-004`.
