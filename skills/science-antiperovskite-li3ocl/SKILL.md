---
name: science-antiperovskite-li3ocl
description: Verified zero-shot 118-element Schottky-vacancy activation and sub-melting ceiling protocol for cubic Pm-3m antiperovskite Li3OCl (Zhao & Daemen 2012 JACS).
domain: cubic_antiperovskite_oxyhalide
distilled_from: [OBS-PRO6000-LI3OCL-CLASS8-ANTIPEROVSKITE, OBS-LI3OCL-PM3M-PROTOCOL]
kill_guards: [SCI-KILL-006, SCI-KILL-004]
---

# science-antiperovskite-li3ocl

Verified zero-shot 118-element Schottky-vacancy activation and sub-melting ceiling protocol for cubic Pm-3m antiperovskite Li3OCl (Zhao & Daemen 2012 JACS).

## Standard Operating Protocol
1. Construct exact 4x4x4 cubic Pm-3m Li3OCl supercell (320 atoms, a=3.91 A, box=15.64 A) and verify pristine stoichiometric Li3OCl is vacancy-starved/frozen (sigma=0.03 mS/cm, beta=-0.008, hops=0%).
2. Screen charge-balanced LiCl Schottky vacancy fractions (Li_{3-x}OCl_{1-x}, x in [0, 0.25]) at 800 K using zero-shot CUDA v14_batch_md (0 recompiles), enforcing FW_MSD < 1.5 A^2 to reject over-vacancy melting (x=0.25 FW=10.88 A^2).
3. Enforce SCI-KILL-006 Sub-Melting Ceiling Guard: unlike refractory oxide garnets (stable to 1,000 K), low-melting antiperovskites melt between 800-900 K (FW=5.44-20.05 A^2); strictly bound Arrhenius sweeps to <= 805 K.
4. Certify crystalline winner Li2.875OCl0.875 (971x boost over stoichiometric) with 4x10 ps NVE audit (1.31e-6 eV/atom/ps) and R=20 batched sub-melting Arrhenius (680-805 K x 4 seeds x 350 ps), explicitly flagging sub-diffusive temperatures (beta < 0.75).
5. Verify 3D cubic isotropy (mean D_z/D_xy = 0.977x), solid crystallinity (max FW_MSD = 1.628 A^2 < 2.5 A^2), high solid-state barrier (E_a = 0.571 eV), and 6/6 PhysicsRubric PASS.

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 1.31e-6 eV/atom/ps @ 700 K)
- O-Cl antiperovskite framework remains strictly crystalline (FW_MSD < 2.5 A^2; never sweep >= 900 K per SCI-KILL-006)
- Vacancy activation jump (>900x over pristine stoichiometric Li3OCl) verified with 4 seeds
- 3D cubic isotropy (D_z/D_xy ~ 0.98x) and explicit flagging of sub-diffusive points (beta < 0.75) enforced

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T10:30:10Z`.
- Supporting observations: `OBS-PRO6000-LI3OCL-CLASS8-ANTIPEROVSKITE, OBS-LI3OCL-PM3M-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-006, SCI-KILL-004`.
