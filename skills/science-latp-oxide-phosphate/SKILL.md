---
name: science-latp-oxide-phosphate
description: Verified zero-shot 118-element aliovalent Al3+ interstitial activation protocol for commercial R-3c oxide phosphate LATP Li_{1+x}Al_xTi_{2-x}(PO4)3 (unseen Ti Z=22 & Al Z=13).
domain: nasicon_oxide_phosphate_latp
distilled_from: [OBS-PRO6000-LATP-CLASS9-18ELEM, OBS-LATP-R3C-PROTOCOL]
kill_guards: [SCI-KILL-004]
---

# science-latp-oxide-phosphate

Verified zero-shot 118-element aliovalent Al3+ interstitial activation protocol for commercial R-3c oxide phosphate LATP Li_{1+x}Al_xTi_{2-x}(PO4)3 (unseen Ti Z=22 & Al Z=13).

## Standard Operating Protocol
1. Construct exact R-3c (No. 167, Aono 1989 / Redhammer 2016) LATP orthorhombic C-centered 2x1x1 supercell (432-444 atoms; P-O=1.501 A, Ti-O=1.912 A, min_half_box=7.373 A, zero clashes).
2. Verify pristine LiTi2(PO4)3 (x=0, M1-only) has modest carrier density (21.28 mS/cm @ 800 K, hops=2.4%) and screen charge-balanced aliovalent Al3+->Ti4+ + interstitial M2 Li+ insertion (x_Al in [0, 0.50]) on zero-shot CUDA v14_batch_md (0 recompiles across Ti/Al).
3. Select crystalline winner Li1.50Al0.50Ti1.50(PO4)3 (10.1x / +909% boost to 214.63 mS/cm @ 800 K, FW=0.234 A^2) and run 4x10 ps NVE conservation audit (4.02e-6 eV/atom/ps).
4. Certify R=20 batched Arrhenius (600-1,000 K x 4 seeds x 250 ps): verify ultra-stiff TiO6/PO4 oxide-phosphate lattice (FW_MSD <= 0.330 A^2 even at 1,000 K), 3D NASICON barrier E_a=0.1945 eV (R^2=0.9799), and 6/6 PhysicsRubric PASS.

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps (verified 4.02e-6 eV/atom/ps @ 700 K)
- TiO6 + PO4 covalent framework remains ultra-crystalline up to 1,000 K (FW_MSD <= 0.330 A^2)
- Al3+ interstitial carrier surge (>10x over pristine LTP) reproduced with 4 independent seeds
- Arrhenius R^2 >= 0.95 (verified E_a=0.1945 eV, R^2=0.9799) & zero recompilations on Ascend 910B4 + Blackwell

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-PRO6000-LATP-CLASS9-18ELEM, OBS-LATP-R3C-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-004`.
