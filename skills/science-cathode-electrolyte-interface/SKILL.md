---
name: science-cathode-electrolyte-interface
description: Verified zero-shot 5-element all-solid-state cathode-electrolyte epitaxial interface protocol (edge-plane R-3m LiCoO2 | ccp-Li3InCl6; unseen Co Z=27 = 21st element, 0 recompiles) with autonomous thermal-ceiling discovery.
domain: solid_state_cathode_electrolyte_interface
distilled_from: [OBS-PRO6000-CATHODE-INTERFACE-LCO-LIC-21ELEM, OBS-CATHODE-INTERFACE-PROTOCOL]
kill_guards: [SCI-KILL-009, SCI-KILL-007]
---

# science-cathode-electrolyte-interface

Verified zero-shot 5-element all-solid-state cathode-electrolyte epitaxial interface protocol (edge-plane R-3m LiCoO2 | ccp-Li3InCl6; unseen Co Z=27 = 21st element, 0 recompiles) with autonomous thermal-ceiling discovery.

## Standard Operating Protocol
1. Orient layered R-3m LiCoO2 as edge-plane (2D Li+ intercalation planes perpendicular to z-interface) and mate to 45-deg rotated ccp-Li3InCl6 (0.46% x-mismatch, +/-2.2% symmetric y-strain, 376 atoms, T_act=5: Li/Co/O/In/Cl, net charge=0, global min_dist=1.876 A).
2. Certify 4x10 ps NVE energy conservation (< 1e-3 eV/atom/ps; verified 1.79e-6 on PRO 6000 & 1.08e-7 on Ascend 910B4 Pure-ACL) with zero recompilations.
3. Enforce SCI-KILL-009 Cathode-Contact Halide Ceiling Guard: even though bulk ccp-Li3InCl6 stays crystalline to 800 K (FW=1.05 A^2), direct contact with oxide cathode LiCoO2 triggers halide interfacial destabilization at >= 550 K (FW_LIC=3.58->14.01 A^2 while FW_LCO stays rock-solid 0.26-0.68 A^2); restrict crystalline cathode-catholyte operation strictly <= 450-480 K.
4. Track slab-resolved FW_MSD(LCO) vs FW_MSD(LIC), cathode-origin vs catholyte-origin D_Li, and direct cross-interface Li+ ion crossings (12.3-14.7% mobile Li+ crossing at 330-450 K with 100% crystalline dual slabs).

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps on BOTH NVIDIA Blackwell (1.79e-6) and Huawei Ascend 910B4 (1.08e-7)
- Layered LiCoO2 oxide host remains rock-solid (FW_LCO <= 0.18 A^2 at <= 450 K) and halide catholyte crystalline (FW_LIC <= 1.84 A^2)
- Autonomous PhysicsRubric catches R1 interfacial halide degradation (FW_LIC=3.58-14.01 A^2) and self-corrects below 450 K
- Honest sub-diffusive flagging preserved across low-T crystalline regime (330-450 K) with >= 12% cross-interface Li+ exchange

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-PRO6000-CATHODE-INTERFACE-LCO-LIC-21ELEM, OBS-CATHODE-INTERFACE-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-009, SCI-KILL-007`.
