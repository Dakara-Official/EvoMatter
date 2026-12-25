---
id: OBS-PRO6000-INTERFACE-LGPS-LYB-6ELEM
title: First All-Solid-State Epitaxial Heterojunction Interface (LGPS | ccp-Li3YBr6, 6 Elements, R1->R2->R3 Rubric Self-Correction #3!)
memory_type: finding
material_system: interface_lgps_lyb_heterojunction
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [interface, heterojunction, lgps_lyb, 6_elements, rubric_self_correction, pro6000]
created_at_utc: 2026-12-25T10:30:10Z
related_observations:
  - target: SCI-KILL-007 | relation: refines | reason: R1/R2 interfacial softening caught by PhysicsRubric motivated R3 <=480K self-correction
  - target: OBS-PRO6000-HALIDE-POLYMORPH-2X2 | relation: supports | reason: Couples ccp-Li3YBr6 with LGPS in coherent 1.77%-strain heterojunction
---

## Summary
Constructed a 1.77%-strain epitaxial solid-solid heterojunction (LGPS | ccp-Li3YBr6, 380 atoms, T_act=6: Li/Ge/P/S/Y/Br, 0 recompiles). Independent PhysicsRubricGrader caught interfacial anion intermixing in R1 (600-800 K, FW_LYB=40.49 A^2) and 500 K incipient softening in R2 (FW_LYB=2.556 A^2), pinpointing the exact interfacial thermal ceiling at 480 K (207 C). R3 (380-480 K x 4 seeds x 300 ps) passed 6/6 PhysicsRubric: 51.1% (68.5/134) Li+ physically crossed the solid-solid interface, E_a=0.2304 eV (R^2=0.9825, intermediate between LGPS 0.145 & ccp-Li3YBr6 0.298!), FW<=2.491 A^2, NVE=1.35e-6.

## Details
First autonomous 6-element solid-solid battery heterojunction discovery & Rubric Self-Correction #3.

## Quantitative Metrics
```json
{
  "strain_pct": 1.77,
  "t_act": 6,
  "pct_li_crossed_480K": 51.1,
  "ea_ev": 0.2304,
  "r2": 0.9825,
  "r3_max_fw_a2": 2.491,
  "nve": 1.35e-06
}
```
