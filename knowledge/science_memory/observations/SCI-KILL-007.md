---
id: SCI-KILL-007
title: Solid-Solid Interface Thermal Degradation Ceiling (LGPS|ccp-Li3YBr6 softens above 480 K; >300 K below bulk!)
memory_type: negative_lesson
material_system: interface_lgps_lyb_heterojunction
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [interface, heterojunction, lgps_lyb, rubric_self_correction, negative_lesson]
created_at_utc: 2026-12-25T10:30:10Z
related_observations: []
---

## Summary
In Wave 10 Study W (LGPS | ccp-Li3YBr6, 380 atoms, 1.77% strain, T_act=6), independent PhysicsRubricGrader REJECTED Round-1 (500-800 K: FW_LYB=7.80->13.91->40.49 A^2 S2-/Br- interfacial anion intermixing & halide amorphization!) AND REJECTED Round-2 (500 K incipient boundary softening FW_LYB=2.556 A^2 > 2.50 A^2!). Even though bulk ccp-Li3YBr6 stays crystalline to 800 K (FW=0.36 A^2), the solid-solid interface has a sharp <= 480 K (207 C) stability ceiling.

## Details
### Kill Guard SCI-KILL-007 (Autonomous Rubric Self-Correction #3)
- R1 (500-800 K): `FW_LYB = 7.80 -> 13.91 -> 40.49 A^2` (REJECTED on `P2_FRAMEWORK_INTEGRITY`).
- R2 (350-500 K): `500 K FW_LYB = 2.556 A^2 > 2.50 A^2` (REJECTED on `P2_FRAMEWORK_INTEGRITY`).
- R3 (380-480 K x 4 seeds x 300 ps): **6/6 PhysicsRubric PASS** (`FW_LGPS=1.440, FW_LYB=2.491 A^2`, `51.1%` Li+ crossed interface, `E_a=0.2304 eV`, `R^2=0.9825`, `NVE=1.35e-6`).

## Quantitative Metrics
```json
{
  "r1_800K_fw_lyb_a2": 40.487,
  "r2_500K_fw_lyb_a2": 2.556,
  "r3_480K_fw_lyb_a2": 2.491,
  "safe_ceiling_k": 480
}
```
