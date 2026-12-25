---
id: SCI-KILL-009
title: Cathode-Contact Halide Ceiling Guard (LiCoO2|ccp-Li3InCl6 destabilizes at >=550 K even though bulk Li3InCl6 holds to 800 K!)
memory_type: negative_lesson
material_system: cathode_interface_licoo2_li3incl6
confidence: 0.95
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json
tags: [cathode_interface, licoo2, li3incl6, rubric_self_correction, negative_lesson]
created_at_utc: 2026-12-25T11:20:48Z
related_observations: []
---

## Summary
In Wave 11 Study Z Round-1 (450-750 K), independent PhysicsRubricGrader REJECTED LiCoO2|ccp-Li3InCl6 on P2_FRAMEWORK_INTEGRITY because direct oxide-cathode contact triggered halide sublattice destabilization at 550 K (FW_LIC=3.578 A^2), 650 K (12.576 A^2), and 750 K (14.009 A^2), even though bulk ccp-Li3InCl6 stayed crystalline to 800 K (FW=1.049 A^2) and layered LiCoO2 stayed rock-solid (FW_LCO=0.182-0.681 A^2). Autonomous R2 self-correction (330-450 K) restored 100% crystalline dual slabs (FW_LCO<=0.162, FW_LIC<=1.844 A^2) with 12.3-14.7% Li+ exchange.

## Details
Mandatory cathode-catholyte interfacial thermal ceiling guard (<=450-480 K), echoing experimental ASSB co-sintering limits.

## Quantitative Metrics
```json
{
  "r1_550K_fw_lic_a2": 3.578,
  "r1_750K_fw_lic_a2": 14.009,
  "r2_450K_fw_lic_a2": 1.844,
  "r2_450K_fw_lco_a2": 0.162
}
```
