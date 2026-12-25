---
id: OBS-ASCEND-910B4-16CHEM-21ELEM-14NVE
title: Huawei Ascend 910B4 CANN 9.0.0 Pure-ACL 16/16 Chemistries (ALL 10 Classes + 2 Battery Interfaces, 21 Elems) + 14x Live NVE MD PASS!
memory_type: finding
material_system: cross_chip_ascend_910b4_all10_classes_2interfaces_21elem
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/ascend_910b4_v8_16chem_21elem.json
tags: [ascend_910b4, pure_acl, zero_recompile, 21_elements, cathode_interface, 16_chemistries]
created_at_utc: 2026-12-25T11:20:48Z
related_observations:
  - target: OBS-ASCEND-910B4-13CHEM-9CLASS-INTERFACE | relation: extends | reason: Expands zero-torch Ascend 910B4 single-binary proof to 16/16 chemistries (21 elements) + 14x NVE
---

## Summary
The exact same single compiled native Ascend C binary (libdpa4c_v8_ascendc.so, 0 recompiles, pure libascendcl.so with ZERO torch/torch_npu) passed 16/16 chemistries spanning ALL 10 Material Classes + BOTH Solid-Solid Battery Interfaces (21 elements: ccp-Li3InCl6 0.998 ms FD=1.76e-8 NVE=2.63e-6; ccp-Li3ScCl6 0.993 ms FD=1.84e-8 NVE=2.63e-7; LiCoO2|ccp-Li3InCl6 1.341 ms FD=2.10e-8 NVE=1.08e-7!) plus 14x live 1,000-step Velocity-Verlet NVE MD passes (dw_e0e1=0.0).

## Details
Domestic Ascend 910B4 pure-ACL zero-torch universal 16-chemistry / 10-class + 2-interface / 21-element / 14x NVE certification.

## Quantitative Metrics
```json
{
  "chemistries_passed": 16,
  "material_classes": 10,
  "interfaces": 2,
  "elements": 21,
  "nve_runs_passed": 14,
  "lco_lic_nve_drift": 1.08e-07,
  "recompilations": 0
}
```
