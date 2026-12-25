---
id: OBS-ASCEND-910B4-13CHEM-9CLASS-INTERFACE
title: Huawei Ascend 910B4 CANN 9.0.0 Pure-ACL 13/13 Chemistries (ALL 9 Classes + 6-Elem Interface, 18 Elems) + 11x NVE MD PASS!
memory_type: finding
material_system: cross_chip_ascend_910b4_all9_classes_interface
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/ascend_910b4_v8_13chem_9class_interface.json
tags: [ascend_910b4, pure_acl, zero_recompile, latp, interface, 18_elements]
created_at_utc: 2026-12-25T10:30:10Z
related_observations: []
---

## Summary
The exact same single compiled native Ascend C binary (libdpa4c_v8_ascendc.so, 0 recompiles, pure libascendcl.so with ZERO torch/torch_npu) passed 13/13 chemistries spanning ALL 9 Material Classes + T_act=6 6-element solid-solid interface (18 elements: LATP 1.494 ms FD=2.29e-8; LGPS|ccp-Li3YBr6 1.201 ms FD=3.34e-8) plus 11x live 1,000-step NVE MD passes (interface drift 1.15e-6 eV/at/ps @ 3.94 ms/step, dw_e0e1=0.0).

## Details
Domestic Ascend 910B4 zero-torch pure-ACL universal 13-chemistry / 9-class + 6-element interface / 11x NVE certification.

## Quantitative Metrics
```json
{
  "chemistries_passed": 13,
  "material_classes": 9,
  "elements": 18,
  "nve_runs_passed": 11,
  "interface_nve_drift": 1.15e-06,
  "recompilations": 0
}
```
