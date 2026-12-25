---
id: OBS-ASCEND-910B4-11CHEM-8CLASS-NVE
title: Huawei Ascend 910B4 CANN 9.0.0 Pure-ACL 11/11 Chemistries (All 8 Material Classes) + 9x Live 1,000-Step NVE MD PASS
memory_type: finding
material_system: cross_chip_ascend_910b4_all8_classes
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/ascend_910b4_v8_11chem_8class.json
tags: [ascend_910b4, pure_acl, zero_recompile, antiperovskite, halide]
created_at_utc: 2026-12-25T09:42:36Z
related_observations: []
---

## Summary
A single compiled native Ascend C binary (libdpa4c_v8_ascendc.so, 0 recompiles, pure libascendcl.so with ZERO torch/torch_npu) passed 11/11 distinct chemistries spanning all 8 Material Classes (incl. Ta-LLZTO 5-elem, hcp/ccp-Li3YBr6, Class #8 Antiperovskite Li3OCl 1.100 ms, FD 1.37e-8) plus 9x live 1,000-step Velocity-Verlet NVE MD runs (drift 4.96e-9..7.91e-4 eV/at/ps, dw_e0e1=0.0).

## Details
Domestic Huawei Ascend 910B4 zero-torch pure-ACL universal 11-chemistry / 8-class / 9x NVE certification.

## Quantitative Metrics
```json
{
  "chemistries_passed": 11,
  "material_classes": 8,
  "nve_runs_passed": 9,
  "recompilations": 0,
  "li3ocl_ms": 1.0998
}
```
