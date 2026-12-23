---
id: OBS-FT-5K
title: 5,000-Step PBEsol Deep Finetuning on Argyrodite (Zenodo 18902499)
memory_type: finding
material_system: Li6PS5Cl_argyrodite_electrolyte
confidence: 0.98
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [pbesol, finetune, argyrodite, retention_r]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-LI-6T-ARRHENIUS | relation: motivates | reason: Accurate PBEsol force field unlocked quantitative 540 ps Arrhenius sweep.
---

## Summary
5,000-step PBEsol DeepFT reduced held-out F-RMSE 156.6 -> 69.1 meV/A (2.27x) and E-RMSE 22.5 -> 3.21 meV/atom while preserving Speedup Retention R=1.0286.

## Details
Trained on 2,750 DFT frames and evaluated on 600 unseen PBEsol test frames on Huawei Ascend 910 (`npu:1`, 198.1 s wall time).

## Quantitative Metrics
```json
{
  "f_rmse_before_mev_a": 156.592,
  "f_rmse_after_mev_a": 69.12,
  "e_rmse_after_mev_atom": 3.21,
  "speedup_retention_r": 1.0286
}
```
