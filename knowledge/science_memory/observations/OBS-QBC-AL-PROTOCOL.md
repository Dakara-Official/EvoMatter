---
id: OBS-QBC-AL-PROTOCOL
title: Zero-Leakage Unsupervised Force-Disagreement Committee Protocol for Sub-Second Active Learning
memory_type: protocol
material_system: qbc_active_learning_committee
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json
tags: [qbc, active_learning, protocol]
created_at_utc: 2026-12-25T09:42:36Z
related_observations: []
---

## Summary
Acquire frames strictly by unsupervised committee force disagreement sigma_F(x) = RMS(F_A - F_B), retrain both committee members in <0.5 s via CUDA v19/v20_train, audit retention R >= 0.85, and verify crystalline 600 K MD (FW_MSD = 0.556 A^2) at every generation.

## Details
Zero-label-leakage QBC active-learning workflow enabled by Swarm A sub-second native CUDA training.

## Quantitative Metrics
```json
{
  "committee_size": 2,
  "steps_per_gen": 2500,
  "recompilations": 0
}
```
