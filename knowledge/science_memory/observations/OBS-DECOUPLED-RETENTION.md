---
id: OBS-DECOUPLED-RETENTION
title: Live 3-Checkpoint Weight-Agnostic Decoupling Proof on Native Ascend C v8
memory_type: protocol
material_system: Li6PS5Cl_argyrodite_electrolyte_and_AgPd_alloy
confidence: 0.99
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_v2_evoscientist_campaign.json
tags: [decoupling, weight_agnostic, ascendc, retention_r]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-FT-5K | relation: supports | reason: Proves Swarm A compiled binary transfers at R~1.00 across post-trained weights.
---

## Summary
Single compiled binary (libdpa4c_v8_ascendc.so, 0 recompilations) achieved Speedup Retention R in [0.9960, 1.0058] (mean 0.9998) across pretrained, 5k-step solid electrolyte, and live AgPd alloy checkpoints.

## Details
Proves Swarm A (infra speedup) and Swarm B (post-training & scientific discovery) decouple cleanly along workload envelopes, not checkpoint weights.

## Quantitative Metrics
```json
{
  "retention_r_min": 0.996,
  "retention_r_mean": 0.9998,
  "retention_r_max": 1.0058,
  "recompilations_needed": 0
}
```
