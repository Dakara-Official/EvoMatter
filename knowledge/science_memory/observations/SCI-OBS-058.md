---
id: SCI-OBS-058
title: Protocol: Autonomous 4-Gate MD-Feedback QBC Convergence Loop on CUDA v22_train + v14_batch_md
memory_type: protocol
material_system: iterative_md_convergence_battery_protocol
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_battery.json
tags: [protocol, iterative_md_convergence, qbc, auto_early_stop]
created_at_utc: 2026-12-25T11:59:58Z
related_observations: []
---

## Summary
Standard operating protocol for closed-loop iterative FT <-> MD convergence: start from Iter 0 zero-shot baseline, run Iter 1 scoped single-stoichiometry seed with 75% Bootstrap Deep-Ensemble Committee to expose real extrapolation & sigma_F(MD) spikes, then iteratively retrieve top-sigma_F unlabeled real DFT frames weighted by per-stoichiometry live MD uncertainty and adapt hparams + 300 K horizon until ALL 4/4 gates turn GREEN.

## Details
Repeatable 4-gate MD-feedback convergence loop protocol.

## Quantitative Metrics
```json
{
  "cuda_v22_committee_s": 1.08,
  "zero_recompiles": 1,
  "retention_r": 0.9992
}
```
