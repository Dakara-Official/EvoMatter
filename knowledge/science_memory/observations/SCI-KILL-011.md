---
id: SCI-KILL-011
title: NEVER Train 2-Member QBC Committee on 100% Identical Frames — Use 75% Bootstrap Bags + Head Prior Perturbation for Honest sigma_F(MD)
memory_type: negative_lesson
material_system: iterative_md_convergence_bootstrap_committee
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_iterative_md_convergence_battery.json
tags: [negative_lesson, bootstrap_committee, qbc, epistemic_uncertainty]
created_at_utc: 2026-12-25T11:59:58Z
related_observations:
  - target: SCI-OBS-056 | relation: guided_resolution_of | reason: 75% bootstrap committee restored honest OOD uncertainty detection
---

## Summary
Training two DPA4C fine-tuning committee members from the exact same pretrained checkpoint on 100% identical frames collapses epistemic uncertainty (sigma_F(MD) ~ 3.3 meV/A even when real held-out extrapolation error is 88 meV/A!). Mandatory fix: 75% independent bootstrap bagging + small randomized FitNet head prior perturbation (std=0.04-0.05), which restores faithful on-trajectory OOD detection (Li5PS4Cl2 24.43 -> 14.05 meV/A; H2O 42.71 -> 15.94 meV/A).

## Details
75% independent bootstrap bagging + small FitNet head prior (std=0.04) prevents epistemic committee collapse.

## Quantitative Metrics
```json
{
  "collapsed_identical_sigma_mev": 3.34,
  "bootstrap_iter1_sigma_mev": 19.35,
  "bootstrap_iter2_sigma_mev": 12.11
}
```
