---
id: SCI-KILL-005
title: Short-Horizon (<=60 ps) Oxide Garnet Arrhenius Trap (R1 R^2=0.6849 Caught & Rejected by PhysicsRubric P6)
memory_type: negative_lesson
material_system: LLZO_Li7La3Zr2O12_cubic_garnet_ia-3d
confidence: 1.00
source_agent: independent-physics-rubric-grader
evidence_ref: evidence/swarm_b_pro6000_llzo_and_16ns_batched.json
tags: [kill_lesson, llzo, oxide_garnet, short_horizon, rubric_p6]
created_at_utc: 2026-12-25T04:50:00Z
related_observations:
  - target: OBS-LLZO-RUBRIC-ESCALATION-PROTOCOL | relation: motivates | reason: R1 60 ps P6 rejection forced 4.2x batched escalation to 250 ps x 4 seeds.
---

## Summary
Because cubic oxide garnet LLZO has ~1.9x higher activation barrier (0.249 eV) than sulfide argyrodite (0.132 eV), 60 ps x 4 seeds across 500-900 K suffers +/-36-128% rare-hop noise and fails PhysicsRubric P6 (R^2=0.6849 < 0.90). Mandatory guard: escalate batched horizon to >= 250 ps x 4 seeds across 600-1,000 K.

## Details
Caught live by independent PhysicsRubricGrader in Round-1 and automatically resolved in Round-2 (R^2=0.9955).

## Quantitative Metrics
```json
{
  "r1_horizon_ps": 60.0,
  "r1_arrhenius_r2": 0.6849,
  "required_horizon_ps": 250.0
}
```
