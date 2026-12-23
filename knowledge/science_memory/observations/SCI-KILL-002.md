---
id: SCI-KILL-002
title: Superheated FCC Memory Trap in Direct 1500 K AgPd NVT Heating
memory_type: negative_lesson
material_system: AgPd_liquid_alloy
confidence: 1.00
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [kill_lesson, agpd, alloy, superheating, melt_quench]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-AGPD-PROTOCOL | relation: motivates | reason: Forced 3500 K melt-quench protocol to erase FCC crystalline memory.
---

## Summary
Direct NVT heating of crystalline FCC AgPd to 1500 K fails to melt within picoseconds (MSD < 1 A^2), yielding spurious solid-state diffusivity instead of liquid transport.

## Details
Mandatory guard: apply 5% lattice expansion + 3500 K melt stage (2 ps) prior to 2000 K liquid equilibration.

## Quantitative Metrics
```json
{
  "failed_temp_k": 1500.0,
  "required_melt_k": 3500.0
}
```
