---
id: OBS-AGPD-PROTOCOL
title: 3500 K Melt-Quench Equilibration Protocol for Metallic Alloys
memory_type: protocol
material_system: AgPd_liquid_alloy
confidence: 0.97
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [agpd, alloy, protocol, melt_quench]
created_at_utc: 2026-12-23T11:44:37Z
related_observations: []
---

## Summary
Always expand FCC supercell ~5% linearly and melt at 3500 K (2 ps) before 2000 K equilibration to guarantee liquid MSD > 15 A^2.

## Details
Prevents superheated FCC crystal trapping in metallic alloy diffusion sweeps.

## Quantitative Metrics
```json
{
  "melt_temp_k": 3500.0,
  "equil_temp_k": 2000.0,
  "linear_expansion_pct": 5.0
}
```
