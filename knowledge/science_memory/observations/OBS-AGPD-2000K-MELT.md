---
id: OBS-AGPD-2000K-MELT
title: 144 ps Melt-Quench Liquid AgPd Alloy Diffusion & Partial RDF Study (25/50/75% Ag)
memory_type: finding
material_system: AgPd_liquid_alloy
confidence: 0.95
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_science_results.json
tags: [agpd, alloy, melt_quench, rdf, liquid_metal]
created_at_utc: 2026-12-23T11:44:37Z
related_observations:
  - target: OBS-AGPD-PROTOCOL | relation: supports | reason: Confirmed true liquid MSD 16.9-21.9 A^2 across all 3 compositions.
---

## Summary
3500 K melt -> 2000 K equil -> 16 ps x 3 seeds/comp achieved true liquid diffusion (MSD 16.9-21.9 A^2; D_Ag = 2.54/1.73/1.89e-5 cm^2/s, D_Pd = 2.42/1.83/1.53e-5 cm^2/s) and resolved smooth liquid partial RDFs g_Ag-Ag, g_Ag-Pd, g_Pd-Pd.

## Details
Demonstrates cross-domain generalization of Swarm B + DPA4C from solid-state electrolytes to high-temperature metallic melts.

## Quantitative Metrics
```json
{
  "total_ps": 144.0,
  "min_liquid_msd_a2": 16.894,
  "d_ag_25_50_75": [
    2.5446e-05,
    1.7286e-05,
    1.8869e-05
  ],
  "d_pd_25_50_75": [
    2.4165e-05,
    1.8293e-05,
    1.5283e-05
  ]
}
```
