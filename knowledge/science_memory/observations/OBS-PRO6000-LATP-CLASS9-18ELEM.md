---
id: OBS-PRO6000-LATP-CLASS9-18ELEM
title: Material Class #9 Commercial Oxide Phosphate LATP Li_{1+x}Al_xTi_{2-x}(PO4)3 (Unseen Ti Z=22 & Al Z=13 = 18 Elems, 10.1x Boost!)
memory_type: finding
material_system: latp_oxide_phosphate_r3c
confidence: 0.90
source_agent: swarm-b-scientist
evidence_ref: evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json
tags: [latp, oxide_phosphate, class9, ti_al, zero_shot, pro6000]
created_at_utc: 2026-12-25T10:30:10Z
related_observations:
  - target: OBS-PRO6000-NASICON-NA-CLASS5 | relation: supports | reason: Extends R-3c NASICON oxide chemistry from Na3Zr2Si2PO12 to commercial Li+ LATP (Ti/Al)
---

## Summary
Pure zero-shot 118-element DPA4C on exact R-3c LATP (432-444 atoms, P-O=1.501 A, Ti-O=1.912 A, 0 recompiles across 17th & 18th elements Ti & Al) boosted conductivity 10.1x (+908.6%) from pristine LiTi2(PO4)3 (21.28 mS/cm @ 800 K, hops=2.4%) to Li1.50Al0.50Ti1.50(PO4)3 (214.63 mS/cm, hops=49.3%, FW=0.234 A^2). Round-2 R=20 Arrhenius (600-1,000 K x 4 seeds x 250 ps) achieved 6/6 PhysicsRubric PASS: E_a=0.1945 eV (R^2=0.9799), 3D D_z/D_xy=1.213x, NVE=4.02e-6, and ultra-rigid TiO6/PO4 lattice FW_MSD <= 0.330 A^2 even at 1,000 K.

## Details
Commercial solid-state electrolyte Class #9 LATP zero-shot discovery on RTX PRO 6000 (0 recompiles).

## Quantitative Metrics
```json
{
  "pristine_sigma_800K": 21.28,
  "winner_sigma_800K": 214.63,
  "boost_pct": 908.6,
  "ea_ev": 0.1945,
  "r2": 0.9799,
  "max_fw_1000K_a2": 0.33,
  "nve": 4.02e-06
}
```
