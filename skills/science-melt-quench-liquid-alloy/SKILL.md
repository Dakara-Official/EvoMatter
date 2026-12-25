---
name: science-melt-quench-liquid-alloy
description: True melt-quench equilibration protocol for liquid metallic alloy (AgPd) self-diffusion and partial RDF g(r) sweeps.
domain: liquid_metallic_alloy
distilled_from: [OBS-AGPD-2000K-MELT, OBS-AGPD-PROTOCOL]
kill_guards: [SCI-KILL-002]
---

# science-melt-quench-liquid-alloy

True melt-quench equilibration protocol for liquid metallic alloy (AgPd) self-diffusion and partial RDF g(r) sweeps.

## Standard Operating Protocol
1. Expand lattice cell (~5% linear / ~15.7% volumetric) to liquid-state density before melting.
2. Melt cleanly at 3500 K (2 ps) to erase crystalline FCC memory, then equilibrate at target liquid T=2000 K (3 ps).
3. Run production NVT MD (>= 16 ps x 3 independent seeds per composition) via Swarm-A zero-recapture static graph engine.
4. Compute species-resolved self-diffusion D_Ag, D_Pd with 95% CIs and partial RDFs g_Ag-Ag(r), g_Ag-Pd(r), g_Pd-Pd(r).

## Mandatory Physics Acceptance Rubric
- Liquid MSD > 15 A^2 confirming true liquid diffusive regime (not superheated crystal)
- Partial RDF g(r) shows smooth liquid first peak and damped second-shell oscillations
- All 3 independent seeds reported with explicit 95% CI

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T05:40:04Z`.
- Supporting observations: `OBS-AGPD-2000K-MELT, OBS-AGPD-PROTOCOL`.
- Embedded negative-lesson guards: `SCI-KILL-002`.
