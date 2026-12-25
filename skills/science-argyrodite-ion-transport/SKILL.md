---
name: science-argyrodite-ion-transport
description: Verified multi-temperature Arrhenius, Van Hove jump, and halide-doping protocol for argyrodite solid-state electrolytes on DPA4C.
domain: solid_state_electrolyte
distilled_from: [OBS-FT-5K, OBS-DECOUPLED-RETENTION, OBS-LI-6T-ARRHENIUS, OBS-HALIDE-DOPING-V8, OBS-PRO6000-2NS-ARRHENIUS, OBS-PRO6000-CLBR-SYNERGY, OBS-PRO6000-FINITE-SIZE-3328, OBS-PRO6000-CLOSED-LOOP-V13, OBS-PRO6000-3NS-300K-RESOLVED, OBS-PRO6000-7PHASE-VOLCANO, OBS-PRO6000-VACANCY-HIGHENTROPY, OBS-PRO6000-16NS-BATCHED-250K-300K, OBS-PRO6000-GPUCB-3ROUND-2D-CODOPING, OBS-PRO6000-32NS-R32-WINTER-CROSSOVER, OBS-PRO6000-273NS-300K-STRAIN-VOLCANO]
kill_guards: [SCI-KILL-001, SCI-KILL-003, SCI-KILL-004, SCI-KILL-008, SCI-KILL-010]
---

# science-argyrodite-ion-transport

Verified multi-temperature Arrhenius, Van Hove jump, and halide-doping protocol for argyrodite solid-state electrolytes on DPA4C.

## Standard Operating Protocol
1. Calibrate PBEsol atomic energy bias and finetune 118-element DPA4C backbone; verify Speedup Retention R >= 0.85.
2. Run 1,000-step NVE energy conservation audit (< 1e-3 eV/atom/ps) before any NVT production sweep.
3. Execute 3-round progressive escalation (R1 2 ps scout -> R2 6 ps -> R3 30 ps x 3 independent seeds across 250-700 K).
4. Compute Einstein D(T), 95% CI, log-log diffusive slope beta, Van Hove G_s(r, dt) hops > 2.5 A, and host framework MSD.
5. Fit Arrhenius E_a strictly on diffusive temperatures (300-700 K) and flag caged sub-diffusive regimes (beta < 0.75) explicitly.

## Mandatory Physics Acceptance Rubric
- NVE drift < 1e-3 eV/atom/ps
- Host P-S-Cl framework remains crystalline (FW_MSD < 2.5 A^2)
- Never report raw Nernst-Einstein conductivity as converged when beta < 0.75
- Finetuned engine retains >= 0.85x of pretrained Swarm-A kernel speed

## Provenance
- Distilled automatically by Swarm B AutoSkills at `2026-12-25T11:59:58Z`.
- Supporting observations: `OBS-FT-5K, OBS-DECOUPLED-RETENTION, OBS-LI-6T-ARRHENIUS, OBS-HALIDE-DOPING-V8, OBS-PRO6000-2NS-ARRHENIUS, OBS-PRO6000-CLBR-SYNERGY, OBS-PRO6000-FINITE-SIZE-3328, OBS-PRO6000-CLOSED-LOOP-V13, OBS-PRO6000-3NS-300K-RESOLVED, OBS-PRO6000-7PHASE-VOLCANO, OBS-PRO6000-VACANCY-HIGHENTROPY, OBS-PRO6000-16NS-BATCHED-250K-300K, OBS-PRO6000-GPUCB-3ROUND-2D-CODOPING, OBS-PRO6000-32NS-R32-WINTER-CROSSOVER, OBS-PRO6000-273NS-300K-STRAIN-VOLCANO`.
- Embedded negative-lesson guards: `SCI-KILL-001, SCI-KILL-003, SCI-KILL-004, SCI-KILL-008, SCI-KILL-010`.
