# Task Contract — Argyrodite Solid-State Electrolyte Ion-Transport Discovery (Swarm B)

## Objective
Quantify Li+ ionic transport, Arrhenius activation energy ($E_a$), Van Hove inter-cage hopping ($>2.5\ \text{\AA}$), and halide-doping enhancement (`Li7PS6 -> Li6PS5Cl -> Li5PS4Cl2`) using our 118-element DPA4C potential accelerated by Swarm A's **weight-agnostic** engines.

## Hard Architectural & Physical Contracts
1. **Decoupled Compute (`engines/` is READ-ONLY)**: Never modify kernel code. Resolve your engine strictly via `evomatter registry --chip <chip> --domain infer --natoms <N> --t-act <T>`.
2. **NVE Conservation (`P1`)**: Audit NVE drift `< 1e-3 eV/atom/ps` before production NVT sweeps.
3. **Host Crystalline Integrity (`P2`)**: Verify P-S-Cl framework MSD `< 2.5 A^2`.
4. **Diffusive Regime Honesty (`P3`)**: Explicitly flag caged sub-diffusive points ($\beta < 0.75$, e.g. 250–300 K); never report raw caged Nernst-Einstein $\sigma$ as converged bulk conductivity.
5. **Statistical Uncertainty (`P4`)**: Run `>= 3` independent Maxwell-Boltzmann seeds and report explicit 95% confidence intervals.
6. **Decoupled Retention (`P5`)**: Confirm post-trained checkpoint retains `R >= 0.85` of Swarm A compiled throughput.
7. **Async Compute Demand**: Emit a `ComputeDemandSignal` to `evidence/compute_demand_queue.jsonl` ONLY when hitting a low-SOL envelope (e.g. `N=3,328` 100 ps supercell or active-learning training).
