"""EvoMatter v3.0 — Unified KDA x RSIBench-Infra x Humanize Dual-RSI Core Package.

Single source of truth for:
  - `evomatter.judge`    : Immutable anti-hack verifiers (KDA 5-Stage, KDA^2 6-Gate, RSIBench SOL/GRM, Physics Rubric)
  - `evomatter.delivery` : RSIBench-Infra Deliver-Before-Optimize atomic OCI whitebox layers
  - `evomatter.tasks`    : Unified TaskSpec discovery for both Infra (`tasks/dpa4c/*`) & Science (`tasks/science/*`)
  - `evomatter.registry` : Weight-agnostic `DecoupledEngineRegistry`, `ComputeDemandSignal`, and Compute-ROI gate
  - `evomatter.memory`   : EvoKernel UCB KB, Kernaut MAP-Elites QD Archive, Observation Graph, AutoSkills, EventBus
  - `evomatter.backends` : Cross-chip exclusive `AcceleratorBroker` (`npu-smi`, `nvidia-smi`, `mthreads-gmi`)
  - `evomatter.meta`     : L3 Meta-Evolution regression gate with mandatory AUTO-ROLLBACK
"""

__version__ = "3.0.0"
