"""Swarm A (AI Infra) Construction Contracts & Humanize2 Progressive Prompt Synthesizer.

Implements:
  - Kernaut Construction Contract: workers ONLY author modular candidate patches/kernels;
    the immutable 6-Gate KDA^2 verifier & 4-leg ABBA harness always wrap execution.
  - Humanize2 Progressive Synthesis: locks a single representative shape first (halving
    compile/eval latency), then generalizes to multi-chemistry & retention-R verification.
  - EvoKernel Memory Injection: injects stage-aware top-UCB strategies + Kill Ledger warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from orchestrator.memory.evokernel_memory import EvoKernelMemory, Stage


@dataclass(frozen=True)
class ConstructionContract:
    contract_id: str
    target_chip: str
    workload: str
    writable_paths: List[str]
    immutable_paths: List[str] = field(
        default_factory=lambda: [
            "orchestrator/verifier/anti_hack_gates.py",
            "orchestrator/verifier/gates.py",
        ]
    )
    required_gates: List[str] = field(
        default_factory=lambda: [
            "G1_dynamic_salt",
            "G2_shape_chemistry_contract",
            "G3_fresh_tensor_replay",
            "G4_stress_and_eflag_parity",
            "G5_strict_elementwise_tolerance",
            "G6_e2e_physics_and_abba",
        ]
    )


def build_swarm_a_prompt(
    contract: ConstructionContract,
    memory: EvoKernelMemory,
    *,
    domain: str,
    stage: Stage,
    bottleneck_summary: str,
    representative_shape: str,
    generalization_shapes: List[str],
) -> str:
    """Synthesize a self-contained Swarm-A worker prompt with EvoKernel KB + Kill Ledger."""
    retrieved = memory.retrieve(
        domain=domain,
        stage=stage,
        target_chip=contract.target_chip,
        top_k=4,
        include_kills=True,
    )
    rec_lines = [
        f"- [{r['id']}] (Q={r['q_stage']:.2f}, tier={r['transfer_tier']}): {r['title']}\n"
        f"  Principle: {r['principle']}\n"
        f"  Chip hint ({contract.target_chip}): {r['chip_hint'] or 'Apply math/systems invariant directly.'}"
        for r in retrieved["recommended"]
    ]
    kill_lines = [
        f"- [DO NOT REPEAT · {k['id']}]: {k['title']} — {k['principle']}"
        for k in retrieved["kill_warnings"]
    ]

    return (
        f"# EvoMatter Swarm-A Task ({contract.contract_id})\n\n"
        f"## Target\n"
        f"- Hardware: `{contract.target_chip}`\n"
        f"- Workload: `{contract.workload}` (domain=`{domain}`, stage=`{stage}`)\n"
        f"- Diagnosed Bottleneck: {bottleneck_summary}\n\n"
        f"## Humanize2 Progressive Synthesis Protocol\n"
        f"1. **Phase 1 (Fast Single-Shape Loop)**: Optimize & verify on `{representative_shape}` first.\n"
        f"2. **Phase 2 (Multi-Chemistry Generalization)**: Verify across `{', '.join(generalization_shapes)}` "
        f"plus Odd-N=13 and finetuned Speedup Retention R >= 0.85.\n\n"
        f"## EvoKernel Retrieved Strategies (UCB-Ranked)\n"
        + ("\n".join(rec_lines) if rec_lines else "- Cold-start baseline (no KB injected).")
        + "\n\n## Active Empirical Kill Ledger (Hard Prohibitions)\n"
        + ("\n".join(kill_lines) if kill_lines else "- None.")
        + "\n\n## Immutable Kernaut Construction Contract\n"
        f"- Writable scope: `{', '.join(contract.writable_paths)}`\n"
        f"- Read-only immutable verifier (DO NOT MODIFY): `{', '.join(contract.immutable_paths)}`\n"
        f"- Acceptance requires ALL 6 KDA^2 Anti-Reward-Hacking Gates + Paired Same-Card 4-Leg ABBA.\n"
    )
