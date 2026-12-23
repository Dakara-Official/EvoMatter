# EvoMatter Technical Architecture — Dual-RSI Agent Swarm for AI Infra × Material Science

EvoMatter unifies four cutting-edge agentic optimization paradigms into a single **Dual-RSI (Recursive Self-Improvement)** scientific discovery platform targeting heterogeneous accelerators (**Huawei Ascend 910B/910C**, **NVIDIA A100**, and historical **MTT S5000** knowledge seed):

## 1. Architectural Synthesis of Four Reference Paradigms

| Reference | Mechanism Synthesized | EvoMatter Implementation |
|---|---|---|
| **Humanize2** | Native coding-harness orchestration (`Codex CLI` / `Claude Code` / `Antigravity`), **Flame-Chase Profiling**, and **Progressive Synthesis** (focus single shape/regime first to halve feedback latency, then generalize across chemistries) | `orchestrator/adapters/harness.py`, `orchestrator/flows/humanize_flow.py` |
| **KDA² & Domestic KDA v2.6** | **6-Gate Anti-Reward-Hacking Verifier** (dynamic input salt, strict shape/chemistry contract, fresh-tensor graph replay, stress probes, strict elementwise tolerance, real end-to-end physics + 4-leg ABBA), **Profiler ↔ Wiki Bidirectional Auto-Linking**, and **Self-Evolving Kernel Wiki** | `orchestrator/verifier/anti_hack_gates.py`, `knowledge/s5000_kb_v0.json` |
| **EvoKernel** | **Stage-Aware Value-Driven Memory RL** (`q_draft` vs `q_refine` UCB1 retrieval + continual TD Q-updates from real hardware execution + cross-chip transfer priors) to overcome the cold-start data wall on domestic NPUs | `orchestrator/memory/evokernel_memory.py` |
| **Kernaut** | **Construction Contracts** (agents author modular components while a trusted immutable backend enforces physical/mathematical invariants) + **Quality-Diversity (QD) Archive** + **Novelty Fingerprinting** | `orchestrator/archive/qd_archive.py` |

## 2. Dual-Swarm Closed Loop

```text
User Question / Research Budget
        │
        ▼
┌───────────────────────────────────────────┐
│  EvoMatter Dual-RSI Swarm Orchestrator    │
│  EventBus (JSONL) · Native Harness Layer  │
│  Immutable 6-Gate Verifier · L3 Meta-Evo  │
└──────────────┬───────────────┬────────────┘
               ▼               ▼
    ┌──────────────────┐   ┌──────────────────┐
    │  SWARM A (Infra) │   │ SWARM B (Science)│
    │  Offline Engine  │   │ Online Discovery │
    │  Evolution       │   │ & Adaptive MD    │
    │  L1 Code         │◄─►│ L1 Experiments   │
    │  L2 Strategy     │   │ L2 Sampling Plan │
    │  L3 Swarm Arch   │   │ L3 Role Topology │
    └────────┬─────────┘   └────────┬─────────┘
             │                      │
             ▼                      ▼
   [EvoKernel Memory RL]   [Kernaut QD Archive]
   [Verified Engines DB]   [3D MD & Statistics]
             │                      │
             └──────────┬───────────┘
                        ▼
       Unified 118-Element DPA4C Nano Runtime
       Huawei Ascend 910  |  NVIDIA A100  |  MTT S5000 (Seed: 141.49x)
```

## 3. Immutable Anti-Reward-Hacking Safety Boundary

L3 Meta-Evolution may mutate agent prompts, role splits, progressive synthesis scheduling, and KB retrieval weights — **it is strictly barred from editing `orchestrator/verifier/`**. Every promoted infra kernel or scientific claim must pass all 6 KDA²/Kernaut verification gates on real hardware before entering the QD archive.
