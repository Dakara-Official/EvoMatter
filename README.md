# EvoMatter — 以异构算力自进化为底座的自主材料科研双 RSI 平台

**Hackbridge × neXus AI Hackathon 2027 · Track 03: AI for Science**  
Team: **RSI AI for Scientific Discovery** ｜ License: **[MITNC-1.0](LICENSE)** (`LicenseRef-MITNC-1.0`)

> **Science, evolving itself — powered by a self-evolving cross-chip compute foundation.**  
> **Swarm A（底层算力自进化底座）**持续在多款异构芯片上进化权重无关的百倍级高性能计算引擎，**Swarm B（上层自主材料科研蜂群）**在此解耦底座之上高速迭代模型微调、长程分子动力学模拟与统计科学发现；相同硬件与时间预算下，将底层算力加速直接转化为数量级跃升的科研迭代速度与结论可信度。

![EvoMatter Dual-Swarm Architecture](docs/assets/EvoMatter-16x9.png)

---

## 项目说明（Project Overview）

1. **解决什么问题（Problem）**：  
   大原子模型（DPA / Deep Potential）正在重塑材料科研，但一线研究存在两道结构性瓶颈：① 在国产异构芯片（华为昇腾 910B/910C、摩尔线程 S5000）及主流 GPU（NVIDIA CUDA）上，原始 PyTorch 框架运行模型微调与分子动力学（MD）面临高频小算子发射、频繁邻居表重捕获与二阶自动微分开销，有限算力下模拟时长与独立种子数不足，低温扩散（如 250–300 K 固态电池）统计误差极大；② 现有 AI Scientist 只能调用静态软件栈，既无法自主进化底层计算引擎，也缺少防幻觉与统计收敛门禁。

2. **怎么做的（Solution — 底层算力底座支撑上层科研高速迭代的解耦双 RSI 架构）**：  
   EvoMatter 采用 **「底层算力自进化底座 → 上层自主科研高速迭代」** 的分层解耦双 RSI（递归自我改进）架构，两层通过权重无关的引擎注册契约与 SHA-256 不可变裁判边界清晰解耦、上下咬合：
   - **底层底座 · Swarm A（跨芯片异构算力自进化蜂群 · AI Infra RSI）**：作为整个平台的高性能基座，离线持续面向华为昇腾 910、摩尔线程 S5000、NVIDIA CUDA 等异构芯片开展火焰图剖析（Flame-Chase）、Roofline / SOL 理论上限建模、原生算子编写与融合、6 门禁反作弊 + 5 阶段验收与同卡 4-Leg ABBA 标定，持续向下游交付权重无关的百倍级加速引擎，并将跨芯片优化规律与避坑账本（Kill Ledger）沉淀进 EvoKernel 记忆库与 MAP-Elites 质量多样性（QD）档案。
   - **上层应用 · Swarm B（自主材料科学发现蜂群 · Science RSI）**：立足于 Swarm A 锻造的跨芯片高速底座（完全解耦底层硬件与算子细节），基于统一 118 元素 DPA4C 模型高速迭代 DFT 数据微调、多温度/多成分长程分子动力学（MD）、Arrhenius / Van Hove / RDF 统计分析与 6 维物理防幻觉评审；正因为底座将单步 MD 从几十毫秒压至 ~1 毫秒，上层科研才能在相同预算内把模拟规模放大 1–2 个数量级，彻底告别低温扩散噪声。
   - **端到端分层闭环运行流（`workflows/dual_swarm_root`）**：
     ```text
     科研任务 / 预算 ─▶ 上层 Swarm B (`swarm_b_science_discovery`) 按工作负载包络向底层 DecoupledEngineRegistry 请求高速底座
       ├─ 命中高 SOL 已验证底座（如昇腾 v8_AscendC / v6_half_edge）─▶ 零重编译直接展开高速微调与长程 MD 迭代 ─▶ 6 维 Physics Rubric 验收 ─▶ 沉淀 Observation Graph & AutoSkills
       └─ 遇到低 SOL 算力瓶颈包络 ─▶ 向下异步发射 ComputeDemandSignal ─▶ Compute-ROI 门禁放行 ─▶ 底层 Swarm A (`swarm_a_flame_chase`) 检索 EvoKernel KB/Kill Ledger ─▶ 隔离 Cell 合成原生核 ─▶ SHA-256 不可变 Judge (6-Gate + 5-Stage + SOL/GRM) 验收 ─▶ 原子 OCI 白盒层升级底座并入库 ─▶ 上层 Swarm B 立即复用提速
     ```

3. **用了哪些技术（Tech Stack）**：  
   - **统一编排底座（v3.0 Clean-Core）**：融合 `NVlabs/kda` 隔离 Cell 与 5 阶段 Judge、`RSIBench-Infra` 原子白盒 OCI 层 / SOL / GRM 裁判、`EvoScientist` 因果观测图与 AutoSkills 蒸馏，并以 `humanfia/humanize`（`hmz`）编写 9 个标准 Flowverse 工作流（`workflows/`）+ `evomatter` / `accel-run` 统一 Python CLI（`pyproject.toml` + `src/evomatter/`）。
   - **三芯片原生算子栈**：华为昇腾 910（手写原生 **Ascend C** `dav-2201` 2-Kernel UB 常驻核 + 全 17 参融合 Adam + 零重捕获 `NPUGraph`）、摩尔线程 S5000（原生 MUSA C++ `.mu`/`.mubin` 知识种子 `141.49×`）、NVIDIA CUDA（自定义 **OpenAI Triton** 前反向核 + `CUDAGraph` 无头套件）。
   - **零依赖 3D 交互演示平台**：纯 Node.js + Canvas 60-FPS 3D 原子轨迹渲染 + SVG 科学图表（`web/`，5 页 Apple 极简风 Web 应用 + 实时加密完整性审计）。

4. **做到哪一步（Current Status · 2026-12-24，100% 实机测得）**：  
   - 详细周报与国产芯片排雷卡点记录见 **[PROGRESS.md](PROGRESS.md)**；完整学术规范见 **[docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)**。
   - **昇腾 910 实测**：原生 `v8_AscendC` 经真实 CANN Profiler 实证将每步 **`913 → 2`** 个核发射（`456.5×` 削减），`A08-S (256)` 达 **`0.736 ms`（`28.71×` vs v0 / `98.75×` vs LAMMPS）**，`Li₆PS₅Cl (416)` 达 **`1.085 ms`（`18.97×` vs v0 / `67.01×` vs LAMMPS）**，6/6 尺度（`N=13..3,328`）通过 KDA² 6 门禁（`dw_e0e1 == 0.0`、1,000 步 NVE 漂移 `1.31e-5 eV/atom/ps`）；`v6_train` 原生融合 Adam 达 **`5.29×`**；4 臂双 RSI 架构消融验证完整系统较冷启动提速 **`6.06×`**（有效命中率 `50% → 100%`）。
   - **权重无关解耦实证与 `981 ps` 真实 MD 汇总**（`540 ps` 6 温度 `Li₆PS₅Cl` + `297 ps` 三相卤素掺杂 `Li₇PS₆/Li₆PS₅Cl/Li₅PS₄Cl₂` = `837 ps` 电解质，加上 `144 ps` `2000 K` 熔融淬火液态 `AgPd` 合金 = **`981 ps` 总真实生产 MD**）：
     - 同一份 `libdpa4c_v8_ascendc.so`（`0` 重编译）跨 3 组不同后训练权重取得 **Speedup Retention `R = 0.9960–1.0058`**（[swarm_b_v2_evoscientist_campaign.json](evidence/swarm_b_v2_evoscientist_campaign.json)）；
     - Zenodo 18902499 PBEsol 5,000 步深度微调测试力 RMSE `156.6 → 69.1 meV/Å`；`Li₆PS₅Cl` `300–700 K` 阿伦尼乌斯 `R²=0.9801, Eₐ=0.130 eV`（[swarm_b_science_results.json](evidence/swarm_b_science_results.json)）；三相卤素掺杂 $D_{\mathrm{Li}}$ 单调提升 `+29%–34%`（[argyrodite_halide_doping_v8_long.json](evidence/argyrodite_halide_doping_v8_long.json)）。
   - **三芯片与自动化验证状态**：昇腾 910 与摩尔线程 S5000 已 100% 实机落盘；NVIDIA CUDA/Triton 前反向核与无头评测脚本已就绪（因共用 Colab 槽位暂缓上卡，待槽位空闲补齐实测 JSON）；`pytest` **16/16** 全绿 + **9/9** `hmz-core` 校验通过 + 3D Web 平台 **8/8** 实时完整性审计全绿。

---

## 仓库材料与完成度索引（Materials & Completion Index）

| 类别 | 关键文件 / 目录 | 说明 | 完成度 |
|---|---|---|---|
| **进度周报与卡点记录** | [PROGRESS.md](PROGRESS.md) | 按周记录研发进展、国产芯片踩坑/解法与下阶段计划 | **持续更新 (W1–W2)** |
| **技术架构白皮书与图稿** | [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md), [docs/assets/EvoMatter-16x9.png](docs/assets/EvoMatter-16x9.png) | 双 RSI 形式化规范、三芯片实测矩阵、解耦定理与 4K 架构图 | **100% 完成** |
| **核心包与不可变裁判** | [pyproject.toml](pyproject.toml), [src/evomatter/](src/evomatter/) | `evomatter` / `accel-run` CLI、SHA-256 锁定 `judge/`（6-Gate/5-Stage/SOL/GRM/Physics Rubric）、OCI 层与记忆库 | **100% 完成 & 审计全绿** |
| **隔离启动器与 9-Flow 编排** | [launcher/](launcher/), [workflows/](workflows/), [tasks/](tasks/), [skills/](skills/) | KDA `tightened()` 物理围栏、多芯片独占 Broker、9 个 `hmz` Flowverse 工作流与 6 份技能卡 | **100% 完成 (`hmz-core` 实测)** |
| **跨芯片原生算子引擎** | [engines/ascend_cann/](engines/ascend_cann/), [engines/common/](engines/common/), [engines/nvidia_cuda/](engines/nvidia_cuda/) | 昇腾 `v8_AscendC`（2-Kernel）+ `adam_fused17` + 半边核；CUDA 自定义 Triton 前反向核 | **昇腾/S5000 100% 实测；CUDA 就绪** |
| **自主材料科学实测** | [science/](science/), [knowledge/](knowledge/) | 981 ps 真实 MD 与扩散/阿伦尼乌斯/Van Hove 分析、22 条 EvoKernel KB、8 节点因果观测图 | **100% 完成** |
| **实机证据与 3D 轨迹** | [evidence/](evidence/) | 全部带哈希时间戳的实机 JSON 跑分、消融记录与 9 组三维原子轨迹 | **100% 完成** |
| **5 页 3D 交互 Web 原型** | [web/](web/) (`node web/server.mjs`) | 零依赖 Apple 极简风 5 页 3D 平台（Home / Research / Swarm / Laboratory / Evolution） | **100% 完成 (8/8 审计全绿)** |
| **统一自动化测试套件** | [tests/test_core_platform.py](tests/test_core_platform.py), [tests/test_hmz_flows.py](tests/test_hmz_flows.py) | 覆盖反作弊门禁、OCI 层、物理防幻觉裁判、9 个 Flowverse 与 CLI 的 16 项自动化测试 | **16/16 PASS** |

---

## Quickstart & Verification

### 1. Launch the Zero-Install 5-Page 3D Web App (Node.js only)

```powershell
node web/server.mjs
```

Open **`http://127.0.0.1:8787`**:
- **01 · Home**: Rotating 3D `Li₆PS₅Cl` crystal, natural-language prompt bar, and real-silicon KPI cards (`141.49×` S5000, `28.71×` Ascend `v8_AscendC`, `R²=0.980` Arrhenius).
- **02 · Research**: Material/hardware configurator, live EvoKernel KB retrieval, Swarm B v2.0 weight-agnostic decoupling table (`R = 0.9960–1.0058`), and 3-round (`2 ps → 6 ps → 30 ps`) 6-T escalation results.
- **03 · Swarm**: Interactive Dual-Swarm SVG architecture, live 4-Arm Dual-RSI Ablation (`6.06×`), L3 Meta-Evolution auto-rollback ledger, and live EventBus stream.
- **04 · Laboratory**: Synchronized dual 3D atomic trajectory player (`Li₆PS₅Cl` 250 K vs 300–700 K & `2000 K` Melt-Quench `AgPd`), synced MSD / Arrhenius / RDF / Van Hove `G_s(r, 10 ps)`, 20s Same-Budget comparison (`10.2 ps` via `v8_AscendC`), and 297 ps 3-Phase Halide-Doping mechanism.
- **05 · Evolution**: 3-chip fleet cards, MTT S5000 Time Machine (`1× → 141.49×`), real CANN Profiler Flame-Chart (`913 → 2` kernels), Multi-Scale Crossover (`v8_AscendC` vs `v6_half_edge`), KDA² 6-Gate scorecard, and one-click **Live Compare Integrity Audit** (`8/8 GREEN`).

### 2. Run the Unified 16/16 Verification Suite & CLI Audit

```powershell
uv run --python 3.13 --group dev pytest -v
uv run --python 3.13 --with-editable . evomatter audit --repo .
```

### 3. Headless NVIDIA CUDA / Triton Verification (Chip #3)

```powershell
node scripts/run_colab_h100.mjs
```
Uses collision-guarded ephemeral `google-colab-cli` sessions (`evomatter-*` prefix) to run the exact same KDA² 6-Gate + 4-Leg ABBA harness on NVIDIA CUDA (`engines/nvidia_cuda/triton_dpa4c_kernel.py` + `swarm_a_nvidia_triton_bench.py`).

---

## Clean-Core Repository Structure (v3.0)

```text
evomatter/
├── README.md                            # Project overview, materials index & quickstart
├── PROGRESS.md                          # Weekly engineering progress & domestic-GPU blocker log
├── LICENSE                              # MIT + NO CLAUDE License (MITNC-1.0)
├── THIRD_PARTY_NOTICES.md               # Upstream licenses (Apache-2.0 / MIT / CC-BY-4.0) & BibTeX citations
├── pyproject.toml                       # Installable package exposing `evomatter` & `accel-run` CLIs
├── src/evomatter/                       # Single-Source-of-Truth Core Package
│   ├── cli.py / accel_run.py            # Unified agent/judge CLI + cross-chip exclusive device runner
│   ├── judge/                           # [IMMUTABLE BOUNDARY] 6-Gate, 5-Stage + Rebind, SOL, GRM, Physics Rubric
│   ├── delivery/oci_layer.py            # RSIBench-Infra Deliver-Before-Optimize atomic OCI whitebox layers
│   ├── registry/engine_contract.py      # Weight-agnostic DecoupledEngineRegistry + ComputeDemandSignal + ROI
│   ├── memory/                          # EvoKernel UCB KB, Kernaut QD, Observation Graph, AutoSkills, EventBus
│   ├── tasks/spec.py                    # Unified `task.toml` discovery across Infra & Science tasks
│   ├── backends/broker.py               # Multi-chip AcceleratorBroker (`npu-smi`, `nvidia-smi`, `mthreads-gmi`)
│   └── meta/meta_evolution.py           # L3 Meta-Evolution regression gate with mandatory AUTO-ROLLBACK
├── launcher/                            # KDA-Grade Physical Isolation (`stage_cells`, `broker`, `launch`, `cellctl`)
├── workflows/                           # Official 9-Flow Humanize (`hmz`) Flowverse (`workflows/hmz.toml`)
├── tasks/                               # Frozen Task Contracts (`dpa4c/*` Infra + `science/*` Material Science)
├── engines/                             # Real Silicon Kernels (`ascend_cann/`, `common/`, `nvidia_cuda/`)
├── science/                             # Core MD Metrics, Dataset Prep & Live Experiments (`experiments/`)
├── skills/                              # Modular Chip Skills (4) + Distilled Science AutoSkills (2)
├── knowledge/                           # EvoKernel KB v1 (22 entries) + Persistent Observation Graph (8 obs)
├── evidence/                            # Verified Real-Silicon Receipts, Campaigns & 3D Trajectories
├── web/                                 # Zero-Install 5-Page 3D Web App (`http://127.0.0.1:8787`)
├── docs/                                # Formal Dual-RSI Architecture Spec (v3.0) & 4K Diagram
├── scripts/                             # Live Silicon Campaign & Report Runners
└── tests/                               # Unified 16/16 Pytest Verification Suite (`test_core_platform`, `test_hmz_flows`)
```

---

## Verified Real-Silicon Compute Matrix

| Vendor | Hardware | Access | Verified Status |
|---|---|---|---|
| **Huawei Ascend** | `Ascend910_9382` (Dual-Die, CANN 9.2.0) | HiDevLab / OpenLiBing SSH | **Live Primary Silicon**: `v8_AscendC` `28.71×` (`98.75×` vs LAMMPS), `913→2` kernels, `v6_train` `5.29×`, `981 ps` real MD, `R = 0.9960–1.0058` |
| **Moore Threads** | MTT S5000 (`MUSA`) | Official Cloud Benchmark | **Verified Knowledge Seed**: `1× → 141.4925×` (`T=612.12×`, `I=32.71×`, `app=95.30`, `Attempt #174184`) |
| **NVIDIA** | H100 / PRO 6000 / A100 | Google AI Ultra (`colab-cli`) | **Suite Armed**: Custom Triton Fwd/Bwd + `CUDAGraph` + headless 1-command runner ready (`scripts/run_colab_h100.mjs`) |

---

## Acknowledgments, Third-Party Notices & Citations

EvoMatter builds upon and gratefully acknowledges the following open-source projects, benchmarks, and scientific datasets (all adapted patterns are clean-room re-implemented for DPA4C & multi-chip accelerators and retain their original upstream attributions and licenses):

- **[Humanize (`hmz`)](https://github.com/humanfia/humanize)** (*Apache-2.0*, Copyright 2026 Zijian Zhang / Humanfia; Liu et al., `arXiv:2610.08900`) — Flowverse runtime API (`hmz>=0.4.5`) & `Outworlder` `Face` protocol.
- **[NVlabs/kda](https://github.com/NVlabs/kda)** (*Apache-2.0*, Copyright 2026 NVIDIA CORPORATION & AFFILIATES) — isolated cell staging, `tightened()` fence isolation, 5-stage judge & graph rebind, and EDA/KDA workflow patterns.
- **[GenSI-THUAIR/RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)** (*MIT*, Copyright 2026 RSIBench contributors; Wu et al., 2026) — Deliver-Before-Optimize OCI whitebox layer contract, analytical SOL Roofline scoring, and dual-track GRM compliance/blame rubric.
- **[EvoScientist/EvoScientist](https://github.com/EvoScientist/EvoScientist)** (*Apache-2.0*, Copyright 2026 EvoScientist; Lyu, Zhang et al., `arXiv:2603.08127`) — persistent causal observation graph, AutoSkills distillation, and independent physics rubric grading patterns.
- **[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499)** (*CC-BY-4.0*, A. Poletayev, 2026) — PBEsol DFT dataset for `Li₆PS₅Cl` / argyrodite electrolytes (downloaded & split on demand via `science/datasets/prepare_li6ps5cl.py`; raw data not redistributed).
- **DeePMD-kit / DPA literature** (Wang et al., *Comput. Phys. Comm.* 2018) — cited for the DPA4C interatomic potential formulation (`deepmd-kit` LGPL-3.0 code is not vendored or linked).

Full copyright statements, Apache-2.0 / MIT verbatim license texts, modification notices, and BibTeX citations are provided in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

---

## License

EvoMatter's original code, kernels, workflows, and documentation are licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Third-party dependencies, datasets, and upstream notices remain governed by their respective licenses as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
