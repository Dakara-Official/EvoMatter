# EvoMatter 每周研发进度与国产芯片适配日志（Weekly Progress Log）

> 队伍：**RSI AI for Scientific Discovery** ｜ 赛道：**Hackbridge × neXus 2027 · Track 03 AI for Science**  
> 本日志按周记录关键进展、实机指标以及国产异构芯片适配中的真实卡点与排雷解法，便于导师与评委快速审阅。

---

## Week 2（2026-12-21 – 2026-12-24）：昇腾原生 Ascend C 突破、981 ps 自主科研与 v3.0 架构重构

### 1. 本周已完成
- **华为昇腾 910 原生算子突破（Swarm A）**：
  - 手写原生 Ascend C（`dav-2201`）UB 常驻 2-Kernel 推理引擎 `v8_AscendC`（`engines/ascend_cann/dpa4c_v8_ascendc.asc`），经真实 `torch_npu.profiler` 实证将每步 **`913` 次 ACLNN 核发射坍缩至仅 `2` 个原生核（`456.5×` 削减）**：
    - `A08-S (256)`：`0.736 ms`（**`28.71×`** vs `v0` / **`98.75×`** vs LAMMPS `72.7 ms`）
    - `Li₆PS₅Cl (416)`：`1.085 ms`（**`18.97×`** vs `v0` / **`67.01×`** vs LAMMPS）
    - `OddN_13`：`0.126 ms`（**`157.3×`** vs `v0`），6/6 尺度（`N=13..3,328`）全部通过 KDA² 6 门禁（`dw_e0e1 == 0.0`、`max|ΔF| < 1e-5`、1,000 步 NVE 漂移 `1.31e-5 eV/atom/ps`）。
  - 实现原生 Ascend C 全 17 参数融合 Adam 训练核（`adam_fused17_ascendc.asc`），`A08 (B=16)` 提速 **`5.29×`**（5 步轨迹误差 `2.38e-7`）。
  - 完成昇腾 910 实机 **4 臂耦合双 RSI 架构消融**：完整架构较冷启动单闭环端到端 MD 提速 **`6.06×`**（有效命中率 `50% → 100%`），并实证大超胞 `N=3,328` 上 AI Cube 路径（`v6_half_edge: 7.44 ms`）反超纯 AIV `v8`（`7.88 ms`），直接印证 MAP-Elites 多尺度路由的必要性。
- **权重无关解耦实证与 981 ps 自主材料发现（Swarm B）**：
  - 在昇腾 910 上用**同一份 `libdpa4c_v8_ascendc.so`（`0` 次重编译）**跨 3 组后训练权重（118 元素基座、5k 步 PBEsol 固态电解质微调、AgPd 合金微调）实测取得 **Speedup Retention `R = 0.9960–1.0058`**，证明 Swarm A（算子进化）与 Swarm B（科学发现）可按工作负载包络干净解耦。
  - 基于 Zenodo 18902499 PBEsol DFT 数据完成 5,000 步深度微调（测试力 RMSE `156.6 → 69.1 meV/Å`），累计运行 **`981 ps`** 真实分子动力学：6 温度 `Li₆PS₅Cl`（`540 ps`，`300–700 K` 阿伦尼乌斯 `R²=0.9801, Eₐ=0.130 eV`）、三相卤素掺杂 `Li₇PS₆ → Li₆PS₅Cl → Li₅PS₄Cl₂`（`297 ps`，$D_{\mathrm{Li}}$ 单调提升 `+29%–34%`）、`2000 K` 熔融淬火液态 `AgPd` 合金（`144 ps`）。
- **EvoMatter v3.0 精炼重构与 3D Web 原型上线**：
  - 强参考 `NVlabs/kda × RSIBench-Infra × EvoScientist × Humanize (hmz)` 完成 `src/evomatter/` + `launcher/` + 9-Flow `workflows/` 重构，采用 **MITNC-1.0** 协议，全部 `9/9` 工作流经真实 `hmz-core` 校验、`pytest` **16/16** 全通过，5 页 3D Web 平台（`web/`）**8/8** 实时完整性审计全绿。

### 2. 本周遇到的国产芯片卡点与排雷解法（供导师审阅）
| 卡点编号 | 芯片 / 环境 | 真实卡点现象 | 定位与工程解法 |
|---|---|---|---|
| **KILL-008** | 华为昇腾 910 (`dav-2201`) | Ascend C 原生核使用 `vrec`/`vrsqrt` 指令时力误差骤升至 `4e-3 eV/Å`，被 6 门禁拦截 | 定位为 `dav-2201` 硬件倒数指令仅约 10-bit 精度；改为 `Div + Sqrt` 后恢复 FP32 `0 ULP` 级精度（`< 1e-5`） |
| **OPT-INF-005** | 华为昇腾 910 (`NPUGraph`) | 600 K 高温 MD 中每 ~20 步邻居数变化触发 `NPUGraph` 重捕获，端到端耗时退化至 `22.2 ms/step` | 设计固定容量静态缓冲 + 零重捕获图复播机制，512 次邻居表重建实现 **`0` 次重捕获** |
| **UB-TILE** | 华为昇腾 910 (`192 KiB` UB) | 初版 `v8` UB 分配触发 `168 → 176` slot 溢出编译失败 | 通过施工契约预计算精确内存预算（`109.3 + 66.0 + 6.0 + 1.5 = 182.8 KiB < 192 KiB`）并采用 `TILE=96` 一次性过编 |
| **KILL-003** | 昇腾 910 & MTT S5000 | 推理链路开启朴素 `BF16` autocast 导致 `force_rmse = 0.166 eV/Å` 物理崩溃 | 写入跨芯片 Kill Ledger 永久拦截；推理严格守 FP32 / 6-term Ozaki，仅训练反向/混合矩阵按门禁使用低精度 |
| **SLOT-GUARD** | NVIDIA Colab (Chip #3) | 团队共用 Google AI Ultra 槽位存在并发占卡风险 | 编写 `scripts/run_colab_h100.mjs` 碰撞检测与 `evomatter-*` 隔离前缀，待槽位空闲即一键补齐 NVIDIA Triton 实测数据 |

---

## Week 1（2026-12-16 – 2026-12-20）：S5000 底座冲刺、118 元素兼容性排雷与项目立项

### 1. 本周已完成
- **摩尔线程 MTT S5000 实机冲刺与知识库蒸馏**：
  - 在官方云端 S5000 上完成 DPA4C Nano 从 `1×` 迭代至 **`141.4925×`**（`Attempt #174184`，训练 `612.12×`、推理 `32.71×`、应用分 `95.30`），将跨芯片可迁移优化规律（`OPT-*`）与失败教训（如软件自旋栅栏 `25–75 µs` 悬崖 `KILL-001`、寄存器溢出 `KILL-006`）沉淀为 `knowledge/evokernel_kb_v1.json` 初始种子与 `evidence/replay_s5000.json`。
- **118 元素跨体系模型兼容性排雷**：
  - 验证预训练权重 `pretrained-dev.pt` 原生覆盖全周期表 118 种元素（`Li/P/S/Cl/Sn/Ag/Pd` 均有非零嵌入），确认同一套优化计算引擎可同时支撑“固态电池电解质 `Li₆PS₅Cl`”与“液态金属合金 `AgPd`”两大科学场景。
- **公开仓库初始化与异构算力连通**：
  - 打通华为昇腾 910（OpenLiBing SSH）与 Google Colab 无头环境，建立公开仓库 `Dakara-Official/EvoMatter` 并完成 Zenodo 18902499 PBEsol 数据集接入。

---

## 下周计划（Week 3 · 冲刺 CP2）
1. **补齐第三芯片 NVIDIA CUDA 实测**：在槽位空闲窗口运行 `node scripts/run_colab_h100.mjs`，产出 `evidence/swarm_a_nvidia_v3_full.json`，形成 **MTT S5000 × 华为昇腾 910 × NVIDIA CUDA/Triton** 三芯片完整实测矩阵。
2. **大超胞混合核探索**：基于 `N=3,328` 实测拐点推进 `v9_HybridCubeAIV`（Ascend C 边特征核 + AI Cube FittingNet），目标将 3,328 原子超胞压入 `4 ms/step` 内。
3. **自主科学扩展与 CP2 样片录制**：在 `Br/Cl` 混掺大超胞（`N=3,328`, `100 ps`）上运行 Swarm B → Swarm A 异步 `ComputeDemandSignal` 实机闭环，并录制 1 分钟 CP2 演示视频。
