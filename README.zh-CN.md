<div align="center">

# EvoMatter

**以自进化跨芯片算力底座驱动的自主材料发现平台**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/协议-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
  <a href="PROGRESS.md"><img src="https://img.shields.io/badge/进度-研发周报-0D9488?style=for-the-badge" alt="研发周报" /></a>
</p>

**Hackbridge × neXus AI Hackathon 2027 · 赛道 03：AI for Science（科学智能）**  
团队：**RSI AI for Scientific Discovery**

</div>

![EvoMatter 分层双蜂群架构图](docs/assets/EvoMatter-16x9.png)

---

## 为什么做 EvoMatter？

通用大原子模型（如覆盖 118 种元素的 DPA4C）让 AI 能够以接近量子力学的精度模拟几乎任何材料，但真正的「自主材料发现」一直被两道墙卡死：

1. **模拟引擎太慢。** 原生 PyTorch 每算一步分子动力学（MD）要发射数百个碎算子，单步耗时 20–73 毫秒。无论是 NVIDIA GPU 还是国产算力芯片，跑纳秒级动力学与多轮微调都慢到无法形成闭环。
2. **AI 科研缺乏物理验真。** 现有的 AI Scientist 只会把慢速模拟当黑盒调用，很少在真实的 MD 轨迹里检查化学键是否断裂、能量是否守恒，更无法根据失败原因自动回补缺失的量子力学（DFT）训练数据。

**EvoMatter 的解法很直接：把「算力底座进化」和「材料科学发现」解耦成上下两层自进化蜂群。**

---

## 核心架构：上下分层、彻底解耦

基于 [Humanize (`hmz`)](https://github.com/humanfia/humanize) 编排框架与 SHA-256 锁定的只读裁判，两个蜂群各司其职：

- **底层底座 · Swarm A（跨芯片引擎自进化）**  
  负责全链路性能诊断，针对不同芯片编写融合原生算子（CUDA、昇腾 Ascend C、摩尔线程 MUSA），在洁净室里通过精度与能量守恒校验后，发布**与模型权重无关**的高速引擎。
- **核心主角 · Swarm B（自主材料科学发现）**  
  完全不碰底层核代码。它直接热切换微调后的模型权重到 Swarm A 的高速引擎上（**零重编译**），自主跑通「提出假设 → 亚秒微调 → 真机 MD 验收 → 诊断失败 → 补帧迭代」闭环，直到全部物理红线达标。

```mermaid
flowchart TB
    Goal(["材料科研目标"]) --> B1["Swarm B · 自主材料科学家"]

    subgraph SB["核心主角层 · Swarm B（零底层核代码修改）"]
        direction LR
        B1 --> B2["亚秒级微调"]
        B2 --> B3["真机运行 MD"]
        B3 --> B4{"4 项物理红线全绿？"}
        B4 -- "否 · 诊断失败并定向补真 DFT 帧" --> B2
        B4 -- "是 · 自动早停" --> B5(["收敛材料与技能卡"])
    end

    B3 -. "发现跨芯片算力瓶颈" .-> A1

    subgraph SA["底层算力底座 · Swarm A（跨芯片引擎自进化）"]
        direction LR
        A1["整引擎性能诊断"] --> A2["原生算子合成"]
        A2 --> A3["SHA-256 不可变物理裁判"]
        A3 --> A4["权重无关引擎注册表"]
    end

    A4 == "零重编译热切换权重" ==> B2
```

---

## 核心成果：Swarm B 双跨领域闭环收敛

Swarm B 不刷静态榜单，而是从 100% 真实 DFT 数据集的**零样本惨败**出发（零合成标签、零测试集泄漏），靠 MD 轨迹反馈自主补帧迭代，直到精度与物理红线全部通过：

| 真实科学场景（100% 真实 DFT） | 初始零样本表现 | 自主诊断与主动补帧 | 终轮收敛（4/4 红线全绿） | 微调耗时 |
|---|---|---|---|---|
| **固态电池电解质**<br>Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂（Zenodo PBEsol） | **3/4 失败** — 力误差 153.2 meV/Å，卤素电导率排序完全颠倒 | 定位未见组分 Li₅PS₄Cl₂ 轨迹分歧过高，仅从数据池定向抽取 **6.1%**（366 帧） | **第 2 轮自动早停** — 力误差降至 **65.5 meV/Å**，卤素增强规律修复，Arrhenius R² = 0.997 | RTX PRO 6000 **0.54 秒**（零重编译） |
| **液态水氢键网络**<br>512 个水分子 / 1,536 原子 @ 300 K（全新氢元素） | **4/4 全败** — 力误差 466.9 meV/Å，近 19% 的水分子发生断键 | 经过 4 轮基于不确定度的主动采样，逐轮消除断键与径向分布坍缩 | **第 4 轮自动早停** — 力误差降至 **42.9 meV/Å**（下降 10.9 倍），**100% 完整水分子**，复现实验水结构峰 | **2.80 秒** 完成 1.2 万步微调（零重编译） |

此外，Swarm B 已落地**本地 Humanize (`hmz 0.4.5`) 控制面 → 远端无状态异构算力面（GPU/NPU 节点零安装 `hmz`）**架构，通过 SSH / Colab-CLI 统一编排华为昇腾 910B4 与 NVIDIA L4，完成 **9/9 项真机实测全绿**（支持 `evomatter sb run-hmz --journal ... --resume` 断点续跑）：

| 本地 `hmz 0.4.5` 真机实验 | 异构算力面 | 自主纠偏与收敛路径 | 真机验收结果 |
|---|---|---|---|
| **跨芯片液态水**（`H2O-PBE0TS`, 1,536 原子） | 昇腾 910B4 ↔ NVIDIA L4 | 昇腾 R1（3/8 失败）→ L4 3 轮 QBC → 双成员 `.npz` 零重编译热切换 → 昇腾 R2 | **8/8 全绿**（`F=44.35`, `100%` H₂O, 昇腾实时 `σ_F=18.34`, `R=1.00`） |
| **跨芯片三组分电池**（`Li5/Li6/Li7`） | 昇腾 910B4 ↔ NVIDIA L4 | 昇腾 R1（3/6 失败, `F=155.9`）→ L4 2 轮 QBC → 双成员 `.npz` 热切换 → 昇腾 R2 | **6/6 全绿**（`F=66.13`, `E_sh=2.32`, 昇腾实时 `σ_F=14.06`, `R=1.00`） |
| **跨芯片液态金属合金**（`Ag50Pd50`, `A08.tar.gz`） | 昇腾 910B4 ↔ NVIDIA L4 | 昇腾 R1（3/5）→ L4 QBC（`0.45 s`）→ 昇腾 R2→R3 外环 `EXTEND_MD_HORIZON`（`24→48 ps`） | **5/5 全绿**（`F=18.85`, 昇腾实时 `σ_F=12.75`, `MSD=16.68 Å²`, `R=1.00`） |
| **完整 9 门禁固态电池双环闭环** | NVIDIA L4（`sm_89` 零溢出） | R1（4/9）→ 内环微调 2 轮（8/9, `1.35 s`）→ 外环 `EXTEND_MD_HORIZON`（`500→937.5 ps`, 零重训） | **9/9 全绿**（`F=63.83`, 卤素 `1.46×`, `R²=0.964`, `β₃₀₀=0.777`, `R=0.996`） |
| **外环零重训三联自纠错 + 三分支锦标赛** | 昇腾 910B4 + NVIDIA L4 | `REDUCE_TIMESTEP`（水 `2.0→1.0 fs`）、`LOWER_TEMPERATURE`（`Li3InCl6 1650→1350 K`）、`EXTEND_MD_HORIZON` 与昇腾三分支并发比选 | **全部通过（零无效微调）**，由 `protocol_state.json` 确定性持久化 |

除上述闭环外，Swarm B 还在同一套零重编译底座上累计完成了 **293.5 纳秒**真机分子动力学模拟，横跨 **11 类材料体系**、**2 个固固电池界面**与 **22 种元素**，沉淀 **15 份科学技能卡 + 4 份经工具契约校验的 Swarm B 操作技能卡**。  
→ 全部 11 波科研实测数据详见 **[科研与演进全纪实](docs/CAMPAIGN_CHRONICLE.md)**。

---

## 跨芯片算力底座：Swarm A 实机成绩单

以下所有加速比均来自真实硬件实测，严格满足纯 FP32 精度对齐与千步 NVE 能量守恒：

| 异构加速芯片 | 生产级原生引擎 | 推理与分子动力学加速 | 训练加速 | 关键实测验证 |
|---|---|---|---|---|
| **NVIDIA RTX PRO 6000**（Blackwell, CUDA 13） | 独立 CUDA（`v13`、`v14_batch_md`、`v22_train`） | 单副本最高 **264×** · 批量 MD 达 **12,215 ns/day**（比 LAMMPS 快 **10,278×**） | 原生训练 **99–149×** · 5,000 步微调仅需 **0.81 秒** | 零寄存器溢出；能量与力完全自洽 |
| **华为昇腾 910C**（CANN 9.2） | 原生 Ascend C（`v8_AscendC`） | 核发射从 **913 压至 2 次**（比 PyTorch 快 **28.7×** / 比 LAMMPS 快 **98.8×**） | 融合训练 **5.3×**（5 步误差 `2.4e-7`） | 微调后热切换权重加速保留率 99.6–100.6% |
| **华为昇腾 910B4**（CANN 9.0） | 纯 `libascendcl.so`（不依赖 `torch_npu`） | **16/16 化学体系**全通过（0.87–1.60 毫秒/步，覆盖 21 元素） | 融合优化器 19.3 微秒/步（对比 FP64 误差 `1.7e-8`） | 14 组独立千步 NVE 能量守恒全通过 |
| **摩尔线程 S5000**（MUSA） | 原生 MUSA C++（跨芯片知识库起点） | 推理 **32.7×**（官方云端总分 **141.5×**） | 训练 **612.1×**（官方云端实测） | 提炼 20 条跨芯片优化与避坑经验规则 |

---

## 30 秒快速上手

无需 GPU，在任意装有 Node.js 18+ 与 Python 3.11+ 的电脑上即可直接启动 3D 交互演示台、回放压缩后的真实分子轨迹并复验全部测试：

```powershell
# 1. 启动零依赖 5 页 3D Web 演示台（浏览器打开 http://127.0.0.1:8787）
node web/server.mjs

# 2. 运行全部 40 项自动化测试、SHA-256 裁判锁、技能契约与单一数据源一致性审计
pytest -v
python -m evomatter audit --repo .
python -m evomatter sb lint-skills --repo .

# 3. 在终端一键输出基于真机证据的双蜂群核心战报
python -m evomatter demo
```

---

## 仓库目录一览

```text
evomatter/
├── src/evomatter/       # 核心运行时、Option-C Swarm B 策略引擎、SHA-256 只读裁判与引擎注册表
├── workflows/           # 10 个 Humanize (hmz) 标准工作流（覆盖 Swarm A、Swarm B 与元进化）
├── launcher/            # 隔离构建/评测沙盒与多芯片独占任务调度器
├── engines/             # NVIDIA CUDA、华为昇腾 Ascend C 独立生产引擎与公共基准参考
├── scripts/             # 主角闭环脚本、无状态远端 GPU/NPU 计算工人与指标清单生成器
├── web/                 # 零构建模块化 3D Web 演示台与 39 项实时数据完整性审计器
├── evidence/            # 真机硬件实测 JSON 凭据、统一指标清单与 gzip 压缩 3D 轨迹
├── science/ & skills/   # 分子动力学物理指标库、数据准备脚本与 23 份模块化技能卡
├── docs/                # 架构设计白皮书、Wave 0–11 完整实测纪实与 4K 架构图
└── tests/               # 40 项自动化测试（覆盖不可变裁判、真实 hmz 0.4.5 工作流、分诊与 CLI）
```

---

## 延伸阅读

- **[分层双 RSI 架构白皮书](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)** — 解耦设计原理、整引擎诊断 vs 单算子切片对比、防作弊裁判机制。
- **[科研与演进全纪实](docs/CAMPAIGN_CHRONICLE.md)** — 全部 11 波材料探索、293.5 纳秒 MD 明细、CUDA `v9 → v22` 与昇腾 `6 → 16` 完整实测表。
- **[研发周报与排雷日志](PROGRESS.md)** — 每周里程碑、国产芯片硬件踩坑解决方案与仓库重构记录。

---

## 开源协议与致谢

EvoMatter 诚挚致谢并遵循以下开源项目与公开数据集的归属及协议：[Humanize (`hmz`)](https://github.com/humanfia/humanize)（Apache-2.0）、[NVlabs/kda](https://github.com/NVlabs/kda)（Apache-2.0）、[RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)（MIT）、[EvoScientist](https://github.com/EvoScientist/EvoScientist)（Apache-2.0）、[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499) PBEsol 数据集（CC-BY-4.0）以及 DeepModeling `H2O-PBE0TS-MD` 液态水数据集。完整协议文本与 BibTeX 引用见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

本项目原创代码、算子与文档采用 **[MIT + NO CLAUDE 协议（MITNC-1.0）](LICENSE)** 开源。
