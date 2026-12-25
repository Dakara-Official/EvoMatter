<div align="center">

# EvoMatter

**基于自进化跨芯片算力底座的解耦双蜂群自主材料科研 RSI 平台**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/协议-MITNC--1.0-4338CA?style=for-the-badge" alt="MITNC-1.0" /></a>
  <a href="PROGRESS.md"><img src="https://img.shields.io/badge/周报-W1–W2%20实测-0D9488?style=for-the-badge" alt="每周进度" /></a>
</p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

**Hackbridge × neXus AI Hackathon 2027 · 赛道 03：AI for Science（科学智能）**  
团队：**RSI AI for Scientific Discovery**

</div>

> **以自进化的跨芯片异构算力底座，驱动自主材料科研高速收敛。**  
> **Swarm A（算力底座）**持续在多款异构芯片上进化权重无关的 `10–10,000×` 级大原子模型（MLIP）引擎；立足于该底座（零重编译、`R ≈ 1.00`），**Swarm B（科研主角）**自主运行 `科学假设 → 亚秒微调 → 真机 MD 验收 → 物理失败诊断 → 多轮迭代直至全绿早停` 闭环。

![EvoMatter 分层双 RSI 架构图](docs/assets/EvoMatter-16x9.png)

---

## 1. 核心理念：基于 Humanize (`hmz`) 的解耦双蜂群 RSI

通用大原子模型（如全 118 元素 DPA4C）在国产异构芯片与旗舰 GPU 上面临双重瓶颈：原始 PyTorch 微调与分子动力学（MD）单步耗时 `20–73 ms`，导致低温扩散模拟深陷统计噪声；同时现有 AI Scientist 只能被动调用固定慢速引擎，缺乏物理守恒与防幻觉闭环门禁。

EvoMatter 在 **Humanize2（`hmz-core`，`9/9` 标准工作流）**上通过权重无关契约（`DecoupledEngineRegistry`）与 SHA-256 不可变裁判边界（`src/evomatter/judge/`）纵向解耦两大递归自我改进（RSI）蜂群：

- **底层底座 · Swarm A（跨芯片整引擎算力 RSI）**：开展 `D1–D5` 整引擎瓶颈诊断，在隔离 KDA `tightened()` Cell 中合成原生算子，通过 6 门禁反作弊 + 5 阶段私有留出集 + 千步 NVE 守恒验收，并以原子 OCI 白盒层发布至注册表与 `102` 生态位 MAP-Elites QD 档案。
- **核心主角 · Swarm B（自主材料科学发现 RSI）**：完全解耦底层核代码（`read_only("./engines")`），零重编译调用高速底座完成 `假设 → 亚秒微调 → 批量 MD 验收 → 失败诊断 → 多轮收敛`；遇到低 SOL 算力瓶颈时异步发射 `ComputeDemandSignal` 驱动 Swarm A 进化。
- **L3 元进化控制器（`meta_evolution`）**：优化搜索与配额策略并在回归时强制 **AUTO-ROLLBACK**，严格禁止触碰不可变裁判。

```text
科研目标 ─▶ Swarm B (`swarm_b_science_discovery`) 向 `DecoupledEngineRegistry` 请求高速底座（0 重编译, R ≈ 1.00）
  ├─ 命中高 SOL 引擎 ─▶ 科学假设 ─▶ 亚秒微调 (CUDA v22) ─▶ 批量 MD (v14/昇腾 v8) ─▶ 独立物理评审
  │     └─ 任一门禁失败 ─▶ 失败诊断 & QBC 定向补帧 ─▶ 多轮迭代直至 4/4 ALL GREEN ─▶ 自动蒸馏 AutoSkill
  └─ 低 SOL 算力瓶颈  ─▶ ComputeDemandSignal ─▶ ROI 门禁 ─▶ Swarm A 整引擎 RSI ─▶ 不可变裁判 ─▶ 原子 OCI 发布
```

---

## 2. 主角高光：Swarm B 双跨领域迭代微调 ⇄ MD 闭环收敛

两大跨领域场景均采用 **`100%` 真实 DFT 数据集**、**零合成标签、零测试泄漏、零内核重编译（`R ≈ 1.00`）**，仅当 `4/4` 物理与精度门禁全绿时自动早停：

| 领域与真实 DFT 数据 | `Iter 0`（零样本失败） | 自主诊断与主动补帧循环 | 终轮收敛（`4/4 ALL GREEN`） | 速度、保留度与技能卡 |
|---|---|---|---|---|
| **固态电池电解质**（`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`，`28,100` 帧 Zenodo 18902499 PBEsol） | **`1/4 GREEN`（3 硬失败）** · `F-RMSE = 153.2 meV/Å`，卤素排序倒置（`Li₅ 550 < Li₇ 822`），`300 K β = 0.544` | `Iter 1`（`96` 帧 `Li₆` 种子）暴露未见 `Li₅` 外推超标（`87.8`）与在轨分歧 `σ_F(MD) = 24.43 ≥ 18` → QBC 仅采 **`366` 帧（6k 池的 `6.1%`）** | **`Iter 2` 自动早停**：**`F-RMSE = 65.5 meV/Å`**，`E(sh) = 2.46`，`σ_F(MD) = 12.11`，卤素增强修复（`Li₅ 702 > Li₇ 636 mS/cm`），`R² = 0.9967`，`300 K β = 0.806`，`NVE < 1e-6` | `CUDA v22` **`0.540 s` 微调** · `19.47 ns` MD · `R = 0.9992` · [AutoSkill #14](skills/science-iterative-md-convergence/SKILL.md)（[实据](evidence/swarm_b_iterative_md_convergence_battery.json)） |
| **共价液态水氢键网络**（官方 `H2O-PBE0TS-MD`，`512` H₂O / `1,536` 原子 @ `300 K`，第 22 元素 `H Z=1`） | **`0/4 GREEN`（全线崩塌）** · `F-RMSE = 466.9 meV/Å`，仅 **`81.25%` 完整 H₂O**（`O–H` 断键），`g_OO` 坍缩至 `2.425 Å` | `Iter 1 → 3` Bootstrap QBC（`12 → 60 → 132` 帧）将 `F-RMSE` 压至 `52.2` 并恢复 `100%` 完整 H₂O；`W4` 捕获 `σ_F(MD) = 37.29 ≥ 32` 触发终轮 | **`Iter 4` 自动早停**：**`F-RMSE = 42.9 meV/Å`（降 `10.9×`）**，`E(sh) = 0.375`，**`100.0%` 完整 H₂O**（`d_OH = 0.981 Å`），复现 PRL-2018 `g_OO`（`r₁ = 2.725 Å, g₁ = 3.021`），`σ_F = 15.94`，`NVE = 5.96e-6` | `CUDA v22` **`2.799 s` 微调**（`12k` 步） · `R = 1.0111` · `0` 重编译 · [AutoSkill #15](skills/science-liquid-water-hbond-md/SKILL.md)（[实据](evidence/swarm_b_iterative_md_convergence_water.json)） |

- **全流程真机端到端 `evomatter run-swarms`（`53.95 s`，`3/3` 阶段 `exit_code = 0`）**：  
  在 `hmz-core` 实时跑通 `v13/v14` + `v22` + Swarm B `Iter 0 → 2` 微循环（`153.2 → 64.1 meV/Å`，全绿）与防幻觉拦截（[hmz](evidence/hmz_live_dual_swarm_nvidia_pro6000.json)，[trace](evidence/e2e_dual_swarm_demo_trace_pro6000.json)）。

---

## 3. 跨芯片算力底座：Swarm A 整引擎 RSI 架构

针对原子力场强二阶导耦合与多副本 MD 特性，Swarm A 用 **5 个 MLIP 原生 Humanize 工作流**替代传统 LLM 单算子切片：

- `swarm_a_whole_engine_diagnosis`（`profile → scan → freeze`）：面向 `D1–D5` 全链路的 SOL / Roofline / 火焰图整引擎诊断。
- `swarm_a_flame_chase` & `swarm_a_ralph_loop`：基于 `tightened()` 物理围栏与独占 Broker 的隔离 Cell 原生核合成冲刺。
- `swarm_a_cleanroom_release`（`intake → certify → promote`）：RSIBench-Infra OCI 洁净室构建 + 6 门禁/5 阶段/NVE/`R≈1.00` 认证并晋升至 `DecoupledEngineRegistry`。
- `swarm_a_daily_meeting`：跨模型独立评审与 SOL 优先级协同。

*（加上 Swarm B 的 `swarm_b_science_discovery` / `swarm_b_autoskill_distill` 与 `dual_swarm_root` / `meta_evolution`，共 `9/9` 实测工作流，详见 [workflows/hmz.toml](workflows/hmz.toml)。）*

| 异构芯片底座 | 生产级原生引擎栈 | 推理 / 批量 MD 峰值 | 训练峰值（纯 FP32 / 原生） | 实机验收与物理门禁 |
|---|---|---|---|---|
| **NVIDIA RTX PRO 6000 Blackwell**（`sm_120`, 96 GB） | 独立 `CUDA v13`、`v14_batch_md`、`v22_train`（`0B` 溢出，`allow_tf32=False`） | **`v13`**：`0.0304 ms`（`197.7×`），`16,385` 原子 `0.2951 ms`（`264.3×`），NVE `2,044×` LAMMPS · **`v14_batch_md` (`R=32`)**：**`12,214.6 ns/day`（`10,278×` LAMMPS）** | **`v22`**（`14` 个原生 CUDA 核）：**`149.28×`**（`B=8`）、**`140.61×`**（`A08`）、**`99.48×`**（`B=32`），**`0.809 s` 5k PBEsol 微调**（`118.9×` vs `v0`） | `7/7` 尺度 + `R=1..32` 全绿，`dw=0.0`，`conv=1.000000`（[v13](evidence/swarm_a_nvidia_v13_scale.json)、[v14](evidence/swarm_a_nvidia_v14_batch_md.json)、[v22](evidence/swarm_a_nvidia_v22_train.json)） |
| **华为昇腾 910C**（`Ascend910_9382`, CANN 9.2.0） | 原生 Ascend C `v8_AscendC`（`2` 核 UB 常驻）+ `adam_fused17` | **`913 → 2` 核发射（`456.5×` 削减）** · `A08-S`: `0.736 ms`（`28.71×` / `98.8×` LAMMPS） · `Li416`: `1.085 ms`（`18.97×`） | `v6_train`：**`5.29×`**（`A08 B=16`，`2.38e-7` 5 步误差） | `6/6` 尺度全绿，NVE `1.31e-5`，**`R = 0.9960–1.0058`**（`0` 重编译），4 臂消融 **`6.06×`**（[v8](evidence/swarm_a_ascend_v8_ascendc.json)、[消融](evidence/dual_rsi_4arm_arch_ablation_ascend.json)） |
| **华为昇腾 910B4**（`dav-2201`, CANN 9.0.0） | 纯 `libascendcl.so` `v8_AscendC` + `adam_fused17`（零 `torch_npu`） | **`16/16` 化学组分全绿**（`0.87–1.60 ms`，`10` 大体系 + `2` 固固界面，`21` 元素，`0` 重编译） | 纯 ACL `adam_fused17`：`19.3 µs/step`（`1.70e-8` vs FP64） | **`14×` 千步纯 ACL NVE 全绿**（`4.96e-9..7.91e-4 eV/at/ps`，`dw=0.0`）（[16 组分实据](evidence/ascend_910b4_v8_16chem_21elem.json)） |
| **摩尔线程 MTT S5000**（`MUSA`） | 原生 MUSA C++ `.mu`/`.mubin`（知识种子 `v19` / Attempt `#174184`） | **`141.4925×` 综合提速**（推理 `32.71×`，应用分 `95.30`） | 训练 `612.12×`（官方云端评测） | 蒸馏 `14` 条 `OPT-*` 与 `6` 条 `KILL-*` 跨芯片规则（[回放](evidence/replay_s5000.json)） |

---

## 4. 通用底座零样本泛化图谱（累计 `293.53 ns` 真实 MD）

依托同一套零重编译算力底座，Swarm B 累计产出 **`293.53 ns`** 真机 MD（Wave 0–11 通用图谱 `273.38 ns` + 双领域迭代收敛 `20.15 ns`），横跨 **`11` 大材料体系 + `2` 个固固电池界面**、**`22` 种化学元素**、**`4` 次物理评审自主纠错**、**`15` 份科学 AutoSkills**、**`49` 条 KB**、**`102` QD 精英**与 **`61` 个观测节点（`12` 条避坑）**：

| 零样本涌现科学成果 | 真机定量实证亮点 |
|---|---|
| **四骨架势垒阶梯** | 零样本复现全固态阴离子排序：软硫化物（`0.130–0.145 eV`）`<` 卤化物（`0.210–0.469 eV`）`<` 氧化物（`0.181–0.249 eV`）`<` 氧卤反钙钛矿 `Li₃OCl`（`0.571 eV`, `T_m < 900 K`）。 |
| **超越锂电与双 `2×2` 规律** | 普适 `2×2` 离子×阴离子规律（`NASICON Na⁺ 0.181 eV`、`Na₃PS₄-Cl >3,620×` 激活 / `0.145 eV` 及首次 `300 K` 室温钠电扩散 `36.2 mS/cm, β=0.875`）+ `hcp` (1D) → `ccp` (3D) 多晶型规律 + `Sc < In < Y` 周期律。 |
| **自主贝叶斯与主动学习** | 3 轮 GP-UCB 共掺杂（`12/25` 点省 `52%` 算力，误差 `<1%` → `Li₅PS₄Cl₂ 1,874.5 mS/cm`）；QBC 主动学习（`50%` DFT 击败 `100%` 随机 = `2×` 降本）；`300 K` `+2%` 拉应变峰值（`+89.8%`）；`275 K` 扩散起跳点。 |
| **`4` 次物理评审自主纠错** | 独立评审自动驳回并驱动修复：`LLZO` 短程拟合（`SCI-KILL-005`）、`Li₃OCl` 高温熔化（`SCI-KILL-006`）、`LGPS\|ccp-Li₃YBr₆` 六元素界面（`≤480 K`, `51.1%` 跨界, `SCI-KILL-007`）与 `LiCoO₂\|ccp-Li₃InCl₆` 正极界面（`≤450 K`, `SCI-KILL-009`）。 |

> **完整 Wave 0–11、CUDA `v9→v22` 与昇腾 910B4 `6→16` 详细实测表**：见 **[docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md)**（零指标遗漏）。

---

## 5. 精简仓库地图与 3 步快速启动

### 3 步快速启动

```powershell
# 1. 启动零构建 5 页 3D Web 原型（http://127.0.0.1:8787 · 37/37 实时审计 + 5 幕演示向导）
node web/server.mjs

# 2. 重建单一真源指标清单并运行 19/19 自动化测试 + SHA-256 不可变裁判审计
python scripts/build_metrics_manifest.py
pytest -v
python -m evomatter audit --repo .

# 3. 一键输出基于真机证据的双蜂群核心简报
python -m evomatter demo
```

*（Windows 本地虚拟环境可使用 `.venv\Scripts\python.exe` 或 `uv run --python 3.13 ...`。）*

### Clean-Core 仓库结构

```text
evomatter/
├── README.md / README.zh-CN.md          # 2 分钟评委级中英文总览
├── PROGRESS.md                          # 每周研发进度、国产芯片排雷日志与架构瘦身记录
├── LICENSE / THIRD_PARTY_NOTICES.md     # MITNC-1.0 协议与上游致谢 / BibTeX
├── pyproject.toml                       # 导出 `evomatter` & `accel-run` CLI 的 Python 包配置
├── src/evomatter/                       # 核心运行时、SHA-256 锁定 `judge/`、`delivery/`、`registry/`、`memory/`、`meta/`
├── launcher/                            # KDA `tightened()` 物理围栏、隔离 Cell 编排与多芯片独占 Broker
├── workflows/                           # 9 个标准 Humanize (`hmz`) 工作流（`workflows/hmz.toml`）
│   ├── swarm_a_{whole_engine_diagnosis, flame_chase, ralph_loop, cleanroom_release, daily_meeting}/
│   ├── swarm_b_{science_discovery, autoskill_distill}/
│   └── dual_swarm_root/ & meta_evolution/
├── engines/                             # 独立生产级原生内核（历史 v9..v21 保留于 Git 历史）
│   ├── nvidia_cuda/                     # `infer_common.py`、`train_common.py`、`dpa4c_{v13_cuda,v14_batch_md,v22_train}*`
│   ├── ascend_cann/                     # `dpa4c_v8_ascendc.asc`、`adam_fused17_ascendc.asc`、`dpa4c_v8_bench.py`
│   └── common/                          # 统一 118 元素 DPA4C 基准参考与纯 Python MD 工具
├── scripts/                             # 主角收敛/端到端脚本、`build_metrics_manifest.py`、`run_ascend_910b4_suite.py`
│   └── campaigns/                       # Wave 1–11 历史实机活动脚本与索引
├── evidence/                            # 真机 JSON 证据、`manifest_metrics.json` 与 38 组压缩 `traj_*.json.gz`
├── web/                                 # 零构建模块化 3D Web 平台（`server.mjs`、`audit.mjs`、`research_plan.mjs`、`app.js`、`js/*.js`）
├── science/ / tasks/ / skills/ / knowledge/  # MD 指标库、冻结契约、19 份技能卡（15 科学 AutoSkills）、49 KB、61 观测
├── docs/                                # `DUAL_RSI_ARCHITECTURE_SPEC.md`、`CAMPAIGN_CHRONICLE.md` 与 4K 架构图
└── tests/                               # 覆盖裁判、OCI、工作流、指标清单与 `evomatter demo` 的自动化测试集
```

### 文档导航

- **[docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md)** — Wave 0–11 完整科研账本、CUDA `v9→v22` 与昇腾 910B4 `6→16` 实测矩阵。
- **[docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)** — 分层双 RSI 架构白皮书、整引擎诊断与洁净室发布设计及解耦证明。
- **[PROGRESS.md](PROGRESS.md)** — 周报里程碑、国产芯片排雷表与本次 Tier A+B+C 重构瘦身记录。

---

## 6. 开源协议与致谢

EvoMatter 诚挚致谢并遵循以下上游开源项目与公开数据集的归属及协议（全部借鉴设计均针对 DPA4C 与异构芯片洁净室重写）：

- **[Humanize (`hmz`)](https://github.com/humanfia/humanize)** (*Apache-2.0*) · **[NVlabs/kda](https://github.com/NVlabs/kda)** (*Apache-2.0*) · **[RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)** (*MIT*) · **[EvoScientist](https://github.com/EvoScientist/EvoScientist)** (*Apache-2.0*)
- **[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499)** (*CC-BY-4.0*) · **DeepModeling `H2O-PBE0TS-MD`** (*PRL* 2018) · **DeePMD-kit / DPA 文献**（仅学术引用，未打包 LGPL-3.0 源码）

完整版权与 BibTeX 见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。原创代码与文档采用 **[MITNC-1.0](LICENSE)**（`LicenseRef-MITNC-1.0`）开源。
