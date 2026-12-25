# EvoMatter 项目进度与国产芯片适配日志（Weekly Progress Log）

> **队伍**：RSI AI for Scientific Discovery ｜ **赛道**：Hackbridge × neXus AI Hackathon 2027 · Track 03 AI for Science  
> 本日志满足 neXusHK Checkpoint 1 & 3 规范：涵盖问题定义、分层双 RSI 方案、技术栈、按周实机进展、国产芯片排雷表、Tier A+B+C 架构精简记录与仓库交付清单。完整波次数据归档于 [docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md)。

---

## 项目核心摘要（Checkpoint 1 & 3 合规总览）

| 维度 | 摘要 |
|---|---|
| **解决的问题** | 通用大原子模型（DPA4C）在国产异构芯片（昇腾 910B/910C、摩尔线程 S5000）与 NVIDIA GPU 上存在严重算力瓶颈（PyTorch 单步 `20–73 ms`），低温 MD 长期受困于统计噪声；现有 AI Scientist 被动调用静态慢引擎，缺乏物理守恒与防幻觉门禁。 |
| **分层解耦双 RSI 方案** | **Swarm A（跨芯片整引擎算力 RSI）**进化权重无关的高速推理、批量 MD 与训练引擎；**Swarm B（科研主角 RSI）**零重编译（`R ≈ 1.00`）在其上运行 `假设 → 亚秒微调 → MD 验收 → 失败诊断 → 多轮全绿收敛`，遇瓶颈时通过 `ComputeDemandSignal` 反向驱动底座进化；全链路受 SHA-256 锁定不可变裁判与 L3 自动回滚元进化约束。 |
| **核心技术栈** | `Humanize (hmz)` `9/9` 标准工作流、`NVlabs/kda` `tightened()` 物理围栏与 5 阶段裁判、`RSIBench-Infra` 原子 OCI 白盒层 / SOL / GRM、`EvoScientist` 观测图 / AutoSkills / 物理评审；原生 Ascend C (`dav-2201`)、原生 CUDA C++ (`sm_120`, 纯 IEEE FP32)、MUSA C++；零构建 ES 模块化 3D Web Studio（`web/`）。 |
| **核心量化成果** | **4 款实机芯片全部通过验证**；`CUDA v14_batch_md` **`12,214.6 ns/day`（`10,278×` LAMMPS）**；`CUDA v22` **`149.28×` / `0.809 s` 5k 微调**；昇腾 910C **`913→2` 核 / `28.71×`**；昇腾 910B4 纯 ACL **`16/16` 化学组分 + `14×` 千步 NVE**；Swarm B 双跨领域迭代闭环 **`2/2` 全 4/4 GREEN 早停** + **`293.53 ns`** 真机 MD 覆盖 **`11` 类体系 + `2` 固固界面、`22` 元素、`15` 份科学 AutoSkills**。 |

---

## Option-C Swarm B 控制面/算力面分离与 9/9 跨芯片真机验证（2026-12-26）

严格基于真实 **`Humanize (hmz 0.4.5)`** 在本地主机控制面编排，通过 SSH / Colab-CLI 向**华为昇腾 910B4** 与 **NVIDIA L4** 无状态派发原生计算工人（算力卡零安装 `hmz`），完成 12 项原生 `ReflectiveTool`、4 份经 `evomatter sb lint-skills` 校验的操作技能卡、通用策略驱动（`src/evomatter/swarm_b/policy_driver.py`、`evomatter sb run-hmz --journal --resume`）以及 **9/9 真机闭环全绿**：

| 真机闭环实验（本地 `hmz 0.4.5`） | 异构算力面 | 核心实测与自主纠偏突破 | 证据文件 |
|---|---|---|---|
| **跨芯片液态水 8/8** | 昇腾 910B4 ↔ NVIDIA L4 | 昇腾 R1（3/8, `F=465.8`）→ L4 3 轮 QBC → 双成员 `.npz` 零重编译热切换 → 昇腾 R2 **8/8 全绿**（`F=44.35`, `100%` H₂O, 昇腾实时 `σ_F=18.34`, `NVE=2.58e-5`, `R=1.00`） | [hmz_local_cross_chip_910b4_l4_water.json](evidence/hmz_local_cross_chip_910b4_l4_water.json) |
| **跨芯片三组分电池 6/6** | 昇腾 910B4 ↔ NVIDIA L4 | 昇腾 R1（3/6, `F=155.94`）→ L4 2 轮 QBC → 双成员 `.npz` 热切换 → 昇腾 R2 **6/6 全绿**（`F=66.13`, `E_sh=2.32`, 昇腾实时 `σ_F=14.06`, `NVE≤2.93e-6`, `R=1.00`） | [hmz_local_cross_chip_910b4_l4_battery.json](evidence/hmz_local_cross_chip_910b4_l4_battery.json) |
| **跨芯片液态合金 5/5** | 昇腾 910B4 ↔ NVIDIA L4 | `A08.tar.gz` 真 DFT：昇腾 R1（3/5）→ L4 `0.45 s` QBC → 昇腾 R2→R3 外环 `EXTEND_MD_HORIZON`（`24→48 ps`）→ **5/5 全绿**（`F=18.85`, 昇腾实时 `σ_F=12.75`, `MSD=16.68 Å²`, `R=1.00`） | [hmz_local_cross_chip_910b4_l4_alloy.json](evidence/hmz_local_cross_chip_910b4_l4_alloy.json) |
| **完整 9 门禁固态电池双环** | NVIDIA L4 (`sm_89`) | R1（4/9）→ 内环 2 轮 QBC（8/9, `1.35 s` FT）→ 内环自动退出 → 外环 `EXTEND_MD_HORIZON`（`500→937.5 ps`, 零重训）→ R2 **9/9 全绿**（卤素 `1.463×`, `R²=0.964`, `β₃₀₀=0.777`, `R=0.9963`） | [hmz_local_l4_battery_9gate_full.json](evidence/hmz_local_l4_battery_9gate_full.json) |
| **外环零重训三联自纠错 + 三分支锦标赛** | 昇腾 910B4 + NVIDIA L4 | `REDUCE_TIMESTEP`（H₂O 步长爆震快速熔断 `2.0→1.0 fs`, 8/8 PASS, `cals=0`）、`LOWER_TEMPERATURE`（`ccp-Li3InCl6 1650→1500→1350 K`, 3/3 PASS, `cals=0`）、`EXTEND_MD_HORIZON`（L4 AgPd 5/5 PASS）及昇腾 3 分支真权重锦标赛（3/3 PASS） | [hmz_local_ascend_water_dt_self_correct.json](evidence/hmz_local_ascend_water_dt_self_correct.json) · [hmz_local_ascend_halide_melt_self_correct.json](evidence/hmz_local_ascend_halide_melt_self_correct.json) · [hmz_local_ascend_910b4_multibranch.json](evidence/hmz_local_ascend_910b4_multibranch.json) |

---

## Tier A+B+C 洁净室架构重构与仓库瘦身（2026-12-25）

为提升开源评审可读性、消除冗余演进副本并建立单一真源指标管道，完成三层全仓重构（零实测指标损失，零测试回退）：

| 重构层级 | 关键改动 | 实测工程收益 |
|---|---|---|
| **Tier A · 工作流语义升级与冗余清理** | 升级为 MLIP 原生 **`swarm_a_whole_engine_diagnosis`**（`D1–D5` 整引擎 SOL/Roofline/火焰图）与 **`swarm_a_cleanroom_release`**（OCI 洁净室认证 + `DecoupledEngineRegistry` 晋升）；删除 `5` 份无引用废弃证据与 `ascend_cann/archive` 死代码。 | `9/9` `hmz` 工作流语义 100% 对齐 AI4S；`8/8` 活跃生产引擎落盘验证（`11` 个历史版本保留 Git 溯源）；`19/19` `pytest` 全绿。 |
| **Tier B · 引擎扁平化与前端零构建模块化** | 抽离 `engines/nvidia_cuda/{infer_common.py, train_common.py}` 扁平化 `v13`、`v14_batch_md`、`v22_train`；合并 5 份昇腾脚本为 `scripts/run_ascend_910b4_suite.py`；波次脚本归档至 `scripts/campaigns/`；拆分 `web/server.mjs`（`+ audit.mjs + research_plan.mjs`）与 `web/app.js`（`+ 8` 个零构建原生 ES 模块 `web/js/*.js`）。 | **`engines/` 由 `68` 文件 / `40,980` 行精简至 `26` 文件 / `15,573` 行（`-62.0%`）**；`web/app.js` 由 `3,237 → 289` 行（所有子模块 `≤ 562` 行）；`37/37` Web 审计全绿。 |
| **Tier C · 单一真源、轨迹压缩与 2 分钟文档** | 新增 `scripts/build_metrics_manifest.py` → `evidence/manifest_metrics.json`（汇聚 `27` 份实机 JSON）；38 组 3D 轨迹透明压缩为 `evidence/traj_*.json.gz`（元数据零损）；抽离 `docs/CAMPAIGN_CHRONICLE.md` 并精简中英文 `README`。 | **轨迹 `39.10 → 6.98 MB`（`-82.2%`），`evidence/` 总计 `40.14 → 8.02 MB`**；`README.md` `41.9 → 16.5 KB`（`-60.7%`），`README.zh-CN.md` `40.8 → 15.3 KB`（`-62.6%`）；全仓 `103` 份 Markdown 断链 `0`。 |

---

## Week 2（2026-12-21 – 2026-12-25）：昇腾原生 Ascend C、Blackwell 深度 RSI 演进与双跨领域科研闭环

### 1. 华为昇腾 910C & 910B4 算力底座与解耦实证

| 里程碑 | 硬件与引擎 | 核心实测结果 | 证据文件 |
|---|---|---|---|
| **910C 2-Kernel 核发射坍缩** | Ascend `910_9382` (`v8_AscendC`) | `913 → 2` 核（`456.5×`），`A08-S 0.736 ms`（`28.71×` / `98.75×` LAMMPS），`Li416 1.085 ms`（`18.97×`），`6/6` 尺度全过，NVE `1.31e-5` | [swarm_a_ascend_v8_ascendc.json](evidence/swarm_a_ascend_v8_ascendc.json) |
| **910C 训练、消融与拐点** | Ascend `910_9382` (`v6_train`, QD) | `adam_fused17` 提速 **`5.29×`**（`2.38e-7`）；4 臂双 RSI 消融 **`6.06×`**（命中率 `50%→100%`）；`N=3,328` 上 AI Cube `v6`（`7.44 ms`）反超纯 AIV `v8`（`7.89 ms`） | [dual_rsi_4arm_arch_ablation_ascend.json](evidence/dual_rsi_4arm_arch_ablation_ascend.json) |
| **权重无关解耦 & `981 ps` 生产 MD** | Ascend `910_9382` (`0` 重编译) | 跨 3 组后训练权重 **Speedup Retention `R = 0.9960–1.0058`**；`540 ps` 6-T `Li₆PS₅Cl`（`Eₐ=0.130 eV`）+ `297 ps` 卤素掺杂 + `144 ps` `2000 K` `AgPd` | [swarm_b_v2_evoscientist_campaign.json](evidence/swarm_b_v2_evoscientist_campaign.json) |
| **910B4 纯 ACL `16/16` + `14×` NVE** | Ascend 910B4 (CANN 9.0.0, 零 `torch_npu`) | 单份 `libdpa4c_v8_ascendc.so` 零重编译通过 **`16/16` 组分（`10` 体系 + `2` 界面，`21` 元素）**与 **`14×` 千步 NVE**（含正极界面 `1.08e-7 eV/at/ps`，`dw=0.0`）；`adam_fused17` `19.3 µs` | [ascend_910b4_v8_16chem_21elem.json](evidence/ascend_910b4_v8_16chem_21elem.json) |

### 2. NVIDIA RTX PRO 6000 Blackwell (`sm_120`) Swarm A & Swarm B 里程碑

| 阶段 | Swarm A 算力演进 | Swarm B 自主科研发现与闭环 | 关键证据 |
|---|---|---|---|
| **Iter 1–9（推理 `v7→v13` & Wave 1）** | Triton Q26 (`9.51×`) → 原生 CUDA `v9` (`162.6×`) → `v10` APB+$O(N)$ Linked-Cell → **`v13`**（`LDG.E.128` + 宇称 K2，`197.7×`，`16,385` 原子 `0.2951 ms`，NVE `2,044×` LAMMPS） | `2.001 ns` 首轮大发现：`Li₆PS₅Cl₀.₅Br₀.₅` `1,025.1 mS/cm`，`N=3,328` 误差棒收窄 `5.8×`，`800 K` 骨架软化预警（`SCI-KILL-003`），实机闭环 OCI 解除阻塞（`24.66×`） | [swarm_a_nvidia_v13_scale.json](evidence/swarm_a_nvidia_v13_scale.json), [closed_loop_demand_rsi_pro6000.json](evidence/closed_loop_demand_rsi_pro6000.json) |
| **Iter 10–15（训练 `v12→v17` & Wave 2–3）** | 纯 FP32 原生训练去除全部 cuBLAS/Triton/Autograd/JIT：`v12` (`52.2×`) → `v15` (`81.8×`) → `v17` (`117.2×`, `26` 核, `1.25 s` 5k 微调) | 捕获并根除 Langevin 质心漂移（`SCI-KILL-004`, `54×` 降至 `0.371 Å²`）；`3.0 ns @ 300 K` 攻克 `SCI-KILL-001`（`β=0.834`）；第 3 体系 `LGPS` 1D 各向异性 `D_z/D_xy=2.49–3.24×`（AutoSkill #3） | [swarm_b_pro6000_roomtemp_3ns_volcano.json](evidence/swarm_b_pro6000_roomtemp_3ns_volcano.json), [swarm_b_pro6000_material_class3_lgps_he.json](evidence/swarm_b_pro6000_material_class3_lgps_he.json) |
| **Iter 16–19（`v14_batch_md` + `v18→v19` 亚秒微调 & Wave 4–7）** | 多副本零质心 `v14_batch_md` 冲至 `11,511 ns/day`；`v19`（`12` 核 + 零拷贝调度）首次打破亚秒壁垒：**`0.898 s`** 5k PBEsol 微调 | 第 4 体系 `LLZO`（**自主纠错 #1 `SCI-KILL-005`**，`R² 0.685→0.9955`）、`Ta-LLZTO`（`+43.8%`）、第 5 体系 `NASICON Na⁺`、第 6 体系 `Na₃PS₄-Cl`（`>3,620×`）、3 轮 GP-UCB（省 `52%` 算力）、第 7 体系 `Li₃YCl₆` 与 `275 K` 扩散起跳点（破百纳秒 `109.16 ns`） | [swarm_a_nvidia_v14_batch_md.json](evidence/swarm_a_nvidia_v14_batch_md.json), [swarm_b_pro6000_wave7_halide_lyc_100ns.json](evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json) |
| **Iter 20–21（`v20→v21` & Wave 8–10 破 200 ns + 万倍 LAMMPS）** | Blackwell `128 MiB` L2 缓存 + 4 通道 Readout + 768 线程 PairFiLM：`v21` `0.809 s` 5k 微调（`0B` 溢出）；`v14_batch_md` 创 **`12,214.6 ns/day`（`10,278×` LAMMPS）** | 亚秒 QBC 主动学习（`2×` DFT 降本）、`hcp→ccp` 多晶型规律、第 8 体系 `Li₃OCl`（**自主纠错 #2 `SCI-KILL-006`**）、第 9 体系 `LATP`（`10.1×`）、6 元素固固界面 `LGPS\|LYB`（**自主纠错 #3 `SCI-KILL-007` `≤480 K`**）与首次 `300 K` 室温钠电扩散（`36.2 mS/cm`） | [swarm_b_pro6000_wave9_polymorph_antiperovskite.json](evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json), [swarm_b_pro6000_wave10_latp_interface_200ns.json](evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json) |
| **Iter 22–23（`v22` + Wave 11 + 双领域迭代收敛主角闭环）** | **`v22`**（`5 KiB` SMEM `4×` 占用率，`0B` 溢出）：**`149.28×` (`B=8`) / `140.61×` (`A08`) / `99.48×` (`B=32`) / `0.809 s` 5k 微调** | **主角双跨领域闭环 `2/2` 全 4/4 GREEN 早停**：电池 `153.2→65.5 meV/Å`（Iter 2，仅 `6.1%` 池，`0.540 s` FT）& 液态水 `466.9→42.9 meV/Å`（Iter 4，`100%` 完整 H₂O，PRL-2018 `g_OO`，`2.799 s` FT）+ Wave 11 `In/Sc`、`LCO\|LIC`（**自主纠错 #4**）与 `+2%` 应变峰（总计 **`293.53 ns`**）；`evomatter run-swarms` `53.95 s` 全绿 | [swarm_a_nvidia_v22_train.json](evidence/swarm_a_nvidia_v22_train.json), [swarm_b_iterative_md_convergence_battery.json](evidence/swarm_b_iterative_md_convergence_battery.json), [swarm_b_iterative_md_convergence_water.json](evidence/swarm_b_iterative_md_convergence_water.json) |

### 3. 国产及异构芯片真实卡点与排雷解法（Cross-Chip Kill Ledger）

| 卡点编号 | 芯片 / 环境 | 真实卡点现象 | 定位与工程解法 |
|---|---|---|---|
| **KILL-008** | 华为昇腾 910 (`dav-2201`) | Ascend C 原生核使用 `vrec`/`vrsqrt` 时力误差升至 `4e-3 eV/Å`，被 6 门禁拦截 | 硬件倒数指令仅约 10-bit 精度；改为 `Div + Sqrt` 后恢复 FP32 精度（`< 1e-5`） |
| **OPT-INF-005** | 华为昇腾 910 (`NPUGraph`) | 600 K 高温 MD 每 ~20 步触发图重捕获，退化至 `22.2 ms/step` | 固定容量静态缓冲 + 零重捕获图复播，512 次重建实现 `0` 次重捕获 |
| **UB-TILE** | 华为昇腾 910 (`192 KiB` UB) | 初版 `v8` UB 分配触发 `168 → 176` slot 溢出编译失败 | 施工契约预计算精确内存预算（`182.8 < 192 KiB`）+ `TILE=96` 一次过编 |
| **KILL-003** | 昇腾 910 & MTT S5000 | 推理开启朴素 `BF16` autocast 导致 `force_rmse = 0.166 eV/Å` 物理崩溃 | 写入跨芯片 Kill Ledger 永久拦截；推理严格守 FP32 / 6-term Ozaki |
| **Q26-ATOMIC** | NVIDIA PRO 6000 (`sm_120`) | Triton FP32 `atomic_add` 引发 `dw_e0e1 = 4.05e-6`；初版 CUDA 共享内存存在 WAR 竞争 | Triton 改用确定性 Q26 `int64` 原子加；CUDA 改乒乓双缓冲 + 牛顿第三定律零原子归约，达成 `dw_e0e1 == 0.0` |
| **GPU-VERLET** | NVIDIA PRO 6000 (`sm_120`) | 核函数压至 `35 µs` 后，CPU NumPy 邻居重建（`8.5 ms`/次）反占耗时 89% | GPU 常驻 $O(N)$ Linked-Cell Verlet + 融合 BAOAB/NVE 超图，降至 `0.0356 ms/step` |
| **KILL-011 / 012** | NVIDIA PRO 6000 (`sm_120`) | 全局 TF32 放大 `1000×MSE(F)` 梯度误差至 `150–1,008%`；单块 `atomicAdd(dW0)` 卡死 `5.4 ms` | 锁定 `allow_tf32=False` 纯 FP32，采用原生 CUDA FittingNet + Split-N 零争用 WGrad |
| **STREAM-RACE** | NVIDIA PRO 6000 (`sm_120`) | `N=1,664` 动态扩容重建时默认流与 `md_stream` 竞态导致半写邻居表越界 | 在建图入口严格插入 `torch.cuda.synchronize(self.dev)`，彻底消除跨流竞态 |
| **SCI-KILL-004** | NVIDIA PRO 6000 (`sm_120`) | `1.0 ns @ 300 K` 未投影 Langevin 噪声注入质心布朗漂移（`FW_MSD = 19.48 Å²`） | 在噪声板施加严格质心正交投影 $P = I - u u^T$，骨架 `FW_MSD` 降 `54×` 至 `0.371 Å²` |
| **KILL-014** | NVIDIA PRO 6000 (`sm_120`) | 未展开数组引发 `192B` 栈帧；低基数 `PairFiLM` 的 SMEM `atomicAdd` 阻塞 `3.38 ms` | 改为标量寄存器引用（`0B` 溢出）+ `__ballot_sync` Warp 规约，单步压至 `0.131–0.160 ms` |

---

## Week 1（2026-12-16 – 2026-12-20）：S5000 种子冲刺与异构环境贯通

- **摩尔线程 MTT S5000 知识库蒸馏**：官方云端 DPA4C Nano 从 `1×` 进化至 **`141.4925×`**（`Attempt #174184`，训练 `612.12×`、推理 `32.71×`、应用分 `95.30`），沉淀 `OPT-*` 规律与 `KILL-001/006` 教训至 `knowledge/evokernel_kb_v1.json` 与 `evidence/replay_s5000.json`。
- **118 元素跨体系验证**：确认预训练权重 `pretrained-dev.pt` 覆盖全周期表 118 元素，统一引擎可零重编译服务电池电解质与金属合金等多类材料。
- **平台初始化**：打通华为昇腾 910 与 NVIDIA 实机环境，接入 Zenodo 18902499 PBEsol 数据集并建立核心测试基线。

---

## 仓库交付清单（Repository Deliverables Inventory）

| 交付模块 | 仓库路径 | 核心内容 | 状态 |
|---|---|---|---|
| **总览与架构文档** | [README.md](README.md), [README.zh-CN.md](README.zh-CN.md), [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md), [docs/CAMPAIGN_CHRONICLE.md](docs/CAMPAIGN_CHRONICLE.md) | 2 分钟评委中英文总览、分层双 RSI 架构规范、完整波次与跨芯片实测账本及 4K 图稿 | **已完成** |
| **核心包与不可变裁判** | [src/evomatter/](src/evomatter/), [launcher/](launcher/), [workflows/](workflows/) | `evomatter`/`accel-run` CLI、SHA-256 锁定 `judge/`、OCI 层、KDA 围栏与 `9/9` `hmz` 工作流 | **已完成 & 审计全绿** |
| **跨芯片生产内核** | [engines/nvidia_cuda/](engines/nvidia_cuda/), [engines/ascend_cann/](engines/ascend_cann/), [engines/common/](engines/common/) | 独立 CUDA `v13` / `v14_batch_md` / `v22_train`、Ascend C `v8_AscendC` + `adam_fused17` | **4 款芯片实测通过** |
| **单一真源、脚本与证据** | [scripts/](scripts/), [scripts/campaigns/](scripts/campaigns/), [evidence/](evidence/) | `build_metrics_manifest.py` → `manifest_metrics.json`、统一昇腾测试套件、全套实机 JSON 与 38 组 `.json.gz` 轨迹 | **已完成** |
| **科研记忆与技能资产** | [science/](science/), [skills/](skills/), [knowledge/](knowledge/), [tasks/](tasks/) | `15` 份科学 AutoSkills（`19` 总技能）、`49` 条 EvoKernel KB、`61` 观测节点（`12` 避坑）、`102` QD 精英 | **已完成** |
| **3D 交互 Web & 自动化测试** | [web/](web/), [tests/](tests/) | 零构建 ES 模块化 5 页 3D Web Studio（`37/37` 实时审计 + 5 幕向导）与全套 `pytest` 验收 | **已完成** |

---

## 下阶段计划（Roadmap）

1. **昇腾大超胞混合核（`v9_HybridCubeAIV`）**：针对 `N ≥ 3,328` 拐点融合 Ascend C 边特征核与 AI Cube FittingNet，目标将 3,328 原子超胞压入 `4 ms/step` 内。
2. **跨硅片扩展至更多分子与催化体系**：沿用同一套双跨领域闭环模板（零重编译 + QBC 主动学习 + 物理评审），将自主发现拓展至界面电化学与有机电解液体系。
