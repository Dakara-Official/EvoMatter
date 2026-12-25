<div align="center">

# EvoMatter

**以异构算力自进化为底座的自主材料科研双 RSI 平台**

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

> **以自进化的跨芯片异构算力底座，驱动自主材料科研高速迭代。**  
> **Swarm A（底层算力自进化底座）**持续在多款异构芯片上进化权重无关的百倍级高性能计算引擎，**Swarm B（上层自主材料科研蜂群）**立足于该解耦底座高速迭代模型微调、长程分子动力学模拟与统计科学发现；在相同硬件与时间预算下，将底层算力加速直接转化为数量级跃升的科研迭代速度与结论可信度。

![EvoMatter v3.0 分层双 RSI 架构图](docs/assets/EvoMatter-16x9.png)

---

## 项目说明

1. **解决什么问题**：  
   大原子模型（如 DPA / Deep Potential）正在重塑材料科学研究，但一线研究面临根本的底层算力瓶颈：在华为昇腾 910B/910C、摩尔线程 MTT S5000 等国产异构芯片及主流 NVIDIA GPU 上，原始 PyTorch 框架运行模型微调与分子动力学（MD）面临每步数百次小算子发射、频繁邻居表重捕获与二阶自动微分开销，单步耗时长达数十毫秒，有限算力下模拟时长与独立种子数严重不足，导致低温扩散（如 `250–300 K` 固态锂电池电解质）深陷统计噪声；同时，现有 AI Scientist 只能被动调用固定慢速软件栈，既无法自主进化底层算力底座，也缺乏物理守恒与统计置信度防幻觉门禁。

2. **怎么做的（底层算力底座支撑上层科研高速迭代的解耦双 RSI 架构）**：  
   EvoMatter 采用 **「底层算力自进化底座 → 上层自主科研高速迭代」** 的分层解耦双 RSI（递归自我改进）架构，两层通过权重无关的引擎注册契约与 SHA-256 不可变裁判边界清晰解耦、上下咬合：
   - **底层底座 · Swarm A（跨芯片异构算力自进化蜂群 · AI Infra RSI）**：作为整个平台的高性能基座，离线持续面向华为昇腾 910、摩尔线程 S5000、NVIDIA CUDA 等异构芯片开展火焰图剖析（Flame-Chase）、Roofline / SOL 理论上限建模、原生算子编写与融合、6 门禁反作弊 + 5 阶段验收与同卡 4-Leg ABBA 标定，持续向下游交付权重无关的百倍级加速底座，并将跨芯片优化规律与避坑账本（Kill Ledger）沉淀进 EvoKernel 记忆库与 MAP-Elites 质量多样性（QD）档案。
   - **上层应用 · Swarm B（自主材料科学发现蜂群 · Science RSI）**：立足于 Swarm A 锻造的跨芯片高速底座（完全解耦底层硬件与算子细节），基于统一 118 元素 DPA4C 模型高速迭代 DFT 数据微调、多温度/多成分长程分子动力学（MD）、Arrhenius / Van Hove / RDF 统计分析与 6 维物理防幻觉评审；正因为底座将单步 MD 从几十毫秒压至 `~1 ms`，上层科研才能在相同预算内把模拟规模放大 1–2 个数量级，彻底告别低温扩散噪声。
   - **端到端分层闭环运行流（`workflows/dual_swarm_root`）**：
     ```text
     科研任务 / 预算 ─▶ 上层 Swarm B (`swarm_b_science_discovery`) 按工作负载包络向底层 DecoupledEngineRegistry 请求高速底座
       ├─ 命中高 SOL 已验证底座（如昇腾 v8_AscendC / v6_half_edge）─▶ 零重编译直接展开高速微调与长程 MD 迭代 ─▶ 6 维物理防幻觉评审 ─▶ 沉淀因果观测图 & AutoSkills
       └─ 遇到低 SOL 算力瓶颈包络 ─▶ 向下异步发射 ComputeDemandSignal ─▶ Compute-ROI 门禁放行 ─▶ 底层 Swarm A (`swarm_a_flame_chase`) 检索 EvoKernel 记忆库与避坑账本 ─▶ 隔离 Cell 合成原生核 ─▶ SHA-256 不可变裁判 (6 门禁 + 5 阶段 + SOL/GRM) 验收 ─▶ 原子 OCI 白盒层升级底座并入库 ─▶ 上层 Swarm B 立即复用提速
     ```

3. **用了哪些技术**：  
   - **统一 v3.0 精炼编排底座**：融合 `NVlabs/kda` 隔离 Cell 与 5 阶段 Judge、`RSIBench-Infra` 原子白盒 OCI 层 / SOL / GRM 裁判、`EvoScientist` 因果观测图与 AutoSkills 蒸馏，并以 `humanfia/humanize`（`hmz`）编写 9 个标准 Flowverse 工作流（`workflows/`）+ `evomatter` / `accel-run` 统一 Python CLI（`pyproject.toml`、`src/evomatter/`）。全部裁判集中锁定于 SHA-256 不可变只读边界 `src/evomatter/judge/`。
   - **三芯片原生算子底座（3/3 芯片全部实机验证）**：华为昇腾 910（手写原生 **Ascend C** `dav-2201` 2-Kernel UB 常驻核 + 全 17 参融合 Adam + 零重捕获 `NPUGraph`）、摩尔线程 S5000（原生 MUSA C++ `.mu`/`.mubin` 知识种子 `141.49×`）、**NVIDIA RTX PRO 6000 Blackwell (`sm_120`)**（OpenAI **Triton** Q26 确定性 Hermite 样条核 + 原生 **CUDA C++** `v9 → v10 → v13` 多原子 APB=1/2/4/8 L2 复用、`LDG.E.128` + `adj44` + 宇称融合 K2、原生 $O(N)$ Linked-Cell Verlet 与 5 步融合 BAOAB/NVE `CUDAGraph` + 纯 FP32 混合 `v12` 原生 CUDA FittingNet + `CUDAFusedAdam17` 训练引擎）。
   - **零依赖 3D 交互演示平台**：纯 Node.js + Canvas 60-FPS 3D 原子轨迹渲染 + SVG 科学图表（`web/`，5 页 Apple 极简风 Web 应用 + 实时加密完整性审计）。

4. **做到哪一步（截至 2026-12-25，100% 实机测得）**：  
   - 详细周报与国产芯片排雷卡点记录见 **[PROGRESS.md](PROGRESS.md)**；完整学术架构规范见 **[docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md)**。
   - **底层算力底座实测（华为昇腾 910 `Ascend910_9382`，CANN 9.2.0）**：
     - 原生 `v8_AscendC` 经真实 `torch_npu.profiler` 实证将每步 **`913 → 2`** 个核发射（`456.5×` 削减）：`A08-S (256)` 达 **`0.736 ms`（`28.71×` vs v0 / `98.75×` vs LAMMPS）**，`Li₆PS₅Cl (416)` 达 **`1.085 ms`（`18.97×` vs v0 / `67.01×` vs LAMMPS）**，6/6 尺度（`N=13..3,328`）全过 KDA² 6 门禁（`dw_e0e1 == 0.0`、1,000 步 NVE 漂移 `1.31e-5 eV/atom/ps`）。
     - 原生 Ascend C 全 17 参数融合 Adam（`v6_train`）在 `A08 (B=16)` 提速 **`5.29×`**（5 步轨迹误差 `2.38e-7`）。
     - 4 臂双 RSI 实机消融验证完整架构较冷启动端到端 MD 提速 **`6.06×`**（有效命中率 `50% → 100%`）；大超胞 `N=3,328` 上 AI Cube 路径（`v6_half_edge: 7.44 ms`）反超纯 AIV `v8`（`7.88 ms`），直接实证 MAP-Elites 多尺度路由必要性。
   - **权重无关解耦实证与 `981 ps` 真实 MD 汇总**：
     - **零重编译解耦实证**（[swarm_b_v2_evoscientist_campaign.json](evidence/swarm_b_v2_evoscientist_campaign.json)）：同一份 `libdpa4c_v8_ascendc.so`（`0` 重编译）跨 3 组不同后训练权重（118 元素基座、5k 步 PBEsol 电解质微调、AgPd 合金微调）取得 **Speedup Retention `R = 0.9960–1.0058`**（均值 `0.9998`、`max|ΔF| <= 9.42e-6`、`dw_e0e1 == 0.0`）。
     - **`981 ps` 总真实生产 MD 口径**：`540 ps` 6 温度 `Li₆PS₅Cl` 阿伦尼乌斯发现（`300–700 K` `R²=0.9801, Eₐ=0.130 eV`，[swarm_b_science_results.json](evidence/swarm_b_science_results.json)）+ `297 ps` 三相卤素掺杂 `Li₇PS₆ → Li₆PS₅Cl → Li₅PS₄Cl₂`（$D_{\mathrm{Li}}$ 单调提升 `+29%–34%`，[argyrodite_halide_doping_v8_long.json](evidence/argyrodite_halide_doping_v8_long.json)）[= `837 ps` 固态电解质] + `144 ps` `2000 K` 熔融淬火液态 `AgPd` 合金，基于 Zenodo 18902499 PBEsol 5,000 步深度微调（测试力 RMSE `156.6 → 69.1 meV/Å`）。
   - **第三芯片 9 轮 RSI 实机突破（NVIDIA RTX PRO 6000 Blackwell `sm_120`，CUDA 13.0，PyTorch 2.14.1，Triton 3.8.0）**：
     - 全程运行于**真实 `hmz-core`**（`187` 符号、`9/9` 工作流、KDA `tightened()` 围栏、RSIBench Stage-0 GRM & 原子白盒 OCI 层，[hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json)）：
     - **Swarm A 推理进化（`v0 → v7_triton → v8_triton_spline → v9 → v10_apb_cell → v13_vec128_parity`）**：多原子 APB=1/2/4/8 L2 权重复用 + `LDG.E.128`（`float4`）+ 16 字节对齐 `adj44` + 球谐宇称融合 K2 + 严格 $O(N)$ CUDA Linked-Cell 邻居表（`0.34 ms` 取代 `3.22 GB` $O(N^2)$ PyTorch），**7/7 尺度全过门禁（`dw_e0e1 == 0.0`、0 原子操作、纯 FP32）**：`OddN_13` **`0.0246 ms`**、`A08-S (256)` **`0.0307 ms`（`193.5×` vs v0，5 步融合 NVE MD `0.0356 ms/step` = `2.43 ns/day` = `2,044.3×` LAMMPS！）**、`Li₆PS₅Cl (416)` **`0.0304 ms`（`197.7×`，NVE `0.0373 ms` = `1,950.0×` LAMMPS）**、`Li₆PS₅Cl (1,664)` **`0.0492 ms`（`1.66×` vs v9）**、`Li₆PS₅Cl (3,328)` **`0.0841 ms`（`172.4×`，NVE `0.1092 ms` = `665.7×` LAMMPS）**、`AgPd (8,192)` **`0.1756 ms`**，以及 **`AgPd (16,385 原子 / 111 万边)` 跌破 300 微秒至 `0.2951 ms`（`1.885×` vs v9 / `264.3×` vs v0）**（[swarm_a_nvidia_v10_scale.json](evidence/swarm_a_nvidia_v10_scale.json)、[swarm_a_nvidia_v13_scale.json](evidence/swarm_a_nvidia_v13_scale.json)）。
     - **Swarm A 多副本批量零质心 MD 引擎（`CUDA v14_batch_md`）**：将 `R = 1..32` 独立物理副本打包为单个 `N_tot = R * nat` 超批次，配零泄漏 `grid=(nat, R)` 邻居表（跨副本隔离误差 `6.08e-6 eV/Å`、`dw_e0e1 == 0.0`、8 副本 NVE 漂移 `8.97e-6 eV/atom/ps`）、GPU 原生零质心正交投影（2,000 步漂移 `2.59e-6 Å`）、异质副本温度 `T[r]` 及 10 步融合 CUDAGraph（170 次重建仅 `1` 次建图），在 Wave 10 单次 `32.64 ns` 生产中**击穿万倍 LAMMPS 大关，创全新纪录 `12,214.6 ns/day` (`12.21 µs/day`!) = `10,278×` vs LAMMPS！**（[swarm_b_pro6000_wave10_latp_interface_200ns.json](evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json)、[swarm_a_nvidia_v14_batch_md.json](evidence/swarm_a_nvidia_v14_batch_md.json)）。
     - **Swarm A 训练进化（`v0 → v12 → v18.1 → v19 → v20 → v21 → v22 4-Lane RO-Bwd-Adj + 低 SMEM 边/力反向`）**：100% 纯 IEEE FP32（`allow_tf32=False`, `0B` 寄存器溢出, 200 步收敛比 `0.999988–1.000000`）创下全新纪录：`A08 (B=16)` **`0.1312 ms`（`140.61×` vs `v0`！）**、`Li₆PS₅Cl (B=8)` **`0.1598 ms`（`149.28×` vs `v0`！）**、`Li₆PS₅Cl (B=32)` **`0.2668 ms`（`99.48×` vs `v0`！）**；**真实 5,000 步 Zenodo 18902499 PBEsol 微调仅 `0.809 秒` 总耗时（`84.9×` vs `v12` / `118.9×` vs `v0`！）**（[swarm_a_nvidia_v22_train.json](evidence/swarm_a_nvidia_v22_train.json)）。
     - **Swarm B 核心主角闭环 — 双跨领域「假设场景 → 后训练 → 真机 MD 验收 → 失败诊断 → 多轮迭代直到全绿早停」（`2/2` 全 4/4 GREEN 自动早停 · `100%` 真 DFT · 零合成标签 · 零测试泄漏 · 零重编译！）**：
       - **主场景 #1 — 固态电池电解质跨组分外推与室温/高温 MD 达标（`Li₇PS₆ / Li₆PS₅Cl / Li₅PS₄Cl₂`, 28,100 帧 Zenodo PBEsol 真 DFT 池）**（[swarm_b_iterative_md_convergence_battery.json](evidence/swarm_b_iterative_md_convergence_battery.json)）：
         - `Iter 0`（零样本基线）：**`1/4 GREEN`（3 项硬门禁失败）**——`F-RMSE=153.16 meV/Å`（`Li₇PS₆=169.3`）、`E-RMSE=16.208 meV/at`、卤素掺杂排序倒置（`Li₅ 550.2 < Li₇ 822.3 mS/cm`, `D_Li5/D_Li7=0.84×`）、室温 `300 K β=0.544 < 0.75 (SCI-KILL-001)`。
         - `Iter 1`（仅 `96` 帧 `Li₆PS₅Cl` 单组分冷启动 · `CUDA v22` `0.301 s`）：**`1/4 GREEN`**——真实暴露未见 `Li₅PS₄Cl₂` 外推超标（`F=87.83 meV/Å`）及 **Bootstrap 双模型委员会在轨分歧 `σ_F(MD)=19.35 meV/Å`（`Li₅PS₄Cl₂=24.43 >= 18.0`）**！
         - `Iter 2`（MD 反馈驱动无监督 QBC 定向补帧 `+111 Li5 / +63 Li6 / +96 Li7 = 366` 帧——仅占 6,000 帧池的 **`6.1%`**！· `CUDA v22` `0.540 s` · `R=0.9992`, `0` 重编译）：**`4/4 ALL GREEN → 自动早停！`**（`F-RMSE=65.51 meV/Å`, `E(sh)=2.463 meV/at`, `σ_F(MD)=12.11 < 14.0`, `NVE < 1e-6`, `FW < 0.80 Å²`, 卤素增强修复 `Li₅ 702.3 > Li₇ 636.0 mS/cm`, `R²=0.9967`, `300 K β=0.806`, `19.47 ns` 真机 MD）→ 自动蒸馏第 14 份技能卡 `skills/science-iterative-md-convergence/SKILL.md`！
       - **跨领域副场景 #2 — 官方开源液态水氢键网络 MD 闭环（`DeepModeling H2O-PBE0TS-MD`, `512` H₂O / `1,536` 原子 @ `300 K`, `dt=0.5 fs`, 第 22 种未见元素 `H Z=1`, `0` 重编译！）**（[swarm_b_iterative_md_convergence_water.json](evidence/swarm_b_iterative_md_convergence_water.json)）：
         - `Iter 0`（零样本基线）：**`0/4 GREEN`（全线崩塌）**——`F-RMSE=466.88 meV/Å`、仅 **`81.25%` 完整 H₂O**（`O–H` 断键！）、`g_OO(r)` 第一峰坍缩至 `r₁=2.425 Å`、液态冻结（`D_H2O=0.084×10⁻⁵`）。
         - `Iter 1 → Iter 3`（Bootstrap QBC 采帧 `12 → 60 → 132` 帧, `CUDA v22` `0.26–1.86 s`）：`F-RMSE` 骤降至 `52.23 meV/Å`、`100.0%` 完整 H₂O，唯独 `W4` 捕获在轨 `σ_F(MD)=37.29 >= 32.0 meV/Å` 触发下一轮迭代。
         - `Iter 4`（`240/240` 真 DFT 帧, `12k` 步 `CUDA v22` 仅 `2.799 s`, `R=1.0111`, `0` 重编译）：**`4/4 ALL GREEN → 自动早停！`**（**`F-RMSE=42.85 meV/Å`** [`10.9×` 降幅！], **`E(sh)=0.375 meV/at`**, **`0.0%` O–H 断裂 / `100.0%` 完整 H₂O** [`d_OH=0.981 Å`], **精准复现 PRL-2018 PBE0+TS 液态水 `g_OO(r)` [`r₁=2.725 Å, g₁=3.021, r_min=3.325 Å`]**, `NVE=5.96e-6`, `σ_F(MD)=15.94 meV/Å`）→ 自动蒸馏第 15 份技能卡 `skills/science-liquid-water-hbond-md/SKILL.md`！
       - **Humanize2 全流程真机端到端（`evomatter run-swarms`, `53.95 s`, `3/3` 阶段 `exit_code=0`, `15` 份科学 AutoSkills）**：在 PRO 6000 实时跑通 Swarm A `v13/v14` + `v22` + Swarm B **实时 `Iter 0 → Iter 2` 闭环微循环**（`153.2 → 84.6 → 64.1 meV/Å`, `NVE=7.5e-7`, 全绿早停）+ 三体系零样本筛查 + 防幻觉陷阱捕获（[hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json)、[e2e_dual_swarm_demo_trace_pro6000.json](evidence/e2e_dual_swarm_demo_trace_pro6000.json)）。
     - **Swarm B 通用底座零样本泛化图谱（Wave 1–11 累计 `293.53 ns` 真机 MD · `11` 大体系 + `2` 固固电池界面 · `22` 元素零重编译 · `4` 次物理评审自主纠错 · `15` 份科学 AutoSkills）**：
       - **第十一波 — 全电池 21 元素零样本图谱（`53.82 ns` → 零样本图谱达 `273.38 ns`，总真机 MD 达 `293.53 ns`！）**：第十体系 `ccp-Li₃InCl₆`（`In Z=49, Eₐ=0.296 eV`）与 `ccp-Li₃ScCl₆`（`Sc Z=21, Eₐ=0.469 eV`）复现单调 `Sc < In < Y` 离子半径规律（6/6 全过）、首个全固态正极界面 `LiCoO₂|ccp-Li₃InCl₆`（`Co Z=27` 第 21 元素，**自主纠错 #4 `SCI-KILL-009 <=450 K`**）及 `0.773 s` 实时 `v21` 5k 微调 + `32.64 ns` `300 K` 机械应变火山峰值 **`+2%` 拉应变（`178.1 mS/cm = +89.8%`）**（[swarm_b_pro6000_wave11_fullcell_21elem_strain.json](evidence/swarm_b_pro6000_wave11_fullcell_21elem_strain.json)）！
       - **第十波收官大突破 — 击穿两百纳秒（`72.46 ns` → 累计 `219.55 ns`！）与万倍 LAMMPS（`12,215 ns/day = 10,278×`！）：第九体系商用氧化物磷酸盐 `LATP`、首个六元素固固界面与首次室温 `300 K` 钠电 MD！**（[swarm_b_pro6000_wave10_latp_interface_200ns.json](evidence/swarm_b_pro6000_wave10_latp_interface_200ns.json)）：
         - **Study V（第九材料体系商用氧化物磷酸盐 `LATP` `Li₁₊ₓAlₓTi₂₋ₓ(PO₄)₃`, `R-3c`, 纯零样本未见元素 `Ti Z=22` & `Al Z=13` 第 17–18 种元素，`0` 重编译）**：自主 `Al³⁺ + Li⁺ ↔ Ti⁴⁺` 间隙掺杂令电导率暴涨 **`10.1×`（`+908.6%`）**（纯净 `LiTi₂(PO₄)₃` `21.28 → Li₁.₅₀Al₀.₅₀Ti₁.₅₀(PO₄)₃ 214.63 mS/cm @ 800 K`, `FW=0.234 Å²`）；次轮 `R=20` 阿伦尼乌斯标定（`600–1,000 K × 4 种子 × 250 ps`）认证 **`Eₐ = 0.1945 eV`（`R²=0.9799`）**、`3D D_z/D_xy=1.213×`、NVE `4.02e-6`、`1,000 K` 超刚性 `FW <= 0.330 Å²`，**`6/6` 全过** → 自动蒸馏第 10 份技能卡 `skills/science-latp-oxide-phosphate/SKILL.md`！
         - **Study W（首个全固态电池外延异质结界面 `LGPS | ccp-Li₃YBr₆`, `1.77%` 失配, 380 原子, `T_act=6` 六元素 `Li/Ge/P/S/Y/Br`, `0` 重编译）与物理评审自主纠错 #3（`SCI-KILL-007`）**：独立 `PhysicsRubricGrader` 连续**驳回第 1 轮**（`600–800 K` 界面 `S²⁻/Br⁻` 阴离子互混 `FW_LYB = 7.80 → 40.49 Å²`）与**驳回第 2 轮**（`500 K` 界面初始软化 `FW_LYB = 2.556 Å² > 2.50 Å²`），精准锁定固固界面热稳定上限 **`<= 480 K (207 °C)`**（较体相 `ccp-Li₃YBr₆` 骤降 `>300 K`！）；收紧第 3 轮至 `380–480 K × 4 种子 × 300 ps` 一举通过 **`6/6` 评审**：**`51.1%`（`68.5/134`）`Li⁺` 物理跨越固固界面**，**`Eₐ = 0.2304 eV`（`R²=0.9825`）**、`FW <= 2.491 Å²`、NVE `1.35e-6` → 自动蒸馏第 11 份技能卡 `skills/science-solid-solid-interface/SKILL.md`！
         - **Study X（万倍 LAMMPS `12,214.6 ns/day = 10,278×`、诚实低温空位陷阱 `SCI-KILL-008` 与首次 `1.0 ns × 8 种子` 室温 `300 K` 钠电 MD！）**：`Li₅PS₄Cl₂` 在 `350 K` 碾压 `Li₆PS₅Cl` **`+122.2%`**（`438.6` vs `197.4 mS/cm`, `β=0.985`），但直跑 `1.0 ns` 低温 MD 诚实暴露 `<325 K` 的 `Cl⁻–V_Li'` 静电陷阱效应（`β=0.335–0.426`, 复现 Kraft 2018 / Zhou 2019 *JACS*）；同时 Study X2 首次完成 **`1.0 ns × 8 种子` `300 K (27 °C)` 室温钠离子固态电解质 MD**（`Na₂.₅PS₃.₅Cl₀.₅`, `16.32 ns @ 10,152 ns/day`）：**`σ_Na = 36.19 mS/cm, β = 0.875`（`27 °C` 室温完全扩散！）, `MSD=26.85 Å²`, `FW=0.137 Å²`**！
       - **第九波 — `2×2` 卤化物多晶型选择规律 & 第八材料体系立方反钙钛矿 `Li₃OCl` 熔化自主纠错（`26.43 ns` → 累计真机 MD 达 `147.10 ns`！）**（[swarm_b_pro6000_wave9_polymorph_antiperovskite.json](evidence/swarm_b_pro6000_wave9_polymorph_antiperovskite.json)）：
         - **Study T（`2×2` 卤化物多晶型规律 `hcp P-3m1` vs `ccp C2/m` × `Cl⁻`/`Br⁻`，纯零样本 `0` 重编译）**：将阴离子密堆积由 `hcp`（`ABAB` 共面八面体）切换至 `ccp`（`ABCABC` 岩盐有序 `C2/m`, 360 原子），在 `Cl⁻` 与 `Br⁻` 上一致将输运维度由 **`1D c-轴`（`3.25×` / `1.74×`）**转化为 **`3D 各向同性`（`1.04×` / `0.86×`）**，同时抬升四面体鞍点势垒：**`ccp-Li₃YCl₆` `Eₐ = 0.2485 eV`（`R²=0.9949`, NVE `1.50e-6`, 6/6 全过）**与 **`ccp-Li₃YBr₆` `Eₐ = 0.2985 eV`（`R²=0.9961`, NVE `7.81e-7`, 6/6 全过）**！
         - **Study U（第八材料体系：立方反钙钛矿 `Li₃OCl` `Pm-3m`, Zhao & Daemen 2012 *JACS*）与物理评审自主纠错 #2（`SCI-KILL-006`）**：零样本验证纯净 `Li₃OCl`（`x=0`）因无空位完全冻结（`0.03 mS/cm, β=-0.008, 0%` 跳跃）、自动剔除过空位熔化的 `x=0.25`（`FW=10.88 Å²`），锁定晶态冠军 **`Li₂.₈₇₅OCl₀.₈₇₅`（`800 K` 暴涨 `971×` 至 `29.12 mS/cm`）**；第 2 轮（`600–1,000 K`）在 `900–1,000 K` 发生晶格熔化（`FW=5.44–20.05 Å²`）被独立 `PhysicsRubricGrader` **当场驳回（`P2` 晶态门禁）** → Swarm B 自主收紧第 3 轮至亚熔点窗口（`680–805 K × 4 种子 × 350 ps = 7.45 ns`），一举通过 **`6/6` 评审**（NVE `1.31e-6`, `FW <= 1.628 Å²`, `3D` 立方 `D_z/D_xy=0.977×`, 固态 **`Eₐ=0.571 eV`**）→ 自动蒸馏第 8 份技能卡 `skills/science-antiperovskite-li3ocl/SKILL.md`！零样本拼齐**四骨架势垒阶梯**：软硫化物（`0.130–0.145 eV`）< 卤化物（`0.210–0.298 eV`）< 耐高温氧化物（`0.234–0.249 eV`）< 低熔点氧卤反钙钛矿（`0.571 eV, T_m < 900 K`）。
       - **第八波 — 首次亚秒级闭环委员会查询（QBC）主动学习（`2×` DFT 降本！）与 `hcp Li₃Y(Cl₁₋ₓBrₓ)₆`（`11.51 ns` 仅 `131.2 s`）**（[swarm_b_pro6000_wave8_active_learning_halide_br.json](evidence/swarm_b_pro6000_wave8_active_learning_halide_br.json)）：
         - **Study R（亚秒级 QBC 主动学习，`CUDA v19` `0.43–0.44 s/模型`，零标签泄漏）**：严格依据无监督双成员力分歧度 `σ_F(x) = RMS(F_A - F_B)` 选样，仅用 **50% DFT 标注（`360` 帧）**即达测试力 RMSE **`79.93 meV/Å`**（对比等预算随机 **`81.92 meV/Å`**），**甚至超越 `100%` 全量随机标注（`82.69 meV/Å`, 优 `-2.76 meV/Å`！）实现 `2×` DFT 成本削减**，全程 `R = 0.966–0.993`、`0` 重编译 → 自动蒸馏第 9 份技能卡 `skills/science-qbc-active-learning/SKILL.md`！
         - **Study S（`hcp P-3m1 Li₃Y(Cl₁₋ₓBrₓ)₆`, 零样本 `Br Z=35`）**：`hcp-Li₃YBr₆`（`Eₐ=0.2404 eV`, `R²=0.9647`, NVE `3.96e-7`, 6/6 全过）直接驱动 Swarm B 提出第九波 `ccp C2/m` 多晶型假设！
       - **第七波 — 击穿百纳秒里程碑（`41.29 ns` 仅 `327.5 s` → 累计真机 MD 达 `109.16 ns`！）**：第七材料体系**卤化物正极电解质 `Li₃YCl₆`** & `32.64 ns` 单次 `R=32` 冬季扩散临界马拉松（[swarm_b_pro6000_wave7_halide_lyc_100ns.json](evidence/swarm_b_pro6000_wave7_halide_lyc_100ns.json)）：
         - **第七材料体系（第三类电池阴离子！）：三方 `P-3m1` 卤化物 `Li₃YCl₆`（360 原子，纯零样本 `Y Z=39` 第 16 种元素，`0` 重编译）**：自主发现低温极端一维 $c$ 轴八面体通道传输（**`D_z/D_xy = 6.04× @ 400 K → 1.95× @ 800 K`**, 热激活 1D→3D 演进！）并零样本复现教科书级 `Y³⁺` 反位无序堵道效应（`D_z/D_xy` 从 `2.44×` 坍缩至 `1.06×`，电导率由 `190.6` 跌至 `70.4–98.1 mS/cm`）；次轮阿伦尼乌斯标定（`400–800 K × 4 种子 × 250 ps`, NVE `5.74e-7`）认证 **`Eₐ = 0.2102 eV`（`R² = 0.9989`）**、`FW_MSD <= 0.360 Å²`、6/6 全过 → 自动蒸馏第 7 份技能卡 `skills/science-halide-catholyte-lyc/SKILL.md`！零样本拼齐固态电池**完整三阴离子势垒阶梯**：软硫化物（`0.130–0.145 eV`）< 卤化物（`0.210 eV`）< 刚性氧化物（`0.234–0.249 eV`）！
         - **实时 `0.855 s` `CUDA v19` 5k 微调 + `32.64 ns` 单次 `R=32` 冬季至室温扩散临界扫描（`245.0 s` = `11,511.4 ns/day` = `9,686×` LAMMPS！）**：每温度 `8 × 1.0 ns` 精确锁定 `Li₆PS₅Cl` 跨过扩散阈值（`β >= 0.75`）的临界点就在 **`275 K (+1.9 °C)`**：`250 K (-23 °C)` 笼锁（`β=0.629, σ=27.2 mS/cm`）→ **`275 K (+1.9 °C)` 精准起跳（`β=0.764, σ=49.3 mS/cm`）** → `300 K`（`β=0.855, σ=84.0`）→ `350 K`（`β=0.888, σ=197.4`, 全温区 `FW <= 0.296 Å²`）。
       - **第六波 — 第六材料体系立方硫化物 `Na₃PS₄` 氯空位激活 & 真实 3 轮闭环自适应 GP-UCB 贝叶斯共掺杂（`20.70 ns` 仅耗时 `436.3 s`，双 6/6 评审全过）**（[swarm_b_pro6000_wave6_na3ps4_gpucb.json](evidence/swarm_b_pro6000_wave6_na3ps4_gpucb.json)）：
         - **第六材料体系（硫化物钠电！）：立方 `I-43m Na₃PS₄` 异价氯空位激活（`Na₃₋ₓPS₄₋ₓClₓ`, 纯零样本 `Na/P/S/Cl`）**：纯净 `Na₃PS₄`（`6b` 钠位 100% 满占）完全冻结（`0.04 mS/cm, β=-0.001, 0%` 跳跃），异价 `Cl⁻/V_Na'` 掺杂令电导率跃升 **`>3,620×`** 至 `x*=0.50`（**`Na₂.₅PS₃.₅Cl₀.₅` 达 `362.04 mS/cm`**, `β=0.959, hops=46.9%`）；次轮阿伦尼乌斯标定（`400–800 K × 4 种子 × 250 ps`, NVE `6.58e-7 eV/atom/ps`）认证 **`Eₐ(Na⁺) = 0.1447 eV`（`R²=0.9912`）**、立方 3D 各向同性（`D_z/D_xy=0.968×`）、晶态 `PS₄³⁻`（`FW_MSD <= 0.345 Å²`），6/6 全过 → 自动蒸馏第 6 份技能卡 `skills/science-sulfide-sodium-electrolyte/SKILL.md`！零样本涌现**普适 `2×2` 离子（`Li⁺`/`Na⁺`）× 阴离子（硫化物/氧化物）规律**：软 `S²⁻` 骨架在锂电（`0.130 vs 0.234 eV`）与钠电（`0.145 vs 0.181 eV`）上均显著降低迁移活化能！
         - **真实 3 轮闭环自适应 GP-UCB 贝叶斯共掺杂（25 点二维硫银锗矿空间 `Li₆₋ₓPS₅₋ₓ(Cl₁₋ᵧBrᵧ)₁₊ₓ`）**：精确 RBF 高斯过程 + Kriging-Believer 批量 UCB 仅评测 **`12/25` 网格点（`48%` 采样效率、节省 `52%` 算力）**即在 `196.0 s` 内完成 3 轮自适应探索开发（GP 代理预测未测混卤体系误差 `<1%`：`1,469` vs 实测 `1,467.4 mS/cm`），认证冠军 **`Li₅PS₄Cl₂`（`1,874.5 mS/cm` = `+62.3%` vs `Li₆PS₅Cl`, `Eₐ=0.1304 eV`, `R²=0.9998`, NVE `9.48e-7`, 6/6 全过）**及低晶格应变混卤亚军 `Li₅PS₄Cl₁.₅Br₀.₅`（`1,851.2 mS/cm`, `FW_MSD=0.633` vs `0.737 Å²`）。
       - **第五波 — 超越锂电！第五材料体系钠离子 NASICON `Na₃Zr₂Si₂PO₁₂` & 自主 `Ta⁵⁺` 掺杂石榴石 LLZTO（`13.70 ns` 仅耗时 `157.3 s`，双 6/6 评审全过）**（[swarm_b_pro6000_wave5_llzto_nasicon.json](evidence/swarm_b_pro6000_wave5_llzto_nasicon.json)）：
         - **自主异价 `Ta⁵⁺` 掺杂火山发现（`Li₇₋ₓLa₃Zr₂₋ₓTaₓO₁₂`, 纯零样本 `Ta Z=73`）**：首轮 5 组分扫描（`x=0..1 @ 800 K`）自主锁定火山峰值 **`Li₆.₂₅La₃Zr₁.₂₅Ta₀.₇₅O₁₂`（`x*=0.75`，电导率 `+43.75%` 对比未掺杂 `213 → 306 mS/cm`，并在 `x=1.00` 出现火山回落）**；次轮阿伦尼乌斯标定（`600–1,000 K × 4 种子 × 250 ps`, NVE `2.66e-6`）将活化能由 **`0.2487 → 0.2341 eV`（`R²=0.9933`）**，`1,000 K` 电导率近翻倍至 **`450.3 mS/cm`** 且骨架维持超高刚性（`FW_MSD <= 0.146 Å²`, 6/6 全过）。
         - **第五材料体系（超越锂电！）：钠离子（`Na⁺`）NASICON `Na₃Zr₂Si₂PO₁₂`（`R-3c` 167 号空间群 → 精确正交 C-心 480 原子超胞，纯零样本 `Na Z=11 & Si Z=14`）**：通过 `4×10 ps` NVE 守恒审计（`3.00e-6 eV/atom/ps`）与 `600–1,000 K × 4 种子 × 250 ps` 阿伦尼乌斯标定（`σ_Na = 103.9 → 248.7 mS/cm`, **`Eₐ(Na⁺) = 0.1813 eV, R² = 0.9818`**, `D_z/D_xy = 1.418×`, `FW_MSD <= 0.244 Å² @ 1,000 K`, 6/6 评审全过）→ 自动蒸馏第 5 份技能卡 `skills/science-nasicon-sodium-electrolyte/SKILL.md`！
       - **端到端全流程真机闭环（`evomatter run-swarms`, `24.51 s`, `3/3` 阶段 `exit_code=0`）**（[hmz_live_dual_swarm_nvidia_pro6000.json](evidence/hmz_live_dual_swarm_nvidia_pro6000.json)、[e2e_dual_swarm_demo_trace_pro6000.json](evidence/e2e_dual_swarm_demo_trace_pro6000.json)）：Swarm A 推理 + **Swarm A 训练 `CUDA v19`（`0.893 s` 总耗时完成 5,000 步 PBEsol 真微调！）** + **主角 Swarm B**（32 观测、7 份 AutoSkills、`R = 1.0011` 零重编译接管权重、`300 K SCI-KILL-001` 预警 → `ComputeDemandSignal` → ROI `+522.9 s` → `990 ps` 实时三体系筛选 → 捕获防幻觉陷阱！）。
       - **第四材料体系：立方石榴石氧化物 LLZO `Li₇La₃Zr₂O₁₂`（`Ia-3d` 230 号空间群, 384 原子, 零样本 `La/Zr/O`）与物理评审自主纠错**（[swarm_b_pro6000_llzo_and_16ns_batched.json](evidence/swarm_b_pro6000_llzo_and_16ns_batched.json)）：独立 `PhysicsRubricGrader` **驳回第 1 轮**（`60 ps × 4 种子`: `R²=0.6849 < 0.90`）→ Swarm B 自主调用 `CUDA v14_batch_md`（`R=20`）4.2× 扩长至 **`5.40 ns`（仅 `80.32 s` = `5,808 ns/day`）** → 精准复现教科书级氧化物势垒 **`Eₐ = 0.2487 eV`（`R²=0.9955`, 6/6 评审全过）**、**3D 各向同性（`D_z/D_xy = 0.976×` vs LGPS 1D `2.80×`）**及**超高刚性 `ZrO₆/LaO₈` 晶格（`1,000 K` 下 `FW_MSD = 0.178 Å²`，较硫化物刚硬 `>10×`！）** → 自动蒸馏第 4 份技能卡 `science-garnet-oxide-electrolyte`！
       - **`16.32 ns` 冬季 `250 K` vs 室温 `300 K` 批量纳秒马拉松（`148.56 s` = `9,491 ns/day`, `R=16`）**：在 `1.0 ns` 尺度上，`300 K` 跨过扩散阈值（`MSD=28.26 Å²`, `σ=60.4 mS/cm`, `β=0.777`, `hops=21.7%`），而 `-23 °C (250 K)` 即便跑满 `1.0 ns` 仍处于关联亚扩散笼锁态（`MSD=10.58 Å²`, `σ=23.8 mS/cm`, `β=0.588`, `hops=6.9%`, `FW_MSD=0.316 Å²`）。
       - **第三材料体系四方 LGPS（`D_z/D_xy = 2.49–3.24×`, `Eₐ=0.145 eV, R²=0.9973`）+ 七相 Cl/Br/I 火山 + 异价空位掺杂（`Li₅.₅PS₄.₅Cl₁.₅` `1,106` → `Li₅PS₄Cl₂` `1,358 mS/cm`）+ 实时双向闭环（`N=3,328`, `24.66×` 端到端 MD）**。
   - **四芯片实机验证状态**：**华为昇腾 910C**（CANN 9.2.0 `28.71×` / `913→2` 核）、**华为昇腾 910B4**（CANN 9.0.0 `bisheng` + **零 `torch_npu` 纯 ACL 全 `16/16` 化学组分覆盖 `10` 大材料体系 + `2` 固固电池界面（`21` 元素, `dw_e0e1 == 0.0`, `0` 重编译）+ `14×` 千步纯 ACL NVE MD 全绿（含正极界面 `LiCoO₂|ccp-Li₃InCl₆` `1.08e-7 eV/at/ps`）**，[ascend_910b4_v8_16chem_21elem.json](evidence/ascend_910b4_v8_16chem_21elem.json)）、**摩尔线程 S5000**（`141.4925×`, `Attempt #174184`）与 **NVIDIA RTX PRO 6000 Blackwell**（**双跨领域迭代微调⇄MD 闭环 `2/2` 全 4/4 GREEN 早停** + **`12,215 ns/day = 10,278×` LAMMPS！** / `CUDA v22` **`149.28× B=8` / `140.61× A08` / `99.48× B=32` / `0.809 s` 5k 微调 [0B 溢出]** / 累计 **`293.53 ns`** 真机 MD 覆盖 11 类体系 + 2 固固界面 & 22 种元素）；`pytest` **18/18** + **`evomatter demo`** 一键演示 CLI + **9/9** `hmz-core` 工作流 + **19** 注册引擎 + **16/16** 动态 SOL 任务 + **15** 份科学 AutoSkills（`19` 份总技能）+ **49** KB + **102** QD + **61** 观测节点（`12` 条避坑教训）+ 3D Web **37/37** 实时完整性审计（含 **5 幕交互式演示向导**）全绿。

---

## 仓库材料与完成度索引

| 类别 | 关键文件 / 目录 | 说明 | 完成度 |
|---|---|---|---|
| **进度周报与卡点记录** | [PROGRESS.md](PROGRESS.md) | 按周记录研发进展、国产芯片踩坑/解法（`KILL-008`、`OPT-INF-005`、UB 排布）与下阶段计划 | **持续更新 (W1–W2)** |
| **技术架构白皮书与图稿** | [docs/DUAL_RSI_ARCHITECTURE_SPEC.md](docs/DUAL_RSI_ARCHITECTURE_SPEC.md), [docs/assets/EvoMatter-16x9.png](docs/assets/EvoMatter-16x9.png) | 分层双 RSI 形式化规范、四芯片实测矩阵、解耦定理与 4K 分层架构图 | **100% 完成** |
| **核心包与不可变裁判** | [pyproject.toml](pyproject.toml), [src/evomatter/](src/evomatter/) | `evomatter` (`demo`/`audit`/`run-swarms`) & `accel-run` CLI、SHA-256 锁定 `judge/`、OCI 层与记忆库 | **100% 完成 & 审计全绿** |
| **隔离启动器与 9-Flow 编排** | [launcher/](launcher/), [workflows/](workflows/), [tasks/](tasks/), [skills/](skills/) | KDA `tightened()` 物理围栏、多芯片独占 Broker、9 个 `hmz` 工作流与 19 份技能卡（含 15 份科学 AutoSkills） | **100% 完成 (`hmz-core` 实测)** |
| **跨芯片原生算子引擎** | [engines/ascend_cann/](engines/ascend_cann/), [engines/common/](engines/common/), [engines/nvidia_cuda/](engines/nvidia_cuda/) | 昇腾 `v8_AscendC` + `adam_fused17`（910C + 910B4 CANN 9.0.0 **16/16 组分 [10 体系 + 2 界面] & 14× 千步 NVE** 纯 ACL）；NVIDIA `v13`、`v14_batch_md`（**`12,215 ns/day = 10,278×` LAMMPS！**）+ `v22`（**`149.3× B=8 / 140.6× A08 / 99.5× B=32 / 0.809 s` 5k 微调，0B 溢出**） | **4 款芯片 100% 实测** |
| **自主材料科研与记忆库** | [science/](science/), [knowledge/](knowledge/) | **双跨领域迭代微调⇄MD 闭环（电池 + `H2O-PBE0TS` 液态水 `2/2` 全 4/4 GREEN 早停！）** + **`293.53 ns`** 通用图谱（11 体系 + 2 界面 & 22 元素）、49 条 EvoKernel KB、61 节点观测图与 15 份科学 AutoSkills | **100% 完成** |
| **实机证据与 3D 轨迹** | [evidence/](evidence/) | 全部带哈希时间戳的四芯片实机 JSON（S5000 / 昇腾 910C&910B4 / PRO 6000）、102 生态位 QD 档案、`53.95 s` 实时端到端双蜂群轨迹与 38 组三维轨迹（含电池 & 液态水 `Iter 0` vs 终轮对比） | **100% 完成** |
| **5 页 3D 交互 Web 原型** | [web/](web/) (`node web/server.mjs`) | 首页主角迭代收敛看板 + `Iter 0` vs 终轮 3D 实验室对比 + **5 幕交互式舞台演示向导** + 11 体系通用图谱 | **100% 完成 (37/37 审计全绿)** |
| **统一自动化测试套件** | [tests/test_core_platform.py](tests/test_core_platform.py), [tests/test_hmz_flows.py](tests/test_hmz_flows.py) | 覆盖反作弊门禁、OCI 层、物理防幻觉裁判、实时 `hmz` 桥接、15 份科学 AutoSkills、双领域闭环、293+ ns、`v22`、910B4 `16/16 + 14× NVE` 与 `evomatter demo` 的 18 项自动化测试 | **18/18 全绿** |

---

## 快速启动与验证

### 1. 启动零依赖 5 页 3D Web 原型（仅需 Node.js）

```powershell
node web/server.mjs
```

浏览器打开 **`http://127.0.0.1:8787`**：
- **01 · Home（首页）**：可交互旋转 3D `Li₆PS₅Cl` 晶体、自然语言科研入口与实机核心指标卡（S5000 `141.49×`、昇腾 `v8_AscendC` `28.71×`、阿伦尼乌斯 `R²=0.980`）。
- **02 · Research（科研工作台）**：材料/芯片配置器、实时 EvoKernel 知识库检索、Swarm B v2.0 权重无关解耦实测表（`R = 0.9960–1.0058`）与三轮（`2 ps → 6 ps → 30 ps`）六温度扩长结果。
- **03 · Swarm（蜂群指挥中心）**：可交互双蜂群架构图、实机 4 臂双 RSI 架构消融（`6.06×`）、L3 元进化自动回滚账本与实时事件流。
- **04 · Laboratory（三维对比实验室）**：同步双视角 3D 原子轨迹播放器（`Li₆PS₅Cl` 250 K vs 300–700 K 与 `2000 K` 液态 `AgPd`）、同步 MSD / 阿伦尼乌斯 / RDF / Van Hove `G_s(r, 10 ps)` 曲线、20 秒同预算对比（`v8_AscendC` 跑出 `10.2 ps`）与 `297 ps` 三相卤素掺杂机理。
- **05 · Evolution（算力进化中心）**：三芯片卡片、MTT S5000 时间机器回放（`1× → 141.49×`）、真实 CANN Profiler 火焰图（`913 → 2` 核）、多尺度拐点对比（`v8_AscendC` vs `v6_half_edge`）、KDA² 6 门禁评分卡及一键 **实时加密完整性审计**（`8/8 全绿`）。

### 2. 运行统一 `16/16` 自动化测试与 CLI 审计

```powershell
uv run --python 3.13 --group dev pytest -v
uv run --python 3.13 --with-editable . evomatter audit --repo .
```

### 3. 一键运行无头 NVIDIA CUDA / Triton 评测（第三芯片）

```powershell
node scripts/run_colab_h100.mjs
```
通过带碰撞检测的 `google-colab-cli` 隔离会话（`evomatter-*` 前缀）在 NVIDIA CUDA 上执行同一套 KDA² 6 门禁 + 4-Leg ABBA 评测套件（`engines/nvidia_cuda/triton_dpa4c_kernel.py` + `swarm_a_nvidia_triton_bench.py`）。

---

## 仓库目录结构（v3.0 Clean-Core）

```text
evomatter/
├── README.md                            # 英文主说明（English Default）
├── README.zh-CN.md                      # 简体中文说明（当前文档）
├── PROGRESS.md                          # 每周研发进度与国产芯片适配排雷日志
├── LICENSE                              # MIT + NO CLAUDE 协议 (MITNC-1.0)
├── THIRD_PARTY_NOTICES.md               # 上游开源协议（Apache-2.0 / MIT / CC-BY-4.0）与 BibTeX 引用
├── pyproject.toml                       # 可安装 Python 包配置（导出 evomatter & accel-run CLI）
├── src/evomatter/                       # 单一真源核心包
│   ├── cli.py / accel_run.py            # 统一智能体/裁判 CLI 与跨芯片独占运行器
│   ├── judge/                           # [不可变边界] 6 门禁、5 阶段 + Rebind、SOL、GRM、物理防幻觉评审
│   ├── delivery/oci_layer.py            # RSIBench-Infra 先交付后优化原子 OCI 白盒增量层
│   ├── registry/engine_contract.py      # 权重无关解耦引擎注册表 + ComputeDemandSignal + ROI 门禁
│   ├── memory/                          # EvoKernel 记忆库、Kernaut QD 档案、因果观测图、AutoSkills、事件总线
│   ├── tasks/spec.py                    # 算力与材料科研统一 task.toml 发现器
│   ├── backends/broker.py               # 多芯片独占调度 Broker（npu-smi / nvidia-smi / mthreads-gmi）
│   └── meta/meta_evolution.py           # L3 元进化门禁（性能回归强制自动回滚）
├── launcher/                            # KDA 级物理隔离启动器（stage_cells / broker / launch / cellctl）
├── workflows/                           # 9 个标准 Humanize (hmz) Flowverse 工作流（workflows/hmz.toml）
├── tasks/                               # 冻结任务契约（dpa4c/* 算力任务 + science/* 材料科研任务）
├── engines/                             # 实机原生算子（ascend_cann/、common/、nvidia_cuda/）
├── science/                             # 核心 MD 指标库、数据转换器与实测实验脚本（experiments/）
├── skills/                              # 模块化芯片技能卡（4）与蒸馏科研技能卡（2）
├── knowledge/                           # EvoKernel 记忆库 v1（22 条）与持久化因果观测图（8 节点）
├── evidence/                            # 带时间戳的实机基准、消融数据与 9 组 3D 原子轨迹
├── web/                                 # 零依赖 5 页 3D Web 应用（http://127.0.0.1:8787）
├── docs/                                # 正式分层双 RSI 架构白皮书（v3.0）与 4K 分层架构图
├── scripts/                             # 实机集成验证与测试报告生成脚本
└── tests/                               # 统一 16/16 Pytest 自动化测试套件（test_core_platform、test_hmz_flows）
```

---

## 三芯片实机算力矩阵

| 芯片厂商 | 硬件型号 | 接入方式 | 实测状态 |
|---|---|---|---|
| **华为昇腾** | `Ascend910_9382`（双芯，CANN 9.2.0） | HiDevLab / OpenLiBing SSH | **主实测平台**：`v8_AscendC` `28.71×`（`98.75×` LAMMPS）、`913→2` 核、`v6_train` `5.29×`、`981 ps` 真实 MD、`R = 0.9960–1.0058` |
| **摩尔线程** | MTT S5000（`MUSA`） | 官方云端评测 | **已验证知识种子**：`1× → 141.4925×`（训练 `612.12×`、推理 `32.71×`、应用分 `95.30`，`Attempt #174184`） |
| **NVIDIA** | RTX PRO 6000 Blackwell（`sm_120`, 96 GB, CUDA 13.0） | Google AI Ultra (`colab-cli`) | **3 轮 RSI 实机验证**：原生 CUDA `v9` `162.63×`（`0.035 ms`, `SOL=0.996`）、训练 `v7` `27.82×`（`SOL=0.966`）、融合 MD `0.061 ms/step`（`1,200×` LAMMPS）、`14.18 s` 跑完 `204 ps`、`R = 1.0003–1.0031`、6/6 物理评审全过 |

---

## 致谢、第三方声明与引用

EvoMatter 借鉴并诚挚致谢以下开源项目、基准框架与公开科研数据集（所有参考设计均针对 DPA4C 与异构芯片进行了洁净室重构，并完整保留上游归属与原始协议）：

- **[Humanize (`hmz`)](https://github.com/humanfia/humanize)**（*Apache-2.0*，Copyright 2026 Zijian Zhang / Humanfia；Liu et al., `arXiv:2610.08900`）—— Flowverse 运行时接口（`hmz>=0.4.5`）与 `Outworlder` `Face` 协议。
- **[NVlabs/kda](https://github.com/NVlabs/kda)**（*Apache-2.0*，Copyright 2026 NVIDIA CORPORATION & AFFILIATES）—— 隔离 Cell 编排、`tightened()` 权限围栏、5 阶段裁判与图重绑及 EDA/KDA 工作流范式。
- **[GenSI-THUAIR/RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)**（*MIT*，Copyright 2026 RSIBench contributors；Wu et al., 2026）—— 先交付后优化 OCI 白盒增量层契约、解析 SOL Roofline 评分与双轨 GRM 合规/归因裁判。
- **[EvoScientist/EvoScientist](https://github.com/EvoScientist/EvoScientist)**（*Apache-2.0*，Copyright 2026 EvoScientist；Lyu, Zhang et al., `arXiv:2603.08127`）—— 持久化因果观测图、AutoSkills 技能蒸馏与独立物理评审机制。
- **[Zenodo 18902499](https://doi.org/10.5281/zenodo.18902499)**（*CC-BY-4.0*，A. Poletayev, 2026）—— `Li₆PS₅Cl` 硫银锗矿固态电解质 PBEsol DFT 数据集（通过 `science/datasets/prepare_li6ps5cl.py` 按需下载切分，本仓库不分发原始数据）。
- **DeePMD-kit / DPA 相关文献**（Wang et al., *Comput. Phys. Comm.* 2018）—— 仅作为 DPA4C 数学模型文献引用（未打包、未链接任何 `deepmd-kit` LGPL-3.0 源码）。

完整版权声明、Apache-2.0 / MIT 逐字协议原文、改编说明与 BibTeX 引用见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。

---

## 开源协议

EvoMatter 原创代码、原生算子、工作流与文档采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）开源。第三方依赖、公开数据集与上游参考声明均继续受其各自原始协议约束，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
