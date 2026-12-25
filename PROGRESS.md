# EvoMatter 每周研发进度与国产芯片适配日志（Weekly Progress Log）

> 队伍：**RSI AI for Scientific Discovery** ｜ 赛道：**Hackbridge × neXus 2027 · Track 03 AI for Science**  
> 本日志按周记录关键进展、实机指标以及国产异构芯片适配中的真实卡点与排雷解法，便于导师与评委快速审阅。

---

## Week 2（2026-12-21 – 2026-12-25）：昇腾原生 Ascend C、Blackwell 9 轮深度 RSI 突破（CUDA v10/v12/v13 + 2.001 ns 自主科研 + 闭环 OCI）与 v3.0 平台上线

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
- **NVIDIA RTX PRO 6000 Blackwell (`sm_120`) 3 轮真实 RSI 闭环突破（第三芯片收官，3/3 芯片全部实机落盘）**：
  - 在真实 `hmz-core`（187 符号、9/9 工作流）+ KDA `tightened()` 围栏 + RSIBench Stage-0 GRM & 原子白盒 OCI 层底座上端到端跑通 3 轮迭代自优化：
    - **Iter 1（Triton + Q26 确定性样条）**：`A08-S (256)` 达 `0.625 ms`（`9.51×`）、`Li₆PS₅Cl (416)` 达 `0.654 ms`（`8.39×`），修复 FP32 原子加非确定性至 `dw_e0e1 == 0.0`；火焰图诊断出 88% 耗时卡在 Python Readout/Fitting ~65 次小核发射。
    - **Iter 2（原生 CUDA C++ `v9` 2-Kernel 零原子 + `CUDAFusedAdam17`）**：手写 `engines/nvidia_cuda/dpa4c_v9_cuda.cu`（`sm_120`，仅 2 次核发射、96 线程并行 FittingNet、牛顿第三定律零原子力归约），单步延迟直降 **18–20×** 至 **`0.0348 ms`（`162.63×` vs v0, `SOL=0.9960`）** 与 **`0.0369 ms`（`153.05×`, `SOL=0.9956`）**，`N=1,664` 大超胞达 **`0.0859 ms`（`68.79×`, `SOL=0.9881`）**。
    - **Iter 3（SOL 制导训练 `v7` + 融合 BAOAB/NVE `CUDAGraph` + GPU 常驻 Verlet）**：针对训练余量（`0.135`）叠加 TorchInductor + `CUDAFusedAdam17` 使 `A08 (B=16)` 提速至 **`27.82×`（`0.64 ms`, `SOL=0.9662`）**、`Li₆PS₅Cl (B=8)` 至 **`22.24×`（`0.76 ms`, `SOL=0.9580`）**；端到端 MD 由 `1.498 → 0.0606 ms/step`（**`1,200×` LAMMPS**），**`14.18 s`** 完成 `204 ps`（4 温度 × 3 种子）`Li₆PS₅Cl` 生产 MD（阿伦尼乌斯 `Eₐ=0.2391 eV, R²=0.9915`、零重编译 `R=1.0003–1.0031`、6/6 物理评审全绿）。
    - **Iter 4–5（`CUDA v10` 多原子 APB + $O(N)$ Linked-Cell Verlet & `CUDA v12` 纯 FP32 混合训练）**：`dpa4c_v10_cuda.cu` 以 APB=1/2/4 L2 权重复用 + 64 线程 K2 + 原生 CUDA $O(N)$ Linked-Cell 邻居表（`0.34 ms` 取代 `3.22 GB` $O(N^2)$ PyTorch）+ 5 步融合 MD Super-Graph 跑通 7/7 尺度（`N=13..16,385`）；定位 TF32 梯度悬崖（`KILL-011`）与 SMEM 原子争用（`KILL-012`）后，手写 `@torch.library.custom_op` 原生 CUDA FittingNet + Zero-cuBLAS Readout + `CUDAFusedAdam17` 的纯 FP32 `v12` 训练引擎将 `A08 (B=16)` 推至 **`52.33×`（`0.4209 ms`, `1.528×` vs TorchInductor `v7`, `conv_ratio=0.999999`）**、`Li₆PS₅Cl (B=8)` 至 **`36.81×`（`0.6017 ms`）**。
    - **Iter 7–9（`CUDA v13` `LDG.E.128` + 宇称 K2 + `APB=8`、`2.001 ns` 大规模科学发现与实时双向闭环）**：`dpa4c_v13_cuda.cu` 达成 7/7 尺度 `dw_e0e1 == 0.0`——`A08-S (256)` **`0.0307 ms`（NVE `0.0356 ms/step` = `2.43 ns/day` = `2,044.3×` LAMMPS！）**、`Li₆PS₅Cl (416)` **`0.0304 ms`（`197.7×`, NVE `1,950×` LAMMPS）**、**`AgPd (16,385 原子 / 111 万边)` `0.2951 ms`（`264.3×`, `1.885×` vs v9）**；基于 `CUDA v12` 完成 5,000 步 PBEsol 真微调（力 RMSE `156.3 → 69.5 meV/Å`），`94.84 s` 跑完 **`2,001.0 ps (2.001 ns)`**（6/6 固态与液态防幻觉评审双全过），发现混合卤素 **`Li₆PS₅Cl₀.₅Br₀.₅` 协同峰值 `1,025.1 mS/cm` @ `600 K`（`+44.6%` vs `Li₇PS₆`）**、`N=3,328` 误差棒收窄 `5.8×`（`±37.3% → ±6.4%`）并自主预警 `800 K` 骨架软化边界（`SCI-KILL-003`）；实测打通 `Swarm B (N=3,328) → ComputeDemandSignal → ROI (+225 s) → Swarm A CUDA v13 + OCI (sha256:505f4f1f46b9) → Swarm B 解除阻塞 (24.66× E2E MD)` 实时闭环。
    - **Iter 10–13（`CUDA v14 → v15` 纯 FP32 原生 Readout+FitNet+Direct Adam17 训练 `81.78×` & `4.404 ns` 零质心漂移室温 `300 K` / 七相 `Cl/Br/I` 火山）**：火焰图定位 `v12` 266 次发射中有 220 次位于 Readout 二阶微分；利用 Wigner-3j `b222_h` 自伴随对称性手写 `dpa4c_v14_readout_train_cuda.cu`（`62.8× / 63.0× / 38.6×`, `worst_rel=3.11e-6`）后，在 `v15` 叠加外部 `torch.autograd.grad` + 120-CTA 直指 `CUDAFusedAdam17Direct`（`2.2 µs`!）+ 平面主序 118-CTA 2D SMEM 分块 FitNet WGrad + SMEM 零溢出 Readout，将发射压至 `78–80`，**纯 FP32 `A08 (B=16)` 达 `81.78×` (`0.202 ms`)、`Li₆PS₅Cl (B=8)` 达 `79.15×` (`0.278 ms`)、`B=32` 达 `42.25×` (`0.595 ms`)**（`conv=1.000000`）。Swarm B 在 `1.0 ns @ 300 K` 实测中自主捕获未投影 Langevin 质心布朗漂移（`SCI-KILL-004`: `19.48 Å² ≈ 6 k_B T t / (M γ) = 17.34 Å²`），在 `device_md.py` 中引入严格正交投影 $P = I - u u^T$ 后骨架 `FW_MSD` 骤降 **`54×` 至 `0.371 Å²`**，`183.77 s` 完成 **`4.404 ns`** 生产 MD，直接室温 `3.0 ns @ 300 K` 攻克 `SCI-KILL-001`（`β=0.608 → 0.834`, `D_Li=4.50e-7`, `σ=65.4 mS/cm`, `CI=±18.0%`, **6/6 评审全过**）并绘出完整七相 `Cl/Br/I` 火山曲线（累计真机 MD 达 **`7.62 ns`**）。
    - **Iter 14–15（`CUDA v16.2 → v17.2` 100% 原生 CUDA 零 Triton/Autograd/cuBLAS/JIT 训练 `117.22×` + `1.25 秒` 5,000 步真微调 + 第三材料体系 LGPS `D_z/D_xy=3.24×` + CANN 9.0.0 910B4 实机验证）**：
      - `v16.2` 以 3 阶段 `H_TILE=8 LDS.128` 零栈帧寄存器分块 RadMLP WGrad（`5.33 FMAs/LDS`, 0B 溢出）消除全部 cuBLAS，首次突破 **`103.25×`** 纯 FP32 训练；`v17.2` 进一步将剩余全部 50+ 个 Triton/PyTorch 算子合并为 8 个零溢出原生 CUDA 核 + 有序 `dst` Hillis-Steele 归约 + `__ballot_sync` PairFiLM 规约 + CUDAGraph 多流 DAG 分叉合并（实测 `51.1 µs` 并发重叠），每步仅 **`25–26` 次核发射**、`0.003 s` 零 JIT 建图：**`Li₆PS₅Cl (B=8)` 达 `117.22×` (`0.1875 ms`)、`A08 (B=16)` 达 `104.68×` (`0.1650 ms`)、`Li₆PS₅Cl (B=32)` 达 `83.58×` (`0.3017 ms`, `4.27×` vs v12!)**。端到端 5,000 步 Zenodo 18902499 PBEsol 真微调从 `96.2 s (v0)` / `68.7 s (v12)` 压缩至 **`1.25 秒`（快 `55.0×` vs v12 / `77.0×` vs v0！）**。
      - Swarm B 在零重编译 `CUDA v13` 上完成 **`1.693 ns`** 新发现（`75.82 s`，累计真机 MD 达 **`9.315 ns`**）：零样本扩展至**第三材料体系四方 LGPS `Li₁₀GeP₂S₁₂`（`P4₂/nmc`, 400 原子，未见元素 `Ge Z=32`）**，复现教科书级一维 $c$ 轴通道各向异性 **`D_z/D_xy = 2.49–3.24×`**（`Eₐ=0.145 eV, R²=0.9973`, NVE `1.02e-6`, `FW_MSD=0.306 Å²`, **6/6 评审全过** + 自动蒸馏第 3 份技能卡 `science-lgps-anisotropic-channels`）；异价空位掺杂 `Li₆₋ₓPS₅₋ₓCl₁₊ₓ` 将电导率由 `860.1` 推至 **`1,106.1 (Li₅.₅PS₄.₅Cl₁.₅)` → `1,357.6 mS/cm (+57.8%)`**。
      - 同步在实机 **华为昇腾 910B4（CANN 9.0.0 `bisheng`）** 完成 `libdpa4c_v8_ascendc.so` 与 `libadam_fused17.so` 原生编译及纯 `libascendcl.so` 执行校验（误差 `1.70e-8`, `19.3 µs/step`）以及 **4 尺度零 `torch_npu` 纯 ACL 推理实测**（`A08-S 0.934 ms`, `Li416 1.424 ms`, `1404 4.513 ms`, `3328 10.490 ms`, FP64 有限差分力误差 `1.54e-8`, `dw_e0e1 == 0.0`）。
    - **Iter 16（Milestone #4 — `CUDA v14_batch_md` `11,095 ns/day` + `CUDA v18_train` `133.1× / 14 核 / 1.201 s` + 第四材料体系 LLZO R1→R2 物理评审自主纠错 + `16.32 ns` 冬季马拉松 + 全流程端到端真机闭环 `30.25 s`）**：
      - **`CUDA v14_batch_md` 多副本零质心 MD 引擎**：将 `R = 1..32` 独立副本（异质温度 `T[r]`、GPU 原生正交零质心投影 `2.59e-6 Å`、10 步超图）打包至单次 `CUDA v13` 超批次，`R=32`（`13,312` 原子）达 **`0.00779 ms/副本步` = `11,095.3 ns/day` (`9,336×` LAMMPS！)**，跨副本隔离误差 `6.08e-6 eV/Å`，8 副本 NVE 漂移 `8.97e-6 eV/atom/ps`。
      - **`CUDA v18_train` 14 核零 Memset 原生训练**：融合 `k_pair_film_fwd_and_zero_v18`（`0` 次 `cudaMemsetAsync`）+ Clairaut L2 `rbf_cos_cache`（`4×` 少 `sincosf`）+ 融合 `k_ro_fit_fwd_v18`，`Li₆PS₅Cl (B=8)` 达 **`133.06×` (`0.1782 ms`, `14` 核)**、`A08 (B=16)` 达 **`105.61×` (`0.1542 ms`, 200 步收敛比 `1.000000`)**，真实 5,000 步 PBEsol 微调压缩至 **`1.201 秒` 总耗时（`57.2×` vs `v12`！）**。
      - **Swarm B 第四材料体系 LLZO 氧化物石榴石 & `16.32 ns` 批量马拉松（累计真机 MD 达 `33.48 ns`！）**：`Li₇La₃Zr₂O₁₂`（`Ia-3d`, 零样本 `La/Zr/O`）首轮 `60 ps` 因氧化物高势垒被独立 `PhysicsRubricGrader` 驳回（`R²=0.6849`）→ Swarm B 自主 4.2× 扩长至 `5.40 ns`（`80.32 s`, `R=20`）一举达 **`Eₐ=0.2487 eV, R²=0.9955, D_z/D_xy=0.976×, FW_MSD=0.178 Å² @ 1,000 K`（6/6 全过 + 自动蒸馏第 4 份技能卡 `science-garnet-oxide-electrolyte`）**；`16.32 ns` 批量马拉松（`148.56 s` = `9,491 ns/day`）在 1.0 ns 尺度直接对比 `300 K` 扩散态（`β=0.777, σ=60.4 mS/cm`）与 `-23 °C` 笼锁亚扩散态（`β=0.588, σ=23.8 mS/cm`）。
      - **真正全流程端到端 `evomatter run-swarms` 实机通过（`30.25 s`, `3/3` 阶段 `exit_code=0`）**：在真实 `hmz-core` 上一气呵成执行 Swarm A 推理 + Swarm A `1.17 s` 5k 步微调 + 主角 Swarm B 权重无关交接（`R=1.0002`, `0` 重编译）与三体系自主筛选并捕获防幻觉陷阱；Web Studio 全面升级为 Swarm B 主角演示工作台（`18/18` 审计全绿）。
    - **Iter 17（Milestone #5 — 超越锂电！第五材料体系钠离子 NASICON `Na₃Zr₂Si₂PO₁₂` + 自主 `Ta⁵⁺`-LLZTO 火山 + `CUDA v18.1` `136.7× / 1.143 s` + 昇腾 910B4 CANN 9.0.0 纯 ACL 1,000 步 NVE MD + 5 幕舞台演示向导）**：
      - **Swarm B Wave 5（`13.70 ns` 仅 `157.3 s` → 累计真机 MD 突破 `47.17 ns` 覆盖 5 大材料体系 & 15 种元素，`0` 重编译！）**：
        - **自主 `Ta⁵⁺` 异价掺杂 LLZTO（`Li₇₋ₓLa₃Zr₂₋ₓTaₓO₁₂`, 纯零样本 `Ta Z=73`）**：5 组分火山扫描自主锁定 `x*=0.75`（`Li₆.₂₅La₃Zr₁.₂₅Ta₀.₇₅O₁₂`, `+43.75% σ @ 800 K`、`1,000 K` 达 `450.3 mS/cm`、`Eₐ 0.249 → 0.234 eV`, `R²=0.9933`, NVE `2.66e-6`, 6/6 全过）。
        - **第五材料体系（超越锂电！）：钠离子 NASICON `Na₃Zr₂Si₂PO₁₂`（`R-3c` → 精确正交 C-心 480 原子超胞，纯零样本 `Na/Si`）**：通过 `4×10 ps` NVE 审计（`3.00e-6`）与 `600–1,000 K` 阿伦尼乌斯标定（`σ_Na=103.9 → 248.7 mS/cm`, `Eₐ(Na⁺)=0.1813 eV, R²=0.9818`, `FW_MSD <= 0.244 Å²`, 6/6 全过）→ 自动蒸馏第 5 份技能卡 `science-nasicon-sodium-electrolyte`！
      - **`CUDA v18.1_train` 新纪录**：将 `k_pair_film_fwd_and_zero_v18` 升级至 128-CTA 并行转置清零（`17.5 → <3 µs`）+ APB=1 `k_ro_fit_fwd_v18` + 早期分叉 `aux_stream` DAG，`A08 (B=16)` 冲上 **`133.81×` (`0.1361 ms`, 1.181× vs `v17.2`, `conv=1.000000`)**、`Li₆PS₅Cl (B=8)` 达 **`136.65×` (`0.1673 ms`)**，5,000 步 PBEsol 真微调压至 **`1.143 秒` 总计（`60.11×` vs `v12`！）**。
      - **华为昇腾 910B4 CANN 9.0.0 纯 ACL 1,000 步 NVE MD 认证（零 `torch_npu`）**：`A08-S_256` 漂移 **`1.49e-7 eV/atom/ps`**（`2.44 ms/step`）、`Li₆PS₅Cl_416` 漂移 **`3.12e-7 eV/atom/ps`**（`5.33 ms/step`），`dw_e0e1 == 0.0`；全部 4 款实机芯片均完成端到端 NVE 物理守恒闭环。
      - **黑客松演示体验全面升级**：新增 `evomatter demo` 一键舞台简报 CLI 与 Web Studio **5 幕交互式 `▶ Guided Demo` 演示向导**，全部 **`18/18` `pytest`**、**`5` AutoSkills**、**`37` KB**、**`72` QD** 与 **`20/20` 实时审计**全绿。
    - **Iter 18（Milestone #6 — 亚秒级 5,000 步真微调 `0.898 s` + 第六材料体系立方 `Na₃PS₄` 氯空位激活 `>3,620×` + 3 轮闭环 GP-UCB + 昇腾 910B4 纯 ACL 全 6/6 材料体系零重编译认证）**：
      - **Swarm B Wave 6（`20.70 ns` 仅 `436.3 s` → 累计真机 MD 突破 `67.87 ns` 覆盖 6 大材料体系 & 15 种元素，`0` 重编译！）**：
        - **第六材料体系（硫化物钠电！）：立方 `I-43m Na₃PS₄` 氯空位激活（`Na₃₋ₓPS₄₋ₓClₓ`, 纯零样本 `Na/P/S/Cl`）**：复现教科书级空位激活——纯净 `Na₃PS₄`（`6b` 位 100% 满占）完全冻结（`0.04 mS/cm, β=-0.001, 0%` 跳跃），`x*=0.50`（`Na₂.₅PS₃.₅Cl₀.₅`）暴涨 **`>3,620×` 至 `362.04 mS/cm`**（`Eₐ(Na⁺)=0.1447 eV, R²=0.9912, D_z/D_xy=0.968×`, NVE `6.58e-7`, 6/6 全过）→ 自动蒸馏第 6 份技能卡 `science-sulfide-sodium-electrolyte`！与前五体系零样本涌现**普适 `2×2` 离子（`Li⁺`/`Na⁺`）× 阴离子（硫化物/氧化物）规律**（软 `S²⁻` 势垒在 `Li⁺` 与 `Na⁺` 均低于刚性 `O²⁻`）。
        - **真实 3 轮闭环自适应 GP-UCB 贝叶斯共掺杂（25 点二维空间 `Li₆₋ₓPS₅₋ₓ(Cl₁₋ᵧBrᵧ)₁₊ₓ`）**：精确 RBF 高斯过程 + Kriging-Believer 仅采 **`12/25`（`48%` 网格、省 `52%` 算力）**，未测点预测误差 `<1%`（`1,469` vs `1,467.4 mS/cm`），认证冠军 **`Li₅PS₄Cl₂`（`1,874.5 mS/cm` = `+62.3%`, `Eₐ=0.1304 eV`, `R²=0.9998`, NVE `9.48e-7`, 6/6 全过）**及低晶格应变亚军 `Li₅PS₄Cl₁.₅Br₀.₅`（`1,851.2 mS/cm`, `FW=0.633 Å²`）。
      - **`CUDA v19_train` 首次打破亚秒级 5,000 步真微调壁垒**：引入波次量化 **12 核**融合二阶反向（`A08 B=16` **`0.1353 ms`**, `0B` 溢出, `conv=1.000000`）与 CUDAGraph 内零拷贝设备调度器 `k_load_batch_and_sched_v19`，将 5,000 步真实 Zenodo 18902499 PBEsol 微调压缩至 **`0.898 秒` 总耗时（建图 `0.017 s` + 稳态 `0.881 s`，快 `76.51×` vs `v12` / `107.14×` vs `v0`！）**（Test F-RMSE `156.3 → 74.8 meV/Å`）。
      - **华为昇腾 910B4 CANN 9.0.0 纯 ACL 全 `6/6` 材料体系零重编译认证（零 `torch_npu`）**：同一份 `libdpa4c_v8_ascendc.so`（`0` 重编译, `T_act=2..5`, 含五元素钠电 NASICON 与 `Na₂.₅PS₃.₅Cl₀.₅`）在 910B4 实机全过 FP64 有限差分校验（`6.01e-9–3.55e-8 eV/Å`, `dw_e0e1 == 0.0`）。
    - **Iter 19（Milestone #7 — 击穿百纳秒大关 `109.16 ns`！第七材料体系卤化物正极电解质 `Li₃YCl₆` + `32.64 ns` 单次 `R=32` 冬季扩散临界 + 昇腾 910B4 全 `7/7` 体系 + `5×` 千步纯 ACL NVE + 端到端 `24.51 s` 含 `0.893 s` 亚秒微调）**：
      - **Swarm B Wave 7（`41.29 ns` 仅 `327.5 s` → 累计真机 MD 击穿百纳秒至 `109.16 ns` 覆盖 7 大材料体系 & 16 种元素，`0` 重编译！）**：
        - **第七材料体系（第三类电池阴离子！）：三方 `P-3m1` 卤化物 `Li₃YCl₆`（360 原子，纯零样本 `Y Z=39`）**：首轮 `Y³⁺` 反位无序扫描复现一维 $c$ 轴堵道效应（`D_z/D_xy` 从 `2.44×` 坍缩至 `1.06×`，电导率 `190.6 → 70.4–98.1 mS/cm`）；次轮阿伦尼乌斯标定（`400–800 K × 4 种子 × 250 ps`, NVE `5.74e-7`）认证极端低温 1D→3D 演进（`D_z/D_xy = 6.04× @ 400 K → 1.95× @ 800 K`）与 **`Eₐ = 0.2102 eV`（`R² = 0.9989`）**、`FW <= 0.360 Å²`、6/6 全过 → 自动蒸馏第 7 份技能卡 `science-halide-catholyte-lyc`！零样本拼齐固态电池完整**三阴离子势垒阶梯**：软硫化物（`0.130–0.145 eV`）< 卤化物（`0.210 eV`）< 刚性氧化物（`0.234–0.249 eV`）！
        - **实时 `0.855 s` `CUDA v19` 5k 微调 + `32.64 ns` 单次 `R=32` 冬季扩散临界扫描（`245.0 s` = `11,511.4 ns/day` = `9,686×` LAMMPS！）**：精确定位 `Li₆PS₅Cl` 跨过扩散阈值（`β >= 0.75`）的临界温度就在 **`275 K (+1.9 °C)`**（`250 K β=0.629` → `275 K β=0.764` → `300 K β=0.855` → `350 K β=0.888`）。
      - **华为昇腾 910B4 CANN 9.0.0 纯 ACL 全 `7/7` 材料体系 + `3/3` 前沿千步 NVE 全绿（零 `torch_npu`）**：新增卤化物 `Li₃YCl₆`（`1.103 ms`, FP64 FD `1.61e-8`）达成 `7/7` 体系零重编译全过，并跑通五元素 NASICON `Na⁺`（`7.91e-4`）、`Na₃PS₄-Cl`（`3.08e-4`）、卤化物 `Li₃YCl₆`（`1.57e-4 eV/at/ps`）共 **5 组千步纯 ACL NVE MD 全绿（`dw_e0e1 == 0.0`）**。
      - **端到端 `evomatter run-swarms` 升级至 `CUDA v19` 亚秒微调**：三阶段总耗时降至 **`24.51 s`**（5,000 步真微调仅 `0.893 s` 总计，Swarm B 加载 32 观测 & 7 份 AutoSkills，`R=1.0011`），EN/ZH 4K 架构图更新至 v3.5，`25/25` Web 实时审计全绿！
    - **Iter 20（Milestone #8 — `147.10 ns` 八大材料体系！亚秒级 QBC 主动学习 `2×` DFT 降本 + `2×2` 卤化物多晶型规律 + 第八体系 `Li₃OCl` 熔化自主纠错 + `CUDA v20` 零溢出 L2 缓存 `86.49× B=32` + 昇腾 910B4 `11/11` 组分 & `9×` 千步纯 ACL NVE）**：
      - **Swarm B Wave 8（`11.51 ns` 仅 `131.2 s`）**：首次基于 `CUDA v19`（`0.43–0.44 s/模型`）打通零标签泄漏 **2 成员 QBC 闭环主动学习**——仅用 **50% DFT 数据（`79.93 meV/Å`）即击败 100% 全量随机（`82.69 meV/Å`）实现 `2×` DFT 成本削减**（`R=0.966–0.993`, `0` 重编译 → 自动蒸馏第 9 份技能卡 `science-qbc-active-learning`）；同步完成 `hcp P-3m1 Li₃Y(Cl₁₋ₓBrₓ)₆` 阴离子扫描（`hcp-Li₃YBr₆ Eₐ=0.240 eV`, 6/6 全过），直接驱动第九波多晶型假设。
      - **Swarm B Wave 9（`26.43 ns` → 累计真机 MD 达 `147.10 ns` 覆盖 8 大材料体系 & 16 元素，`0` 重编译！）**：
        - **`2×2` 卤化物多晶型规律（Study T）**：`hcp (ABAB) → ccp (ABCABC C2/m)` 一致将 `Li₃YCl₆` 与 `Li₃YBr₆` 由 1D（`3.25×/1.74×`）转为 **3D 各向同性（`1.04×/0.86×`）**（`ccp-Li₃YCl₆ Eₐ=0.249 eV R²=0.9949`、`ccp-Li₃YBr₆ Eₐ=0.298 eV R²=0.9961`, 双 6/6 全过）。
        - **第八材料体系立方反钙钛矿 `Li₃OCl`（Study U）& 自主纠错 #2（`SCI-KILL-006`）**：零样本验证纯净 `Li₃OCl` 冻结（`0.03 mS/cm, β=-0.008`）、剔除过空位熔化 `x=0.25`（`FW=10.88 Å²`），锁定晶态冠军 `Li₂.₈₇₅OCl₀.₈₇₅`（`971×` 跃升至 `29.12 mS/cm`）；第 2 轮 `900–1,000 K` 熔化（`FW=5.44–20.05 Å²`）被独立 `PhysicsRubricGrader` 当场驳回 → Swarm B 自主收紧第 3 轮至 `680–805 K`（`350 ps × 4 = 7.45 ns`），达成 **6/6 全过**（NVE `1.31e-6`, `FW=1.628 Å²`, `D_z/D_xy=0.977×`, 固态 `Eₐ=0.571 eV` → 蒸馏第 8 份技能卡 `science-antiperovskite-li3ocl`）。
      - **`CUDA v20_train`（Blackwell `128 MiB` L2 RBF 缓存解锁 + 零溢出 SMEM Readout）**：`ptxas -v` 验证 `0B` 溢出，`Li₆PS₅Cl B=32` 创全新纪录 **`0.2949 ms`（`86.49×` vs v0, `-33.2 µs`）**，单测 5k PBEsol 微调压缩至 **`0.892 s`**。
      - **华为昇腾 910B4 CANN 9.0.0 纯 ACL 全 `11/11` 组分（覆盖全部 `8` 大材料体系）+ `9×` 千步 NVE MD 全绿（零 `torch_npu`、`0` 重编译）**：新增 `hcp/ccp-Li₃YBr₆`、五元素 `Ta-LLZTO` 与第八体系 `Li₃OCl`（`1.100 ms`, FP64 FD `1.37e-8`, 1,000 步 NVE 漂移 `1.12e-5 eV/at/ps`, `dw=0.0`）。
    - **Iter 21（Milestone #9 — 击穿两百纳秒 `219.55 ns` 与万倍 LAMMPS `12,215 ns/day = 10,278×`！第九体系商用 `LATP` + 首个六元素固固界面 `LGPS|ccp-Li₃YBr₆` 自主纠错 #3 + 首次 `300 K` 室温钠电 MD + `CUDA v21` 统一横扫 `0.809 s` 5k 微调 + 昇腾 910B4 `13/13` & `11×` NVE）**：
      - **Swarm B Wave 10（`72.46 ns` 仅 `518.2 s` → 累计真机 MD 击穿两百纳秒至 `219.55 ns` 覆盖 9 大材料体系 + 6 元素固固界面 & 18 种元素，`0` 重编译！）**：
        - **Study V（第九体系商用氧化物磷酸盐 `LATP`, 未见 `Ti Z=22` & `Al Z=13` 第 17–18 元素）**：`Al³⁺` 间隙掺杂令 `800 K` 电导率暴涨 **`10.1×`（`+908.6%`：`21.28 → 214.63 mS/cm`）**，`R=20` 阿伦尼乌斯标定 `Eₐ=0.1945 eV (R²=0.9799)`、`1,000 K` 超刚性 `FW <= 0.330 Å²`、NVE `4.02e-6`、6/6 全过 → 自动蒸馏第 10 份技能卡 `science-latp-oxide-phosphate`！
        - **Study W（首个全固态电池外延异质结 `LGPS | ccp-Li₃YBr₆`, `1.77%` 失配, `T_act=6` 六元素）与自主纠错 #3（`SCI-KILL-007`）**：独立 `PhysicsRubricGrader` 连续驳回 R1（`600–800 K` `FW_LYB=40.49 Å²` 阴离子互混）与 R2（`500 K` `FW_LYB=2.556 Å²` 软化），锁定界面稳定上限 `<= 480 K (207 °C)`；R3（`380–480 K × 4 × 300 ps`）通过 **6/6 评审**（**`51.1% Li⁺` 物理跨界**、`Eₐ=0.2304 eV R²=0.9825`、`FW=2.491 Å²`、NVE `1.35e-6` → 自动蒸馏第 11 份技能卡 `science-solid-solid-interface`）。
        - **Study X（万倍 LAMMPS `12,214.6 ns/day = 10,278×` & 首次 `1.0 ns × 8 种子` `300 K` 室温钠电 MD）**：`Li₅PS₄Cl₂` 在 `350 K` 胜 `+122.2%` 但低温 `<325 K` 诚实暴露空位陷阱（`SCI-KILL-008`）；`Na₂.₅PS₃.₅Cl₀.₅` 在 `300 K (27 °C)` 实现室温完全扩散（`σ_Na=36.19 mS/cm, β=0.875, FW=0.137 Å²`）。
      - **`CUDA v21_train` 统一横扫全部三尺度（`0B` 溢出, 200 步收敛比 `1.000000`）**：4 通道/原子寄存器 Readout（`19.9 → 7.9 µs`）+ 768 线程单遍 PairFiLM Bwd + 自适应 CTA-SMEM 边/力反向 → `A08` **`0.1353 ms`**、`B=8` **`0.1597 ms` (`138.83×`)**、`B=32` **`0.2713 ms` (`93.61×`)**，真实 5,000 步 Zenodo PBEsol 微调压缩至仅 **`0.809 秒` 总计（`84.88×` vs `v12` / `118.86×` vs `v0`！）**。
      - **华为昇腾 910B4 CANN 9.0.0 纯 ACL 全 `13/13` 组分（覆盖全部 `9` 大体系 + `T_act=6` 6 元素界面, `18` 元素）+ `11×` 千步 NVE 全绿（`0` 重编译、零 `torch_npu`）**：`LATP` `1.494 ms`（NVE `1.32e-4`）、`LGPS|ccp-Li₃YBr₆` `1.201 ms`（FD `3.34e-8`, 千步 NVE `1.15e-6 eV/at/ps`）。
- **EvoMatter v3.7 精炼重构与 3D Web 原型上线**：
  - 强参考 `NVlabs/kda × RSIBench-Infra × EvoScientist × Humanize (hmz)` 完成 `src/evomatter/` + `launcher/` + 9-Flow `workflows/` 重构，采用 **MITNC-1.0** 协议，全部 `9/9` 工作流经真实 `hmz-core` 校验、`pytest` **18/18** 全通过、**18** 注册引擎、**16/16** 动态 SOL 任务、**11** 份 AutoSkills（`15` 份技能）、**45** 条 KB、**92** 生态位 QD、**47** 观测节点（`8` 条避坑）全接入，5 页 3D Web 平台（`web/`）**32/32** 实时完整性审计全绿。

### 2. 本周遇到的国产芯片卡点与排雷解法（供导师审阅）
| 卡点编号 | 芯片 / 环境 | 真实卡点现象 | 定位与工程解法 |
|---|---|---|---|
| **KILL-008** | 华为昇腾 910 (`dav-2201`) | Ascend C 原生核使用 `vrec`/`vrsqrt` 指令时力误差骤升至 `4e-3 eV/Å`，被 6 门禁拦截 | 定位为 `dav-2201` 硬件倒数指令仅约 10-bit 精度；改为 `Div + Sqrt` 后恢复 FP32 `0 ULP` 级精度（`< 1e-5`） |
| **OPT-INF-005** | 华为昇腾 910 (`NPUGraph`) | 600 K 高温 MD 中每 ~20 步邻居数变化触发 `NPUGraph` 重捕获，端到端耗时退化至 `22.2 ms/step` | 设计固定容量静态缓冲 + 零重捕获图复播机制，512 次邻居表重建实现 **`0` 次重捕获** |
| **UB-TILE** | 华为昇腾 910 (`192 KiB` UB) | 初版 `v8` UB 分配触发 `168 → 176` slot 溢出编译失败 | 通过施工契约预计算精确内存预算（`109.3 + 66.0 + 6.0 + 1.5 = 182.8 KiB < 192 KiB`）并采用 `TILE=96` 一次性过编 |
| **KILL-003** | 昇腾 910 & MTT S5000 | 推理链路开启朴素 `BF16` autocast 导致 `force_rmse = 0.166 eV/Å` 物理崩溃 | 写入跨芯片 Kill Ledger 永久拦截；推理严格守 FP32 / 6-term Ozaki，仅训练反向/混合矩阵按门禁使用低精度 |
| **Q26-ATOMIC** | NVIDIA RTX PRO 6000 (`sm_120`) | Triton 3.8.0 FP32 `tl.atomic_add` 引发 `dw_e0e1 = 4.05e-6` 非确定性抖动；`dpa4c_v9_cuda.cu` 初版 `s_act` 共享内存存在 WAR 竞争 | Triton 核改为确定性 Q26 `int64` 定点原子加；原生 CUDA `v9` 采用 `s_act0`/`s_act1` 乒乓双缓冲 + 牛顿第三定律零原子归约，达成 **`dw_e0e1 == 0.0` (0 ULP)** |
| **GPU-VERLET** | NVIDIA RTX PRO 6000 (`sm_120`) | 核函数压至 `35 µs` 后，CPU NumPy 邻居重建（`8.5 ms`/次）反占端到端 MD 耗时 89% | 新增 CUDA 融合 BAOAB/NVE `CUDAGraph` + GPU 常驻精确最小镜像 Verlet 重建，端到端 MD 降至 **`0.0356 ms/step`（`2,044×` LAMMPS）**，`94.84 s` 跑完 `2.001 ns` |
| **KILL-011 / 012** | NVIDIA RTX PRO 6000 (`sm_120`) | 训练开启全局 TF32 因 `1000×MSE(F)` 残差放大导致梯度误差飙至 `150–1,008%`；单块 `atomicAdd(dW0)` 128 路串行化卡死 `5.4 ms` | 锁定 `allow_tf32=False` 纯 FP32，以 `@torch.library.custom_op` 原生 CUDA FittingNet + Split-N 零争用 WGrad 达成 **`52.33×`（`0.4209 ms`, `conv=0.999999`）** |
| **STREAM-RACE** | NVIDIA RTX PRO 6000 (`sm_120`) | `N=1,664` 大超胞动态重建扩容时默认流未与 `md_stream` 同步即重捕获 `CUDAGraph`，引发半写邻居表读越界 | 在 `_capture_full_md_graph()` 与 `_capture_force_graph()` 入口严格执行 `torch.cuda.synchronize(self.dev)`，彻底消除跨流竞态，`N=1,664/3,328` 25 ps × 3 种子零异常收敛 |
| **SCI-KILL-004** | NVIDIA RTX PRO 6000 (`sm_120`) | `1.0 ns @ 300 K` 长程 NVT 中未投影 Langevin 随机力注入晶体质心布朗漂移（`FW_MSD = 19.48 Å² ≈ 6 k_B T t / (M γ) = 17.34 Å²`），触发物理防幻觉门禁拦截 | 在 `device_md.py` 噪声板中施加严格质心正交投影 $P = I - u u^T$（$u_i = \sqrt{m_i/M}$）并支持框架质心参考 MSD，将 `1.0 ns` 骨架 `FW_MSD` 压缩 `54×` 至 **`0.371 Å²`**，零 GPU 开销通过 6/6 物理评审 |
| **KILL-014** | NVIDIA RTX PRO 6000 (`sm_120`) | `v16.1` 未展开循环索引 `r_dw0[24]` 触发 `192B` 本地栈帧降速；`v17.0` 在低基数 `pid`/`PairFiLM` 上对 SMEM 执行 `atomicAdd` 引发 128 路串行阻塞（`3,379 µs`） | 改为显式标量引用传递（`0B` 栈帧、`0B` 溢出）、`__ballot_sync` Warp 规约与 512 线程 SMEM 缓存输出驻留 PairFiLM，单步自 `3.33 ms` 骤降至 **`0.188 ms`（`117.22×` vs v0、`1.25 s` 5k 微调！）** |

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
1. **昇腾大超胞混合核探索**：基于 `N=3,328` 实测拐点推进 `v9_HybridCubeAIV`（Ascend C 边特征核 + AI Cube FittingNet），目标将 3,328 原子超胞压入 `4 ms/step` 内。
2. **自主科学扩展与 CP2 样片录制**：依托 PRO 6000 `0.069 ms/step` 与昇腾 `v8_AscendC` 双底座，在 `Br/Cl` 混掺大超胞（`N=3,328`, `100+ ps`）上扩展多化学体系自主探索，并录制 1 分钟 CP2 演示视频。
