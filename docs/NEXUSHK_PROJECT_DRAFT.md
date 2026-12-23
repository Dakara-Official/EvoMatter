# EvoMatter — Hackbridge × neXus 2027 选手平台 `#/project` CP1 可直接粘贴文本

> 对应页面：[https://app.nexushk.tech/#/project](https://app.nexushk.tech/#/project)  
> 队伍：`RSI AI for Scientific Discovery` ｜ 赛道：`03 AI for Science · 科学智能`  
> 以下所有字段均严格卡齐平台字数限制与四段式模板，可随时修改。

---

## 1. 项目名称（`<= 60` 字，当前 `32` 字）

```text
EvoMatter：面向材料科研与异构算力的双 RSI 智能体蜂群平台
```

---

## 2. 一句话介绍（`<= 80` 字，当前 `72` 字）

```text
双递归自我改进（RSI）蜂群协同进化异构芯片计算引擎与材料科学实验方案，在相同算力预算下实现百倍级分子动力学加速与可复现自主科学发现。
```

---

## 3. 项目说明（`100–6000` 字，当前约 `1,450` 字，严格对齐平台 4 段模板）

```text
1. 解决什么问题：
大原子模型（如 Deep Potential / DPA 系列）正在重塑材料科学研究，但一线科研人员面临两道结构性瓶颈：第一，在国产异构芯片（华为昇腾 910B/910C、摩尔线程 S5000、沐曦 C500）及主流 GPU（NVIDIA A100）上，原始 PyTorch 框架运行模型微调与分子动力学（MD）模拟往往受限于频繁邻居表重建、二阶自动微分图开销和小通道算子访存瓶颈，导致有限算力预算下模拟时长与独立种子数严重不足，低温扩散等科学结论统计误差极大；第二，现有 AI Scientist 多仅调用固定软件栈，既无法自主进化底层计算引擎，也缺乏针对实验统计置信度的闭环追实验机制。

2. 我们的方案：
我们打造 EvoMatter（“Science, evolving itself”）——一个采用「双 RSI（递归自我改进）智能体蜂群」架构的自主材料科研与异构计算平台：
- Swarm A（计算引擎研发蜂群 · 离线持续进化）：面向不同算力底座自主开展 Roofline 瓶颈剖析、算子开发与融合、精度门验证及同卡 ABBA 标定，持续发布经过验证的训推与 MD 加速引擎，并将跨芯片可迁移优化原理与失败教训（Kill Ledger）沉淀进共享知识库。
- Swarm B（科学研究蜂群 · 在线按需自主科研）：面向科研教授与大众两类场景，自主完成文献调研、实验设计、DPA 模型微调、分子动力学模拟、RDF/MSD/扩散系数统计分析与不确定性评估；当检测到低温或单种子统计误差棒未收敛时，自主分配剩余算力预算加长轨迹或追加独立随机种子复验，最终交付可复现科研报告。
- 双蜂群通过统一的「算力预算 × 科学可信度」价值闭环咬合：在相同单卡与时间预算下，Swarm A 进化出的高速引擎让 Swarm B 跑出数倍更长轨迹与更多独立重复实验，把“算力加速”直接转化为“科学结论置信度跃升”。

3. 技术实现：
- 原生 Harness 调度编排器（EvoMatter Swarm Orchestrator）：不重复造大模型轮子，基于事件总线（append-only JSONL）与 Git Worktree 沙箱统一调度 Codex CLI、Claude Code、Antigravity 等原生编程智能体；支持 L1（代码与实验方案）、L2（优化与科研策略）、L3（蜂群拓扑与分工）三层自主改进，同时通过独立不可变 Verifier 锁定数值精度、物理守恒与同卡 4-Leg ABBA 测速门禁，防止通过放松验收标准制造虚假进化。
- 统一 118 元素 DPA4C 引擎底座：已验证 DPA4C 预训练权重原生覆盖全周期表 118 种元素（含固态锂电池关键元素 Li/P/S/Cl/Sn 与金属合金 Ag/Pd），一套优化计算引擎可同时支撑“专业场景（液态银钯合金组成响应）”与“大众体验场景（低温下固态锂电池 Li₆PS₅Cl 锂离子扩散）”，并可量化评估微调后的加速比保持率 R。
- Apple 简约风格 5 页交互平台：包含自然语言入口 Home、科研工作台 Research、蜂群指挥中心 Swarm、三维原子对比实验室 Laboratory 与计算引擎进化中心 Evolution，支持 Live 实时运行、Time Machine 历史进化回放与任意版本 10 秒同卡实机 Compare 复测。

4. 目前进展与下一步：
- 已完成进展（均为 11 月 29 日启动会后的真实原创实测成果）：
  (1) 历史知识库 v0 与回放底座就绪：完成 MTT S5000 平台 DPA4C 端到端优化全流程（官方云端验证从 1× 进化至 141.49×，其中训练 612.12×、推理 32.71×、应用评测 95.30），已将 19 代演进轨迹与 29 条硬件避坑铁律提炼为结构化知识库 `knowledge/s5000_kb_v0.json` 与回放日志 `evidence/replay_s5000.json`。
  (2) 异构硬件实机打通：已在华为昇腾 Ascend 910 实机跑通 DPA4C 单点推理（误差 1.79×10⁻⁷ eV/原子）、三体系微调、`.pt2` 导出、80,000 步银钯合金 MD（25% vs 50% Ag 真实轨迹）及 Triton-Ascend + msprof 剖析；已验证 NVIDIA A100-SXM4-40GB（CUDA 13.0）实机算力与 118 元素预训练权重对 Li/P/S/Cl 的原生支持；完成 EvoMatter Orchestrator MVP、不可变 Verifier 与 Li₆PS₅Cl 科学分析流水线骨架。
- 下一步计划（冲刺 CP2 与半决赛）：
  (1) 完成 Li₆PS₅Cl（Zenodo 18902499）DPA4C 零样本 vs 微调实测与 250K/300K/600K 锂离子扩散多温度 MD + Swarm B 自主补实验闭环；
  (2) 在 NVIDIA A100 与华为昇腾 910B/910C 上完成 Swarm A 三臂 RSI 消融实验（冷启动 vs 跨芯片知识迁移 vs L3 蜂群元进化）及微调加速比保持率 R 实测；
  (3) 落地 5 页 Apple 风格可视化 Web 平台并录制 1 分钟（CP2）及 2–3 分钟（CP3）端到端实机演示视频。
```

---

## 4. 第 1 周进度记录（`<= 500` 字，当前约 `245` 字）

```text
本周完成 EvoMatter 双 RSI 蜂群项目正式立项与三大底层排雷：
1. 架构与知识库落地：建好 evomatter/ 工程仓库、Orchestrator MVP（事件总线 + 原生 Harness 适配 + 不可变 Verifier），并把我们 S5000 端到端 141.49× 真实优化历程提炼为结构化知识库 s5000_kb_v0.json 与回放数据。
2. 跨体系模型兼容性实测通过：验证 DPA4C 118 元素预训练权重原生覆盖固态锂电池元素 Li/P/S/Cl/Sn，确认一套引擎可同时覆盖 AgPd 合金与 Li₆PS₅Cl 锂电池双场景。
3. 异构算力就绪：已实机打通 NVIDIA A100-SXM4-40GB 与华为昇腾 Ascend 910 节点。
下周推进 Li₆PS₅Cl 微调与低温扩散 MD 实验，并启动 A100/昇腾上的三臂 RSI 消融实测。
```

---

## 5. `#/project` 推荐上传图片 / PDF（最多 6 个，单文件 ≤ 10 MB）

1. [EvoMatter-16x9.png](file:///c:/Users/dakara/Desktop/neXus-2027/EvoMatter-16x9.png)（1.2 MB — 双 RSI 蜂群全局架构 4K 图）
2. [EvoMatter-路线图.png](file:///c:/Users/dakara/Desktop/neXus-2027/EvoMatter-路线图.png)（0.88 MB — 项目总体路线图）
3. [EvoMatter-全局参赛规划.pdf](file:///c:/Users/dakara/Desktop/neXus-2027/EvoMatter-全局参赛规划.pdf)（1.06 MB — 6 页完整项目规划书，CP2/CP3 阶段再更新为含 141.49× + A100/910B 实测版）

---

## 6. 平台 CP1 秒过操作步骤（约 2 分钟）

1. 在 GitHub 新建一个 **Public** 仓库（例如 `EvoMatter`）。
2. 在本地 `C:\Users\dakara\Desktop\neXus-2027\evomatter` 执行：
   ```powershell
   git remote add origin https://github.com/<你的用户名>/EvoMatter.git
   git push -u origin main
   ```
3. 打开 [https://app.nexushk.tech/#/project](https://app.nexushk.tech/#/project)：
   - 粘贴上面的 `项目名称`、`一句话介绍`、`项目说明` 并点击 **保存作品信息**；
   - 填入你的 GitHub Public 仓库地址并点 **一键连接**（平台会自动检测 11 月 29 日后的提交记录并**自动通过检查点 1**！）；
   - 上传 `EvoMatter-16x9.png`、粘贴首周进度，并提醒另外 2 位队友去 `#/credits` 登记 **OpenI 启智用户名**。
