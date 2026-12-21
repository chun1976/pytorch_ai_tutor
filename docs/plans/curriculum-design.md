# 课程设计：理论 → 课程 → 实验

> 本文是设计层文档，不写实现细节。原则：**先定理论模块，再定章节，最后定实验**；
> 任何章节必须有理论锚点，任何实验必须有判据。

## 0. 设计原则

1. **可执行**：每章有入口命令，`make smoke` 可复跑；
2. **可验证**：每个结论有对照、有 95% CI、允许 `inconclusive`；
3. **可量化**：指标写成 JSON，失败边界写进文档；
4. **必要性优先**：不为了凑编号开章节（见 `roadmap-matrix.md`）；
5. **环境上限**：单卡 T4 16GB / 双卡上限，超出部分标"参考目标"。

## 1. 理论地图（M1–M10）

每块理论都回答三件事：**核心概念 → 哪个章节承载 → 用哪个实验验收**。

| 模块 | 核心概念 | 教材/课程来源 | 章节 | 对应实验 | 验收问题 |
|---|---|---|---|---|---|
| M1 线性代数与数值 | 向量/矩阵、SVD、秩、数值稳定 | MIT 18.06、18.065 | 01/11/15 | 量化误差、LoRA 秩 | 低秩近似误差随 r 如何变化？ |
| M2 微积分与自动微分 | 链式法则、雅可比、有限差分 | Goodfellow 第 6 章、CS231n | 06 | 梯度校验 | 差分步长与误差的 U 形关系？ |
| M3 概率与统计 | 分布、MLE、bootstrap、CI | Efron & Tibshirani、CS229 | 16 | CI 覆盖率 | 小样本下 95% CI 是否覆盖真值？ |
| M4 信息论 | 熵、交叉熵、KL、PPL/BPC | Jurafsky & Martin、Goodfellow 第 3 章 | 12/13/16 | 温度-熵、PPL↔BPC | PPL 跨分词器何时不可比？ |
| M5 优化 | 凸性、SGD/动量/Adam、约束 | Boyd、CS231n | 05/06/14 | 优化器轨迹、GAE | 三种更新在峡谷地形上的差异？ |
| M6 表示学习 | 嵌入、对比损失、低秩 | CLIP/InfoNCE 论文、CS231n | 11/20/21 | 温度梯度、InfoNCE | τ 如何改变负样本权重？ |
| M7 序列与注意力 | softmax、位置编码、复杂度 | Attention/ViT/RoPE 论文、CS224N | 03/12/17/19 | 1/√d 熵、KV 代价、RoPE 波长 | 不缩放时熵为何随维度崩塌？ |
| M8 缩放与泛化 | 幂律、compute-optimal、拟合偏差 | Kaplan、Chinchilla | 10 | 拟合偏差 | 忽略 L∞ 时外推偏差方向？ |
| M9 强化学习与对齐 | MDP、策略梯度、偏好模型 | Sutton & Barto、DPO/GAE 论文 | 13/14/22 | BT/DPO、GAE、折扣 | λ 如何改变偏差-方差？ |
| M10 记忆、知识与实验设计 | 检索、冲突消解、遗忘、预注册 | 记忆评测论文、研究协议 | 22/25–27 | RQ-01/02/03 | 组织记忆是否提升跨会话准确率？ |

## 2. 课程结构（三轨）

| 轨道 | 章节 | 理论锚点 | 实验产物 | 验收 |
|---|---|---|---|---|
| 基础 | 01–09 | M1/M2/M5/M7 | 训练曲线、梯度校验、DDP 加速比 | `make smoke` 通过 |
| 大模型 | 10–23 | M3/M4/M7/M8/M9 | 缩放律拟合、DPO margin、PTQ PPL、服务 p95 | T4 回填 12/13 通过 |
| Agent 与知识 | 25–27（28/29 设计中） | M10 | 工具合规率、记忆 A/B、知识对象迁移 | RQ 判据 |

每章必须交付三件套：**可运行命令 + 指标 JSON + 失败边界**。缺一项即未完成。

## 3. 实验设计目录

### 已完成（有判据与结果）

| ID | 问题 | 设计 | 指标 | 结果 |
|---|---|---|---|---|
| RQ-01 | 结构化记忆是否更好 | 10 题 A/B，检索对齐 | 准确率 + CI | inconclusive（+0.30，CI 触 0） |
| RQ-01b | 同上，独立 30 题 | 12 更新/12 稳定/4 过期/2 冲突 | 同上 | **confirmed**（+0.233，CI [0.10,0.40]） |
| RQ-02 | 向量 vs 词法 | 12 语料 × 16 查询 | hit@3 + CI | inconclusive |
| RQ-02b | 换 bge-m3 | 同上，只换嵌入器 | 同上 | **confirmed**（1.00 vs 0.688） |
| RQ-03 | 知识对象复用 | 深链/浅链，预算 2 vs 4 | 成功率、调用数 | confirmed（机制，非能力） |
| RQ-03b | 噪声轨迹归纳 | 30 条、30% 噪声、OOD 参数 | 模板一致率、OOD 成功率 | **confirmed**（单骨架） |
| parity | CPU/GPU 数值差 | 同权重同输入 | max\|Δlogit\|、top-1 | fp32 3.7e-06 |

### 实验清单（状态：E1 通过、E2 通过（v2 有效教师门槛 + 3 seed）、E3 通过、E4 完成、E5 通过）

| ID | 问题 | 对照 | 指标 | 预算 | 停止条件 |
|---|---|---|---|---|---|
| E1 领域续训 | 换领域继续训是否有效 | 领域臂 vs 通用臂 | 领域 PPL、通用 PPL | CPU 1 分钟 | ✅ 差异增益 +13.3pp（基座欠训，两类都提升） |
| E2 蒸馏 | 学生能否接近教师 | 同参数量 from-scratch | PPL、参数量、吞吐、CI | CPU 1 分钟 | ✅ v2（2026-12-18，T4）：WikiText-103 三方切分 + 有效教师门槛（dev ΔCE −0.3345 CI 全 <0）+ 3 seeds：test PPL 6.782 vs 7.192，ΔCE −0.0588 CI [−0.0601,−0.0573] → confirmed；原/v1 负结果留档 |
| E3 工具可靠性 | schema 校验的价值 | 无校验对照 | 完成率、internal 错误数 | CPU 1 分钟 | ✅ 50 题：1.00（CI 0.929–1.00）vs 0.72（CI 0.583–0.825）；internal 0 vs 9 |
| E4 多 Agent 路由 | 路由是否优于单 Agent | 单 Agent 基线 | 完成率、每任务成本、p95 | API ≤200 次 | ✅ 已完成（40 题，成本 3.00→1.75） |
| E5 记忆扩展 | 多作用域下是否仍成立 | RQ-01b 设计（scoped / unscoped / flat） | 准确率、冲突修复率 | CPU | ✅ 30 题固定：scoped 0.867 vs unscoped 0.467 vs flat 0.067；冲突 2/2（合成语料） |

## 4. Step 28/29 实现状态（均已实现）

### Step 28 多 Agent 编排（✅ 已实现，`step28/`）

- 协议：A2A 子集（AgentCard、任务状态 submitted/working/completed/failed/canceled、取消）；
- 路由：planner（强模型）→ executor（小模型/工具），预算（token/调用/墙钟）；
- 指标：升级率、每任务成本、p95、故障分类；
- 对照：单 Agent 完成同样任务；
- 验收：完成率不降且成本可解释；否则记录负结果。

### Step 29 Capstone II（✅ 已实现，`step29/`）

- 链路：数据 → T4 小模型（SFT/蒸馏）→ 服务 → Agent（工具 25 + 记忆 26 + 技能 27）→ 评测 → 报告；
- 四项验收：完成率提升（CI 下界 >0）、成本/延迟不劣化 >20%、一进一拒（技能入库/拒绝）、回滚演练；
- 与 Step 23 的区别：23 证明"链路能跑"，29 证明"系统会变好且可回滚"。

## 5. 与 36 项能力的关系

36 项能力的判定与落点见 `roadmap-matrix.md`（24 章节 / 8 并入 / 2 选修 / 2 不设章节），
本文只负责"理论—课程—实验"的对应关系，不重复编号解释。

## 6. 下一步顺序

1. E1 已测（差异 +13.3pp，基座欠训）；E2 v2 已 confirmed（有效教师门槛 + 3 seeds，T4）；原/v1 负结果保留；
2. Step 23 三档（tiny/cloud_smoke/cloud 全量）与 Step 29 GPU 均已实测；E3/E5 已完成；
3. Step 01/02/07 教程已补齐；Step 17 ONNX/TensorRT 评估结论为不设章节（`docs/guides/edge-deploy.md`）。
4. E2 复测 v2 已完成（2026-12-18）：见 `docs/research/E2-retest-2.md`；后续扩展需新预注册。
5. #23 在线学习已完成（2026-12-19，`step27/online_update.py`）；#21 领域蒸馏已完成（2026-12-20，`step29/domain_distill.py`，H1/H2 confirmed，通用集回归留档）；路线图并入项按 `roadmap-matrix.md` 全部补齐。
6. #21b Replay 复测（2026-12-20）为 `partial`：通用回归缩小 62.8%，领域 H1 仅保留 36.4%；完整可验证数据包见 `docs/research/distillation-verifiable-data.md`；如需更小 replay 比例应另立新预注册。
7. #21c Replay 10%（2026-12-21）为 `not_confirmed`：gap 缩小 42.2%、领域保留 74.3%，两项阈值均未过；10%/20% 两档均未同时满足 benefit+retention，继续需新预注册（如 15%/课程式 replay）。
8. #21d Late-Replay 课程（2026-12-21）为 `partial`：benefit 通过（gap 缩小 58.8%），retention 72.9% 未达 80%；uniform20/uniform10/late10 三档均未同时满足两阈值，继续需新预注册（如不同 replay 损失/配比或参数隔离）。
9. #21 Replay 系列已收口（2026-12-21）：三档（uniform20/uniform10/late10）均未同时满足两阈值，停止该线；总结见 `docs/research/domain-replay-tradeoff.md`。
10. P0 已有 checkpoint/曲线 Pareto 检查已完成（2026-12-21）：未发现已有更优 checkpoint，见 `docs/research/domain-pareto-analysis.md`；#22（参数隔离领域适配）T4 结果 **partial**（Benefit 58.3% 通过，Retention 失败，positive interference），见 `docs/research/domain-adaptation-22-results.md`；不追加 seeds/调参。
