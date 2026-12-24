# 研究文档总览

> 规则：每个实验先写预注册（判据/停止条件），再实现/运行，结果只填不改判据；负结果与
> 失败（`partial`/`not_confirmed`/`refuted`/`manipulation_failed`/`integrity_failed`）照实保留。

## 协议与日志

| 文档 | 说明 | 状态 |
|---|---|---|
| [research-protocol.md](research-protocol.md) | 预注册、对照、CI、停止条件总则 | 生效 |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | 负结果优先的结论登记 | 持续更新 |
| [device-parity.md](device-parity.md) | CPU/GPU 数值一致性 | 已归档 |

## 已有实验

| 文档 | 主题 | 状态 |
|---|---|---|
| [RQ-01.md](RQ-01.md) / [RQ-01b.md](RQ-01b.md) | 结构化记忆 vs 扁平检索 | RQ-01 inconclusive；RQ-01b confirmed |
| [RQ-02.md](RQ-02.md) / [RQ-02b.md](RQ-02b.md) | 词法 vs 向量 vs 混合检索 | RQ-02 inconclusive；RQ-02b confirmed（换 bge-m3） |
| [RQ-03.md](RQ-03.md) / [RQ-03b.md](RQ-03b.md) | 知识对象复用/噪声轨迹归纳 | confirmed（机制/单骨架） |
| [E5-multiscope.md](E5-multiscope.md) | 多作用域记忆（30 题固定） | confirmed（合成语料） |
| [online-learning.md](online-learning.md) | #23 在线更新门禁/回滚 | confirmed（合成任务+有界表达式空间） |
| [E2-retest.md](E2-retest.md) | E2 v1 蒸馏复测（负结果留档） | refuted（教师操纵检查失败） |
| [E2-retest-2.md](E2-retest-2.md) | E2 v2 有效教师门槛 + 3 seeds | confirmed |
| [domain-distillation.md](domain-distillation.md) | #21 IMDb 领域蒸馏（H1/H2） | confirmed（通用集回归 +0.4013） |
| [domain-distillation-replay.md](domain-distillation-replay.md) | #21b uniform 20% Replay | partial（gap −62.8%，retention 36.4%） |
| [domain-distillation-replay-10.md](domain-distillation-replay-10.md) | #21c uniform 10% Replay | not_confirmed（gap −42.2%，retention 74.3%） |
| [domain-distillation-replay-late.md](domain-distillation-replay-late.md) | #21d Late-Replay 10% total | partial（gap −58.8%，retention 72.9%） |
| [domain-replay-tradeoff.md](domain-replay-tradeoff.md) | Replay 系列收口 trade-off 总结 | 已收口（不再跑 GPU） |
| [domain-pareto-analysis.md](domain-pareto-analysis.md) | P0 已有 checkpoint/dev 曲线 Pareto 分析 | 已完成（未发现更优已有 checkpoint） |
| [p0-intermediate-checkpoint-preregistration.md](p0-intermediate-checkpoint-preregistration.md) | P0-followup：Replay 中间 checkpoint Test Pareto 新预注册 | **FROZEN + Gate 3 通过 + T4 结果 `not_confirmed`** |
| [p0-intermediate-checkpoint-implementation-review.md](p0-intermediate-checkpoint-implementation-review.md) | P0-followup CPU 实现审查：调度/checkpoint/指标/verifier/测试 | Gate 3 通过 + Gate 4 T4 完成 |
| [p0-intermediate-checkpoint-results.md](p0-intermediate-checkpoint-results.md) | P0-followup T4 结果：verdict `not_confirmed`；最终 step1000 两轴最优；90 个原始块 + 45 checkpoints SHA | **not_confirmed（中间 checkpoint 未优于最终 step1000）** |
| [distillation-verifiable-data.md](distillation-verifiable-data.md) | 蒸馏数据可验证程度与完整数据包清单 | 持续更新 |

## #22 参数隔离领域适配（协议 FROZEN + Gate 3/4 完成，结果 partial）

> **状态：FROZEN + Gate 3 CPU 审查通过 + Gate 4 T4 实验完成（2026-12-21）；顶层 verdict `partial`（Benefit 58.3% 通过，Retention 失败，H3 positive interference）。**

| 文档 | 说明 |
|---|---|
| [domain-adaptation-22-preregistration.md](domain-adaptation-22-preregistration.md) | 假设 H1/H2/H3、冻结项、成功/失败判据、停止条件 |
| [domain-adaptation-22-metrics.md](domain-adaptation-22-metrics.md) | Benefit / Retention / Interference 精确定义与 verdict |
| [domain-adaptation-22-experiment-matrix.md](domain-adaptation-22-experiment-matrix.md) | P0–P4 阶段、配置矩阵、执行门禁、预算 |
| [domain-adaptation-22-data-contract.md](domain-adaptation-22-data-contract.md) | 数据/基座/教师 SHA、基线数组、输出契约 |
| [domain-adaptation-22-implementation-review.md](domain-adaptation-22-implementation-review.md) | Gate 3/4 记录：冻结/梯度隔离/ON-OFF/P1–P3 编排/契约字段/严格校验/真实 checkpoint SHA 验证/T4 运行 |
| [domain-adaptation-22-results.md](domain-adaptation-22-results.md) | T4 结果：verdict partial；Benefit/Retention/Interference；P1/P2 诊断；完整数据包与局限 |
