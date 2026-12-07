# 研究日志（负结果优先）

格式：RQ → 结果 → 状态。只记有数字的结论；推测不记。

| 日期 | 主题 | 结果（数字） | 状态 |
|---|---|---|---|
| 2026-12 | Step 19：PI 位置插值在窗内 | 2k/4k 检索率低于 raw，最多 −25pp | refuted（在该设定下） |
| 2026-12 | Step 21：本地学习式 rerank | recall@5 +0.3pp，CI 跨 0 | inconclusive |
| 2026-12 | Step 21：预训练 rerank API | +4.33pp recall@5，CI [1.0, 8.0] | confirmed |
| 2026-12 | Step 22：本地 π 策略 | 无法完成多步工具任务 | refuted |
| 2026-12 | Step 23：同 seed 跨设备 PPL | CPU 48.8 vs T4 56.0，同配置同 seed | 结论：逐位可复现不成立，流程可复现成立 |
| 2026-12 | Step 26：离线 hash embedder 的语义能力 | `dark mode` vs `night theme` 相似度 < 0.3 | refuted（词法替代品不具语义） |
| 2026-12 | Step 25：无 schema 校验对照 | 完成率 1.00 → 0.95，1 个 internal 错误 | confirmed（校验有价值，效应小） |

| 2026-12 | RQ-02 向量 vs 词法（离线 embedder） | hit@3 0.6875 → 0.812，差值 +0.125，CI [0.000, 0.312] | inconclusive |

## 待登记

- RQ-1 结构化记忆 A/B
- RQ-3 知识对象留出增益
- RQ-4 小设备执行预算
- RQ-5 多 Agent 路由
