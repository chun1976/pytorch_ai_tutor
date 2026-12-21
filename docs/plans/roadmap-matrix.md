# 36 步决策矩阵（2026-12）

判定口径：**章节** = 有独立章节目录；**并入** = 写进现有章节；**选修** = 不承诺；**不设章节** = 用度量或基础设施覆盖。

| Step | 主题 | 判定 | 落点 | 状态 |
|---|---|---|---|---|
| 01 | 最简 MLP | 章节 | step01 | ✅ |
| 02 | 模块化框架 | 章节 | step02 | ✅ |
| 03 | ViT | 章节 | step03 | ✅ |
| 04 | transforms | 章节 | step04 | ✅ |
| 05 | 归一化/优化 | 章节 | step05 | ✅ |
| 06 | PyTorch 机制 | 章节 | step06 | ✅ |
| 07 | DDP | 章节 | step07 | ✅（CPU 双进程） |
| 08 | AMP/ZeRO/FSDP | 章节 | step08 | ✅ |
| 09 | 数据工程 | 章节 | step09 | ✅ |
| 10 | Scaling Laws | 章节 | step10 | ✅ |
| 11 | SFT/LoRA | 章节 | step11 | ✅ |
| 12 | 偏好对齐 | 章节 | step13 | ✅ |
| 13 | MoE | 章节 | step18 | ✅ |
| 14 | 多模态 | 章节 | step20 | ✅ |
| 15 | 持续预训练/领域自适应 | 并入 | step12/domain_adapt.py | ✅ 已测（差异增益 +13.3pp） |
| 16 | 实验复现 | 章节 | docs/research | ✅ |
| 17 | 知识蒸馏 | 并入 | step29/distill.py | ✅ 已测（v2 有效教师门槛 + 3 seeds confirmed；原/v1 负结果留档） |
| 18 | 量化 | 章节 | step15 | ✅ |
| 19 | 推理服务 | 章节 | step17 | ✅ |
| 20 | 评估/A-B | 章节 | step16 | ✅ |
| 21 | 小模型专项 | 并入 | step19 + step29/domain_distill.py | ✅ 长度外推已验；领域蒸馏 confirmed（H1/H2，2026-12-20）；#21b Replay 20% partial（gap −62.8%，保留 36.4%）；#21c Replay 10% not_confirmed（gap −42.2%，保留 74.3%）；#21d Late-Replay partial（gap −58.8%，保留 72.9%） |
| 22 | 路由/级联 | 并入 | step28 | ✅ 已实现（40 题） |
| 23 | 在线学习 | 并入 | step27/online_update.py | ✅ 反馈→门禁→promote/reject→rollback（2026-12-19，非参数化对象；见 online-learning.md） |
| 24 | 产品化闭环 | 章节 | step23 | ✅ |
| 25 | 工具协议 | 章节 | step25 | ✅ |
| 26 | 边缘部署 | 选修 | `docs/guides/edge-deploy.md` | 📄 文档（不设章节） |
| 27 | RAG | 章节 | step21 | ✅ |
| 28 | MLOps | 选修 | `docs/guides/mlops.md` | 📄 文档（不设章节） |
| 29 | 成本优化 | 不设章节 | step17/23 指标 | ✅ 用度量 |
| 30 | 行业定制 | 并入 | step21 + step29 | 🟡 案例未做 |
| 31 | Agentic 小模型 | 并入 | step25–28 | ✅ 已实现 |
| 32 | 持续改进闭环 | 并入 | step27 | ✅ RQ-03b 已确认 |
| 33 | 实验设计 | 章节 | docs/research | ✅ |
| 34 | 长上下文 | 章节 | step19 | ✅ |
| 35 | 安全 | 不设章节 | docs/guides/security-baseline.md | ✅ 拆入基础设施 |
| 36 | 知识对象 | 章节 | step27 | ✅ |

**统计**：章节 24、并入 8、选修 2、不设章节 2（合计 36）。

## 已完成的两项补规划及结果

| 项 | 落点 | 结果 |
|---|---|---|
| 领域续训（原 Step 15） | `step12/domain_adapt.py` | 差异增益 +13.3pp（领域臂 vs 通用臂）；基座欠训，两类都提升 |
| 蒸馏（原 Step 17） | `step29/distill.py` | v2 **confirmed**：WikiText-103 三方切分 + 有效教师门槛通过（dev PPL 5.15 vs 7.20），test PPL 蒸馏 6.782 vs 基线 7.192，ΔCE −0.0588 CI [−0.0601,−0.0573]（3 seeds 全 <0）；原/v1 负结果留档 |
| 领域蒸馏（#21） | `step29/domain_distill.py` | **confirmed**：IMDb 有效教师门槛通过；H1 ΔCE −0.0681 CI [−0.0694,−0.0668]，H2 ΔCE −0.4634 CI [−0.4697,−0.4572]；通用 test 回归 +0.4013（诊断） |
| 领域蒸馏 Replay（#21b） | `step29/domain_replay.py` | **partial**（预注册）：通用 gap 缩小 62.8%（benefit passed），领域仅保留 36.4% H1（retention failed）；完整可验证数据包见 `distillation-verifiable-data.md` |
| 领域蒸馏 Replay 10%（#21c） | `step29/domain_replay10.py` | **not_confirmed**：gap 缩小 42.2%（<50%），领域保留 74.3%（<80%）；10%/20% 均未同时过阈值；完整可验证数据包见 `distillation-verifiable-data.md` |
| 领域蒸馏 Late-Replay（#21d） | `step29/domain_replay_late.py` | **partial**：gap 缩小 58.8%（≥50%），领域保留 72.9%（<80%）；三档均未同时过阈值；完整可验证数据包见 `distillation-verifiable-data.md` |

> Replay 线已收口（2026-12-21）：三档均未同时满足 benefit≥50% 与 retention≥80%，不再跑 GPU；总结见 `docs/research/domain-replay-tradeoff.md`。
> P0 已有 checkpoint/曲线 Pareto 分析已完成（2026-12-21）：未发现更优已有 checkpoint；见 `docs/research/domain-pareto-analysis.md`。
> #22 参数隔离领域适配（新机制实验）：协议 FROZEN + Gate 3/4 完成（2026-12-21，T4，kernel v2/commit `703e048`）；顶层 verdict **partial**（Benefit 58.3% 通过；Retention Δ +0.3266 失败；Interference_general +0.1673 positive_interference）；完整可验证数据包见 `step29/results/domain_adapt22*` 与 `docs/research/domain-adaptation-22-results.md`；不追加 seeds/调参，后续需新预注册。

其余“并入”项（22/31/32）的规格已在 `steps-25-29-plan.md`；#21 领域蒸馏已由 `step29/domain_distill.py` 补齐（2026-12-20），#23 在线学习已由 `step27/online_update.py` 补齐（2026-12-19）。选修（26/28）与不设章节（29/35）不再补规划。
