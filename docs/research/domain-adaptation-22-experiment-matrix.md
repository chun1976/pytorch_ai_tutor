# #22 实验矩阵与执行门禁（协议澄清稿）

> 状态：**FROZEN（2026-12-21 冻结）——未实现、未跑 GPU（冻结后进入实现与测试审查）。**  
> 先冻结协议，再实现，再申请 GPU 运行；不修改 #21b/#21c/#21d 的历史结果与阈值。

## 1. 阶段矩阵

| 阶段 | 内容 | 配置 / Seeds | 目的 | Gate / 产物 |
|---|---|---|---|---|
| **P0** | 已有 checkpoint / dev 曲线 Pareto 分析 | 三档 #21b/c/d 归档数据 | 排除已有更优 checkpoint | **已完成**（`domain-pareto-analysis.md`）：39 checkpoints 仅最终 step1000；45/45 dev 曲线单调不增 |
| **P1** | 冻结基座 + 领域 LoRA（固定主配置） | r=4, α=8, dropout=0.1；W_q/W_k/W_v；seed **42**（单 seed 机制验证） | 验证参数冻结、梯度隔离、Adapter ON/OFF、数据/基座/教师 SHA | 必须通过 integrity + manipulation；失败停止 `manipulation_failed`；不用于最终 H2 结论 |
| **P2** | Adapter Rank / Alpha 容量控制 | 仅在 P1 通过后；固定 scale α/r=2；`(r,α) ∈ {(2,4), (8,16)}`；W_q/W_k/W_v；seed 42（诊断） | 验证容量对 Interference/Benefit/Retention 的影响 | 仅诊断，**不改变主配置**、不参与主 verdict；失败/异常照实记录 |
| **P3** | 主配置完整复验 | 主配置 r=4/α=8/dropout=0.1；W_q/W_k/W_v；seeds **42,43,44** | 产出主结果 | 必须通过 P1 同项检查；完整日志/checkpoints/原始 blocks |
| **P4** | Benefit / Retention 双指标验收与归档 | 3 seeds 汇总 | 判断是否突破 #21 权衡 | 按 metrics 规则输出 verdict + 完整可验证数据包；`confirmed` 仅当 Benefit 且 Retention 同时通过 |

## 2. 配置冻结表（P1/P3 主配置）

| 项 | 固定值 |
|---|---|
| Base | #21b `general_base/seed{42,43,44}.pt`（SHA256 见 data contract） |
| Teacher | #21b `teacher/seed42_best.pt`（SHA256 见 data contract） |
| Data | #21 同一 IMDb/WikiText/共享 tokenizer（8 个 SHA256 必须匹配） |
| Adaptation | LoRA only，基座全冻结 |
| Target Modules | 每层 `W_q`, `W_k`, `W_v`（不注入 W_o/FFN） |
| LoRA | rank 4, alpha 8 (scale 2), dropout 0.1, A Kaiming / B 零初始化 |
| Loss | `0.5*CE + 0.5*T²*token_mean_KL(student/T || teacher/T)`, T=2 |
| Optimizer | AdamW on LoRA params only, lr 3e-4, weight_decay 0.01, clip 1.0 |
| Steps / Batch / Seq | 1000 / 8 / 128 |
| Seeds | 42, 43, 44（P1/P2 单 seed42 仅诊断） |
| Eval | domain test 3121 块、general test 3136 块；ON/OFF；配对 bootstrap 2000 seed42 |
| Baseline | #21b 归档 blocks：domain_base/domain_kd/general_base（只读） |

## 3. 执行门禁（必须按顺序）

1. **协议澄清**：四份协议文档确认（本阶段，未实现）；
2. **预注册冻结**：确认后把本文件与 prereg 状态从 DRAFT 改为 FROZEN，并提交；
3. **实现审查**：检查
   - 基座参数全部 `requires_grad=False`，只有 LoRA 参数可训练；
   - 优化器只接收 LoRA 参数；非 LoRA 参数梯度为空/0；
   - Adapter ON/OFF 开关不改变基座权重；OFF 输出与基座一致；
   - base/teacher/data SHA 校验；旧 #21b/c/d 文件只读；
   - checkpoint 保存、原始 per-block 数组保存、provenance/manifest、验证脚本与测试；
4. **实验授权**：预注册冻结 + 实现审查通过后才允许启动 GPU；
5. **结果归档**：P1→P2→P3→P4 按 gate 执行；三个 seeds 完整复验；生成可验证数据包；
   任何失败（`integrity_failed`/`manipulation_failed`/`partial`/`not_confirmed`/`refuted`）
   都按实归档，不修改阈值、不追加 seeds。

## 4. 预算与平台

- Kaggle 单卡 T4、单内核；不重新训练教师（使用固定 #21b 教师 checkpoint）；
- 预计 P1+P2+P3 的 LoRA 训练成本远低于 #21b 全参 12 学生 + 教师训练；具体耗时以实际运行
  记录为准，设置训练预算 ≤30 分钟；若超出记录失败原因；
- 不启动新 GPU 直到执行门禁 4 授权。

## 5. 产出清单（实现/运行阶段才创建）

- 预注册与协议：本文件、`domain-adaptation-22-preregistration.md`、
  `domain-adaptation-22-metrics.md`、`domain-adaptation-22-data-contract.md`；
- 未来代码（未开始）：`step29/domain_adapt22.py`、`step29/domain_adapt22_kernel.py`、
  `step29/verify_domain_adaptation22.py`、`tests/test_step29_domain_adapt22.py`；
- 未来结果（未开始）：`step29/results/domain_adapt22.json`、
  `domain_adapt22_blocks.npz`、`domain_adapt22_provenance.json`、
  `domain_adapt22_manifest.json`、`domain_adapt22_teacher.json`（或引用 #21b teacher SHA）、
  adapter checkpoints（Kaggle 输出，不提交 git）。
