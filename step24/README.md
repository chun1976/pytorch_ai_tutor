# Step 24（可选）：知识蒸馏

> **状态**：可选索引（不提供独立代码；蒸馏实现与实测结果已并入 `step29` 的 E2 实验）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 24
> **依赖**：Step 12 的 base/tiny 模型 + Step 15 的压缩视角
> **运行设备**：云端 GPU（≥8GB）
> **目标**：用大模型（teacher）指导小模型（student），在体积/速度与质量之间取平衡。
> 本文档保留为知识蒸馏主题索引与原始设计说明；不要在本目录实现第二套代码。

---

## 1. 为什么放在最后

蒸馏与量化都是「部署优化」，但方向不同：

| 方法 | 做法 | 代价 |
|------|------|------|
| 量化 | 降低单个权重的位宽 | 精度损失 |
| 蒸馏 | 让小模型模仿大模型的输出分布 | 需要 teacher 前向 |

二者可以叠加：先蒸馏得到小模型，再量化。

---

## 2. 学习目标

1. 理解 KD loss：`KL(teacher || student) * T² + CE`
2. 理解温度 T 对软标签的影响
3. 比较「蒸馏 vs 从零训练 vs 量化」
4. 评估体积、速度、PPL/任务指标

---

## 3. 交付物

```
step24/
├── kd_loss.py         # KL + CE + 温度缩放
├── train_distill.py   # teacher/student 训练
├── compare.py         # 蒸馏 vs 从零 vs 量化对比
├── requirements.txt
├── step-24-distillation.md
└── tests/test_step24_distill.py
```

---

## 4. 实现要点

1. **Teacher**：Step 12 的 `base`（冻结，eval）。
2. **Student**：Step 12 的 `tiny`（随机初始化或从预训练初始化）。
3. **Loss**：`alpha * KL(p_teacher^T || p_student^T) * T² + (1-alpha) * CE`。
4. **温度**：T ∈ {1, 2, 4} 消融；报告 PPL 与生成样例。
5. **对比**：同参数量的「从零训练」作为 baseline。
6. **部署**：可叠加 Step 15 的 int8/NF4，报告最终体积。

---

## 5. 计划运行方式

```bash
cd step24
python train_distill.py --teacher ../step12/checkpoints/best.pt \
  --student-config tiny --temperature 2.0 --device cuda --max-steps 500
python compare.py --out results/distill_compare.json
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| 质量 | 同参数量下，蒸馏 PPL ≤ 从零训练 |
| 体积 | student 显著小于 teacher |
| 速度 | student tokens/s 高于 teacher |
| 温度消融 | 至少 3 个 T 的结果 |
| 可复现 | 固定 seed 与 teacher checkpoint |

---

## 7. 测试计划

- KD loss 在 teacher==student 时等于 CE
- 温度 T=1 时退化为标准 KL
- 梯度只流向 student
- 对比脚本对缺失结果容错

---

## 8. 风险与局限

- teacher 与 student 必须同 tokenizer；跨 tokenizer 蒸馏需要额外对齐
- 小模型容量有限，蒸馏收益可能不明显
- 云端训练需 teacher 前向，显存占用高于普通训练

---

## 9. 验收与实现位置

本目录是可选索引章节，不单独提供 `kd_loss.py` / `train_distill.py` / `tests/test_step24_distill.py`；
蒸馏实现与实测验收统一在 `step29/`（E2 实验）：

- 代码：`step29/distill.py`、`step29/e2_retest_v2.py`、`step29/e2_retest_v2.py` 相关测试（`tests/test_step29_v2.py`）
- 结果：`docs/research/E2-retest-2.md`、`docs/research/RESEARCH_LOG.md`
- 结论：E2 v2 **confirmed**（WikiText-103 三方切分 + 有效教师门槛 + 3 seeds，test ΔCE −0.0588 CI [−0.0601,−0.0573]）

---

## 实测状态（2026-12-17）

蒸馏实现在 `step29/distill.py`。历史与最新结果：

- 原始 E2（CPU，重复小语料，旧实现 bug）与 v1 复测（重复语料导致教师不更强）均为负结果；
- **E2 复测 v2（2026-12-18，WikiText-103 不重复三方切分 + 有效教师门槛 + 3 seeds）**：
  教师 test PPL 5.129（gate 通过），蒸馏 **6.782** vs 基线 **7.192**，CE 差 **−0.0588**
  （95% CI [−0.0601, −0.0573]），3 个 seed 全部更好 → **confirmed**。
详见 `docs/research/E2-retest-2.md`、`docs/research/E2-retest.md` 与 `step29/README.md`。

---

## #21 领域蒸馏（2026-12-20，T4）

- 领域 IMDb 影评 + 通用 WikiText-103，共享 char tokenizer，先通过 domain dev 有效教师门槛；
- H1（domain_kd vs domain_base，domain test）：PPL 6.067 vs 6.495，ΔCE −0.0681 CI [−0.0694, −0.0668] → confirmed；
- H2（domain_kd vs general_base）：PPL 6.067 vs 9.644，ΔCE −0.4634 CI [−0.4697, −0.4572] → confirmed；
- 通用 test 回归诊断：domain_kd 10.918 vs general_base 7.309，ΔCE +0.4013 CI [0.3880, 0.4141]（trade-off 如实记录）。
- 详见 `docs/research/domain-distillation.md` 与 `step29/README.md`；结果 `step29/results/domain_distill.json`。

---

## #21b Replay 混合领域蒸馏（2026-12-20，T4，partial）

- 在 #21 的 IMDb 领域 KD 中按 5-step 循环混入 20% 通用 WikiText batch（通用 batch 只用 CE）；
- 结果：`verdict = partial` —— 通用 test 回归 gap 缩小 62.8%（ΔCE `replay−domain_kd` −0.2522，
  CI [−0.2624, −0.2418]，benefit passed），但领域 test 仅保留 36.4% H1 效应（ΔCE −0.0248，
  CI [−0.0261, −0.0235]，预注册要求 ≥80%，retention failed）；
- 完整可验证数据包（原始 30 个 per-block CE 数组 + 13 checkpoint SHA + manifest + 校验脚本）：
  `docs/research/distillation-verifiable-data.md`；预注册/结果见
  `docs/research/domain-distillation-replay.md` 与 `step29/results/domain_replay.json`。

---

## #21c Replay 10% 混合领域蒸馏（2026-12-21，T4，not_confirmed）

- 唯一变量：Replay 比例 20% → 10%；结果两项阈值均未通过：通用 gap 缩小 42.2%（<50%），
  领域 H1 保留 74.3%（<80%）→ `verdict = not_confirmed`；
- 与 #21b 20%（gap 缩小 62.8%，保留 36.4%）合并看，10%/20% 均未同时满足 benefit 与 retention；
- 完整可验证数据包（30 个 per-block 数组 + 13 checkpoint SHA + manifest + verify）：
  `docs/research/distillation-verifiable-data.md`；结果 `step29/results/domain_replay_10.json`。

---

## #21d Late-Replay 课程（2026-12-21，T4，partial）

- 前 500 步纯 domain KD，后 500 步 20% replay（总 10% replay 预算）；
- benefit 通过（gap 缩小 58.8%，ΔCE −0.2362 CI [−0.2450,−0.2273]），retention 72.9% 未达 80%（ΔCE −0.0496 CI [−0.0510,−0.0483]）→ `verdict = partial`；
- 三档（uniform 20 / uniform 10 / late 10）均未同时满足 benefit+retention；完整可验证数据包见
  `docs/research/distillation-verifiable-data.md` 与 `step29/results/domain_replay_late.json`。

---

## Replay 系列收口（2026-12-21）

#21b（20%）、#21c（10%）、#21d（late 10%）三档均未同时满足 benefit≥50% 与 retention≥80%；
该线停止，不再跑 GPU。总结见 `docs/research/domain-replay-tradeoff.md`。