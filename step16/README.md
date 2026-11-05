# Step 16：评估体系

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 16
> **依赖**：Step 12–15 的模型 checkpoint 与 `results/*.json`
> **运行设备**：评估可在 CPU；GPU（≥8GB）仅用于加速
> **目标**：建立统一评估 harness，让 12–17 的每个结论都可复现、可比较。

---

## 1. 为什么需要这一步

Step 12–15 目前各自带临时指标：

| Step | 现有指标 | 问题 |
|------|----------|------|
| 12 | val loss / PPL | 只看语言建模 |
| 13 | RM accuracy / DPO margin | 规则 judge 各自实现 |
| 14 | mean reward / KL | reward 定义不统一 |
| 15 | PPL Δ / 压缩比 | 评估样本数不同 |

这些数字无法直接横向比较。Step 16 把它们收敛成一套：

- 同一份评估集与 tokenizer 口径
- 同一套置信区间与显著性判断
- 同一份自动生成的 `report.md`

---

## 2. 学习目标

1. 理解 PPL、任务准确率、规则 judge、LLM-as-judge 的适用边界
2. 掌握 bootstrap 置信区间与「差异是否显著」的判断
3. 实现训练集/评估集污染检测（n-gram 重叠）
4. 从多个 `results/*.json` 自动生成可复现的消融表
5. 学会报告「不显著」「指标饱和」等负结果

---

## 3. 交付物

```
step16/
├── metrics.py            # PPL / 任务准确率 / 规则 judge / bootstrap CI
├── contamination.py      # n-gram 重叠检测与注入实验
├── eval_harness.py       # 统一入口：加载模型、数据、跑指标
├── ablation_table.py     # 汇总 12–15 的 results 生成 markdown 表
├── report.py             # 生成 results/report.md
├── requirements.txt      # torch / numpy
├── step-16-evaluation.md # 中文教程
└── tests/test_step16_eval.py
```

---

## 4. 实现要点

### 4.1 指标层

- **PPL**：按 completion token 计算，`ignore_index=pad_id`；必须与 Step 12/15 的评估口径一致
- **任务集**：模板化算术、翻译、摘要、抽取；输出 exact-match / 字符级 F1
- **规则 judge**：格式、关键词重叠、长度；复用 Step 13 的评分器但统一权重
- **bootstrap CI**：对样本级指标重采样 1000 次，报告 95% 区间；样本 < 30 时明确标注「不稳定」

### 4.2 污染检测

- 对训练文本与评估 prompt 做 13-gram 重叠
- 输出重叠率、最长公共片段、可疑样本列表
- 测试中注入一条完全重复样本，要求检测器命中

### 4.3 消融表

输入：`step12/results/pretrain.json`、`step13/results/*.json`、`step14/results/*.json`、`step15/results/*.json`
输出：统一字段（method / metric / value / CI / notes）的 markdown 表。

### 4.4 复评 12–15

- 若 checkpoint 存在：重新跑 PPL / 生成样例
- 若不存在（gitignored）：读取已提交的 `results/*.json`，并打印复现命令
- 所有结论必须注明「本次运行」还是「历史结果」

---

## 5. 计划运行方式

```bash
cd step16
# 全量评估 + 报告
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml --device cpu

# 只做污染检测
CUDA_VISIBLE_DEVICES="" ../.env/bin/python contamination.py \
  --train step12/data/train.txt --eval step11/data/alpaca_style.jsonl

# 只生成消融表
CUDA_VISIBLE_DEVICES="" ../.env/bin/python ablation_table.py --root ..
```

---

## 6. 验收标准

| 指标 | 目标 |
|------|------|
| `results/report.md` | 一条命令自动生成，含 PPL / 任务指标 / CI / 污染结论 |
| 污染检测 | 注入的重复样本必须被检出 |
| 可复现性 | 同一命令、同一 seed，指标差异 < 1% |
| 12–15 复评 | 每个 Step 至少一行统一口径的指标 |
| 负结果 | 明确写出「不显著 / 饱和」而不是只报最好数字 |

---

## 7. 测试计划

- bootstrap CI 在合成数据上覆盖率 ≈ 95%
- 污染检测：注入 1 条完全重复 → recall = 1；干净集 → 0 误报
- `ablation_table` 对缺失字段/空 results 不崩溃
- `report.py` 必含标题、指标表、CI、污染段落
- PPL 与手算交叉熵一致（误差 < 1e-4）

---

## 8. 风险与局限

- 20–50 条样本上的 bootstrap CI 会很宽，必须如实标注
- 规则 judge 对字符级小模型的区分度有限（Step 13 已出现 10/10 平局）
- Step 12–15 的 checkpoint 被 gitignore，新克隆只能复现历史 JSON
- 不同 tokenizer（char vs BPE）之间的 PPL 不可直接比较，报告中必须注明

---

## 9. DoD

- [ ] `eval_harness.py --help` 正常
- [ ] smoke 在 CPU 上 < 5 分钟
- [ ] 生成 `results/report.md` 与 `results/summary.json`
- [ ] 教程覆盖目标、原理、代码走读、命令、预期输出、思考题
- [ ] `tests/test_step16_eval.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记
