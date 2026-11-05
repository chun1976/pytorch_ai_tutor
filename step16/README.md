# Step 16：评估体系

> **状态**：📝 规划中（尚未实现）
> **对应规划**：[docs/大模型课程规划.md](../docs/大模型课程规划.md) §Step 16
> **依赖**：Step 12–15 的模型 checkpoint 与 `results/*.json`
> **运行设备**：评估可在 CPU；GPU（≥8GB）仅用于加速
> **目标**：建立统一评估 harness，让 12–17 的每个结论都可复现、可比较。

---

## 快速导航

| 关联 Step | 现有指标 | 待统一问题 |
|-----------|----------|-----------|
| Step 12 | val loss / PPL | 只看语言建模，无任务指标 |
| Step 13 | RM accuracy / DPO margin | 规则 judge 各自实现，口径不一 |
| Step 14 | mean reward / KL | reward 定义不统一（rule/length/RM） |
| Step 15 | PPL Δ / 压缩比 | 评估样本数不同（20 vs 其他），缺 CI |

Step 16 把它们收敛成一套：**同一份评估集与 tokenizer 口径、同一套 bootstrap CI、
同一份自动生成的 `results/report.md`**。

## 计划交付物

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

## 与 12–15 的衔接

- 读取 `step12/results/pretrain.json`、`step13/results/*.json`、
  `step14/results/*.json`、`step15/results/*.json` 作为历史基线
- 若对应 checkpoint 存在则重新跑 PPL（标注「本次运行」）；否则直接引用 JSON（标注「历史结果」）
- 所有指标统一报告 95% bootstrap CI（1000 次重采样）；样本 < 30 时标注「不稳定」

## 计划运行方式

```bash
cd step16

# 全量评估 + 报告（CPU）
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml --device cpu

# 只做污染检测
CUDA_VISIBLE_DEVICES="" ../.env/bin/python contamination.py \
  --train ../step12/data/train.txt --eval ../step11/data/alpaca_style.jsonl

# 只生成消融表
CUDA_VISIBLE_DEVICES="" ../.env/bin/python ablation_table.py --root ..
```

## 验收标准（To Do）

- [ ] `eval_harness.py --help` 正常
- [ ] smoke 在 CPU 上 < 5 分钟
- [ ] 生成 `results/report.md` 与 `results/summary.json`
- [ ] 教程覆盖目标、原理、代码走读、命令、预期输出、思考题
- [ ] `tests/test_step16_eval.py` 通过
- [ ] 根 `README.md` / `AGENTS.md` 登记

## 已知风险与局限

- 20–50 条样本上的 bootstrap CI 会很宽，必须如实标注
- 规则 judge 对字符级小模型的区分度有限（Step 13 已出现 10/10 平局）
- Step 12–15 的 checkpoint 被 gitignore，新克隆只能复现历史 JSON
- 不同 tokenizer（char vs BPE）之间的 PPL 不可直接比较，报告中必须注明
