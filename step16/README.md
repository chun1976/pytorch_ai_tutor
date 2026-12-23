# Step 16：评估体系

> **状态**：✅ v1 已实现（生成式 judge 支持 mock / OpenAI-compatible；真实 OpenCode Go judge smoke 已验证）
> **对应规划**：[docs/plans/大模型课程规划.md](../docs/plans/大模型课程规划.md) §Step 16
> **依赖**：Step 11/13/14 的 checkpoint、Step 12/15 的历史 results
> **运行设备**：评估 CPU 可跑；GPU（≥8GB）用于加速与真实 judge 模型

---

## 1. 解决什么问题

Step 11–15 各自带临时指标，口径不一致：

| Step | 原指标 | 问题 |
|------|--------|------|
| 11 | `evaluate.py` PPL | 包含 prompt 与 pad，数值被低估 |
| 12 | `pretrain.json` | 仅 30 步 CPU 基线 |
| 13 | RM acc / DPO margin | judge 各写一套 |
| 14 | mean reward / KL | 无 checkpoint（已补） |
| 15 | PPL Δ / 压缩比 | 样本数不同（20 vs 50） |

Step 16 统一为：**同一评估集、completion-only PPL、BPC、bootstrap CI、同一份 report**。

---

## 2. 目录与模块

```
step16/
├── configs/default.yaml   # 路径、steps、judge、污染检测
├── datasets.py            # PPL holdout + 50 条模板任务
├── metrics.py             # PPL/BPC/EM/F1/rule judge/bootstrap CI
├── adapters.py            # Step11/12/13/14 实测 + Step12–15 历史
├── judge.py               # mock / OpenAI，pointwise & pairwise
├── contamination.py       # 13-gram 重叠检测
├── eval_harness.py        # 统一入口
├── ablation_table.py      # 历史结果 → 统一表
├── report.py              # summary.json → report.md
├── requirements.txt       # torch / numpy / pyyaml / requests
├── step-16-evaluation.md  # 实现教程
└── tests/test_step16_eval.py
```

---

## 3. 快速开始

```bash
cd step16

# 1) 历史基线（最快，CPU < 1 分钟）
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml --steps 12,15 --limit 5 --judge mock --device cpu

# 2) 实测 SFT/DPO/PPO（需要对应 checkpoint）
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml --steps 11,13,14 --limit 10 --judge mock --device cpu

# 3) 全量
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml --steps 11,12,13,14,15 --limit 50 --judge mock --device cpu

# 4) 污染检测
CUDA_VISIBLE_DEVICES="" ../.env/bin/python contamination.py \
  --train ../step12/data/train.txt --eval ../step11/data/alpaca_style.jsonl --ngram 13

# 5) 历史结果汇总表
CUDA_VISIBLE_DEVICES="" ../.env/bin/python ablation_table.py --root .. --out results/ablation.md
```

输出：

- `results/summary.json`：统一记录（含 source/device/tokenizer/warnings）
- `results/report.md`：主表、量化明细、judge、污染、复现命令
- `results/judge_raw.jsonl`（OpenAI 模式）

---

## 4. 指标定义

| 指标 | 定义 |
|------|------|
| **PPL** | SFT 类模型（11/13/14）为 **completion-only**：只对 output 计交叉熵；Step12 为语言建模 PPL |
| **BPC** | `nll_nats * tokens / ln2 / chars`，用于跨 tokenizer 近似比较 |
| **EM / F1** | 生成结果与 reference 的 exact match / 字符级 F1 |
| **rule judge** | 格式 + 字符 bigram 重叠 + 长度，0–1 |
| **generative judge** | pointwise 1–5 分；pairwise A/B/Tie；A/B 双向检测位置偏置 |
| **CI** | 样本级 bootstrap 1000 次，95% 区间；n<30 标记 unstable |

### 实测示例（CPU，`--limit 10 --judge mock`）

| Step | 来源 | PPL | BPC | EM | F1 | Judge | Win-rate |
|------|------|-----|-----|----|----|-------|----------|
| 11 | measured | 795.9 | 9.64 | 0.000 | 0.027 | 1.00 | — |
| 13 | measured | 912.4 | 9.83 | 0.000 | 0.030 | 1.00 | 0.00 |
| 14 | measured | 779.5 | 9.61 | 0.000 | 0.010 | 1.30 | **0.26** |
| 12 | historical | 284.4 | — | — | — | — | — |
| 15 | historical | 94.25 | — | — | — | — | — |

Step 15 量化明细（历史 `benchmark.json`）：

| 方法 | PPL | 存储 | 压缩比 |
|------|-----|------|--------|
| fp32 | 94.2545 | 16.42 MB | 1.00x |
| PTQ int8 | 94.2868 | 4.20 MB | 3.91x |
| GPTQ-lite | 94.2587 | 4.20 MB | 3.91x |
| QLoRA NF4 | 94.7093 | 2.35 MB | 6.98x |

> **必须说明**：Step 11/13/14 的 checkpoint 是早期 1 epoch / 少量步数的 CPU smoke，
> completion-only PPL 很高（700–900）、生成大量 `<pad>`，EM 接近 0。
> 这不是 harness bug，而是评估把「模型其实没学会 completion」暴露出来。
> Step 11 旧 `evaluate.py` 的 PPL≈13.5 包含 prompt 与 pad，不可与本表对比。

---

## 5. 实测 / 历史规则

| Step | 默认模式 | 原因 |
|------|----------|------|
| 11 | measured | `step11/checkpoints/latest.pt` |
| 12 | **historical** | 保留 30 步基线，不重跑 200 步 |
| 13 | measured | `step13/checkpoints/dpo.pt` |
| 14 | measured（有 checkpoint 时） | `step14/checkpoints/ppo.pt` / `grpo.pt` |
| 15 | historical | 优先 `step15/results/benchmark.json` |

来源会在 `summary.json` 的 `source` 字段与报告的 Notes 中标注。
Step 12 记录自动带 warning：`30-step CPU baseline; docs 200-step not in JSON`。

---

## 6. 生成式 judge

```yaml
judge:
  mode: mock          # mock | openai
  base_url: "http://127.0.0.1:8080/v1"
  model: "qwen2.5-7b-instruct"
  temperature: 0
  max_samples: 30
  repeats: 1
  cache_path: results/judge_cache.jsonl
```

- **mock**：用 rule_judge 映射到 1–5 分，CPU smoke 与测试默认
- **openai**：调用 OpenAI 兼容端点（vLLM / llama.cpp / OpenCode Go），要求独立 judge 模型
- **OpenCode Go 示例**：`base_url: "https://opencode.ai/inference/openai/v1"`，
  `model: "opencode-go/deepseek-v4.1-flash"`；key 可用环境变量 `OPENCODE_GO_API_KEY`
  （或本机 OpenCode auth 导出），客户端会自动带 `x-opencode-session` 路由头
- **pairwise**：A/B 双向各评一次；不一致记为 Tie，并统计 `position_bias_rate`
- **校准**：可用人工标注计算 Cohen's kappa（`judge.cohen_kappa`）
- **回退**：端点不可用/JSON 非法时回退 rule judge，并写 warning
- **已做真实 smoke（2026-12-23）**：OpenCode Go `deepseek-v4.1-flash`，3 条 pointwise + 1 条 pairwise
  全部 `method=openai`、无 fallback；记录见 `results/judge_real_smoke.json`

---

## 7. 报告结构

`results/report.md`：

1. 元信息（commit/date/device/steps）
2. 数据集（n/hash/泄漏提示）
3. 主表（PPL/BPC/EM/F1/Judge/Win-rate/Notes）
4. Step 15 量化方法明细
5. Judge（模式/模型/缓存/位置偏置/kappa）
6. 污染检测
7. 警告（历史基线、缺失 checkpoint）
8. 复现命令
9. 不可比性声明（PPL 不可跨 tokenizer；用 BPC/任务指标）

---

## 8. 测试与验收

```bash
cd ..
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step16_core.py tests/test_step16_eval.py -q
# 59 passed
```

已覆盖：

- PPL/BPC/EM/F1/bootstrap、任务集确定性
- Step11/12 adapter、历史 JSON、缺失 checkpoint 回退
- judge mock pointwise/pairwise/缓存/非法 JSON 回退/kappa
- 污染注入检测
- report 必含段落、ablation table 容错
- Step12 历史 warning、Step15 benchmark 优先

**验收**：

- [x] `eval_harness.py --help` 正常
- [x] 历史模式 CPU < 1 分钟；实测 10 条 < 5 分钟
- [x] 生成 `results/summary.json` + `report.md`
- [x] 污染检测可命中注入样本
- [x] Step 12/15 标记 historical，Step 11/13/14 可实测
- [x] 生成式 judge（mock 已验证，OpenAI 端点需自备）
- [x] 真实 OpenAI-compatible judge 端到端验证（OpenCode Go `deepseek-v4.1-flash`；`results/judge_real_smoke.json`，3 pointwise + 1 pairwise）

---

## 9. 已知局限

1. **小模型 checkpoint 质量差**：Step 11/13/14 的 PPL/EM 很低，属于模型问题，不是评估器问题。
2. **Step 12 仅 30 步历史基线**：不能与 200 步/GPU 结果比较。
3. **char vs BPE**：PPL 不可直接比较，使用 BPC 与任务指标。
4. **mock judge 不是真 judge**：只能验证流程，不能替代人工/LLM 评分。
5. **Step 15 历史样本数不一致**：已优先使用 `benchmark.json`；`gptq.json` 的 82.34 与 PTQ 20 条不可比。
6. **checkpoint 未入库**：新克隆需先跑对应 step 的训练或提供 checkpoint。
