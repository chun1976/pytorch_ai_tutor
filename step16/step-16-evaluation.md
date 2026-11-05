# Step 16：统一评估体系

> **目标**：为 Step 11–15 建立一套可复现、可比较、可量化的评估框架。
> **核心原则**：同一份评估集、同一套 CI、同一份自动报告。

---

## 1. 概述

Step 16 提供四个核心模块：

| 模块 | 职责 |
|------|------|
| `adapters.py` | 模型适配器（Step11Adapter / Step12Adapter），统一 PPL 和生成接口 |
| `datasets.py` | 评估样本加载（PPL holdout + 模板任务集） |
| `metrics.py` | 指标计算（PPL、BPC、EM、F1、rule judge、bootstrap CI） |
| `contamination.py` | 污染检测（char n-gram 重叠） |
| `judge.py` | 裁判评估（mock 启发式 / OpenAI API） |
| `eval_harness.py` | 统一入口：加载配置、跑模型、写报告 |
| `report.py` | Markdown 报告生成 |
| `ablation_table.py` | 汇总 Step 12–15 历史结果为消融表 |

---

## 2. Adapter 设计

每个 Adapter 实现 `ModelAdapter` 协议：

```python
class ModelAdapter(Protocol):
    name: str
    tokenizer_name: str
    def eval_ppl(self, samples, max_seq_len=128) -> dict: ...
    def generate(self, prompts, max_new_tokens=40) -> list[str]: ...
```

- **Step11Adapter**：加载 `step11/checkpoints/latest.pt`，重建 `DecoderOnlyLM + LoRA`，用字符级 tokenizer 评估。
- **Step12Adapter**：加载 `step12/checkpoints/latest.pt`，重建 `GPT (RMSNorm/GQA/SwiGLU)`，用 BPE tokenizer 评估。
- **make_adapter(step, ...)**：按 step ID 自动选择适配器；缺失 checkpoint 返回 `None`（harness 自动 fallback 到历史数据）。

---

## 3. 数据集

### 3.1 PPL Holdout
从 `step11/data/alpaca_style.jsonl` 取最后 10% 作为确定性 holdout（不 shuffle，seed 仅记录）。
```python
from datasets import load_ppl_samples
samples = load_ppl_samples(ratio=0.1, seed=42)  # ~39 samples
```

### 3.2 模板任务集
5 类任务 × 10 题 = 50 题：算术、翻译、摘要、信息抽取、情感分类。
```python
from datasets import build_task_set, write_task_set
tasks = build_task_set()
write_task_set("data/tasks.jsonl", tasks)
```

### 3.3 数据集哈希
```python
from datasets import dataset_hash
h = dataset_hash(samples + tasks)  # SHA256，用于追踪评估集是否变化
```

---

## 4. 指标

### 4.1 PPL / BPC
```python
from metrics import perplexity_from_nll, bits_per_char
ppl = perplexity_from_nll(total_nll_nats, total_tokens)
bpc = bits_per_char(total_nll_nats, total_tokens, total_chars)
```

### 4.2 EM / F1
```python
from metrics import exact_match, char_f1
em = exact_match(preds, refs)      # 字符级精确匹配
f1 = char_f1(preds, refs)          # 字符级 F1（bigram Jaccard）
```

### 4.3 Rule Judge
```python
from metrics import rule_judge
score = rule_judge(prompt, prediction, reference)  # 0.0–1.0
```
复合分数 = 格式正确性 × (0.5 × bigram overlap + 0.5 × 长度比)。

### 4.4 Bootstrap CI
```python
from metrics import bootstrap_ci, aggregate_metric
ci = bootstrap_ci(per_sample_losses, n=1000, alpha=0.05)
# → {"mean": ..., "lo": ..., "hi": ..., "unstable": bool}
```
样本 < 30 时自动标记 `unstable=True`。

---

## 5. Judge 评估

### 5.1 Mock 模式
基于 `rule_judge` 分数线性映射到 1–5 分：
```python
from judge import JudgeClient
judge = JudgeClient(mode="mock")
result = judge.pointwise(prompt, output, reference)
# → {"score": 4, "reason": "高度匹配...", "raw": {"method": "mock"}}
```

### 5.2 Pairwise
A/B 双向测试，不一致 → Tie：
```python
result = judge.pairwise(prompt, a, b, reference)
# → {"winner": "A"|"B"|"Tie", "consistent": bool, "raw": {...}}
```

### 5.3 OpenAI 模式
```python
judge = JudgeClient(
    mode="openai",
    base_url="https://api.openai.com/v1",
    model="gpt-4o-mini",
    api_key="sk-...",
)
```
非法 JSON 响应自动 fallback 到 mock + 警告。

### 5.4 缓存
```python
judge = JudgeClient(cache_path="results/judge_cache.jsonl")
# 首次调用 POST API，后续相同输入直接从 JSONL 读取
```

### 5.5 校准
```python
kappa = JudgeClient.cohen_kappa(human_labels, judge_labels)
```

---

## 6. 污染检测
```python
from contamination import ngram_overlap
with open("step12/data/train.txt") as f:
    train_text = f.read()
eval_texts = [s.prompt + " " + s.reference for s in tasks]
result = ngram_overlap(train_text, eval_texts, n=13)
# → {"overlap_rate": 0.02, "matched_samples": 1, "max_common_len": 15, ...}
```

---

## 7. 统一入口：eval_harness.py

### 7.1 配置文件
`configs/default.yaml` 定义数据集路径、bootstrap 参数、各 step 的模型配置和 judge 设置。

### 7.2 运行方式
```bash
cd step16
CUDA_VISIBLE_DEVICES="" ../.env/bin/python eval_harness.py \
  --config configs/default.yaml \
  --steps 11,12,13,14,15 \
  --limit 50 \
  --judge mock \
  --device cpu
```

### 7.3 输出
- `results/summary.json`：所有记录 + judge meta + 污染检测
- `results/judge_raw.jsonl`：原始裁判响应
- `results/report.md`：人类可读报告

### 7.4 CLI 参数
| 参数 | 默认 | 说明 |
|------|------|------|
| `--config` | `configs/default.yaml` | YAML 配置文件路径 |
| `--steps` | `11,12,13,14,15` | 要评估的 step ID |
| `--limit` | `50` | PPL 样本上限 |
| `--tasks` | `ppl,tasks` | 评估类型（`ppl` 和/或 `tasks`） |
| `--judge` | `mock` | `off` / `mock` / `openai` |
| `--device` | `cpu` | 计算设备 |
| `--out` | `results/` | 输出目录 |
| `--no-report` | — | 跳过 report.md 生成 |

---

## 8. 消融表

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python ablation_table.py --root ..
# → results/ablation.md + results/ablation.json
```

读取 `step12/results/pretrain.json`、`step13/results/*.json`、`step14/results/*.json`、
`step15/results/benchmark.json`，容错缺失文件。

---

## 9. 注意事项

1. **Tokenization 不可比性**：Step 11/13/14 用字符级 tokenizer，Step 12 用 BPE。BPC 值不可跨 tokenizer 直接比较，报告中已标注。
2. **Bootstrap CI 稳定性**：样本 < 30 时 CI 较宽，报告中自动标注 `unstable`。
3. **Rule Judge 区分度有限**：小模型输出变化不大，rule judge 对细微差异区分能力有限。
4. **历史数据 vs 实测**：Step 12/15 默认使用历史 JSON（不重跑），Step 11/13/14 可用实测 checkpoint。
5. **Step 14 无 checkpoint**：当前仓库未提交 step14 checkpoint，harness 会自动 fallback 到历史结果并 warn。
