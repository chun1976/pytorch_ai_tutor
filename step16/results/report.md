# 评估报告

**生成时间**: 2026-11-05T17:26:04.736197+00:00
**Git commit**: `e9a15b4`
**运行设备**: cpu
**评估 steps**: [11, 12, 13, 14, 15]

## 数据集

- PPL 样本数: 5
- 任务样本数: 50
- 数据集哈希: `1f90a489bd66767c727de87b76d49626b0936e9a50310f8f3c5f1b396f728572`

> **注意**: PPL 样本来自 `step11/data/alpaca_style.jsonl` 的最后 10% holdout，与训练集有部分重叠风险（见污染检测）。

## 主要指标

| Step | Source | Tokenizer | N | PPL | BPC | EM | F1 | Judge | Win-Rate | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | measured | SimpleTokenizer | — | 795.967 | 9.6366 | 0.000 | 0.027 | 1.00 | — | — |
| 12 | historical | — | — | 284.378 | — | — | — | — | — | — |
| 13 | measured | SimpleTokenizer | — | 912.401 | 9.8335 | 0.000 | 0.030 | 1.00 | 0.000 | — |
| 14 | measured | SimpleTokenizer | — | 779.539 | 9.6065 | 0.000 | 0.010 | 1.30 | 0.260 | — |
| 15 | historical | — | — | 94.254 | — | — | — | — | — | — |

### Step 15 量化方法明细

| 方法 | PPL | 存储(MB) | 压缩比 | PPL Δ | 速度(tok/s) |
| --- | --- | --- | --- | --- | --- |
| fp32 | 94.2545 | 16.4160 | — | — | 10872.3000 |
| ptq_int8 | 94.2868 | 4.1976 | 3.9108 | 0.0323 | 7113.1000 |
| gptq_lite | 94.2587 | 4.1976 | 3.9108 | 0.0043 | 7086.4000 |
| qlora_nf4 | 94.7093 | 2.3502 | 6.9849 | 0.4548 | 4978.6000 |

## Judge 评估

- **模式**: mock
- **模型**: mock-model
- **Base URL**: 本地
- **缓存命中**: 397

> Mock 模式使用 `rule_judge` 启发式映射到 1-5 分；OpenAI 模式调用外部 API。
> 位置偏差通过 A/B 双向顺序检测；不一致 → Tie。

## 污染检测

- N-gram 长度: 13
- 重叠率: 0.1400
- 匹配样本数: 7
- 最长公共子串: 34
**可疑 n-gram 示例**:
  - sample[11]: ` The weather `
  - sample[11]: `The weather i`
  - sample[11]: `he weather is`
  - sample[13]: `：Machine lear`
  - sample[13]: `Machine learn`

## 警告

- ⚠️ 30-step CPU baseline; docs 200-step not in JSON

## 复现命令

```
CUDA_VISIBLE_DEVICES="" .env/bin/python step16/eval_harness.py --config step16/configs/default.yaml --steps 11,12,13,14,15 --limit 50 --judge mock --device cpu
```


## 不可比性声明

> **重要**: Step 11/13/14 使用字符级 tokenizer (SimpleTokenizer)，Step 12 使用 BPE tokenizer。**PPL 不能跨 tokenizer 直接比较**；本报告同时给出 BPC（bits/char），可用于近似跨 tokenizer 比较；任务指标（EM / F1 / judge）在同一条评估集上可直接比较。
> 本报告中 SFT 类模型（Step 11/13/14）的 PPL 为 **completion-only**；Step 11 旧版 `evaluate.py` 的 PPL 包含 prompt 与 pad，数值不可与本报告直接对比。
