# Step 11：指令微调（SFT）+ LoRA 低秩适配

在预训练语言模型基础上，使用指令数据通过 LoRA 进行高效微调。本步实现完整的 SFT 流水线：数据准备 → 模型加载 → LoRA 微调 → 评估 → 权重导出。

**前置依赖**：已完成 Step 01–10，熟悉 Transformer 架构；建议有 Step 09 分词基础。

---

## 快速开始

> ⚠️ **必须先运行数据准备，再运行训练。**

```bash
cd step11

# 第 1 步：生成/重建指令数据集（必须首先运行）
../.env/bin/python prepare_data.py --expand 330
../.env/bin/python prepare_data.py --check   # 校验数据质量

# 第 2 步：LoRA 微调训练
../.env/bin/python sft_lora.py --epochs 20 --batch-size 4 --lora-rank 4 --device auto

# 第 3 步：评估（PPL + 生成样例）
../.env/bin/python evaluate.py --checkpoint checkpoints/latest.pt --samples 3

# 第 4 步：合并 LoRA 权重并导出独立推理模型
../.env/bin/python export.py --checkpoint checkpoints/latest.pt --output checkpoints/merged.pt --check
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `prepare_data.py` | 指令数据集生成器：基于种子模板合成 Alpaca 风格指令数据（JSONL） |
| `sft_lora.py` | SFT + LoRA 主训练脚本：支持全参数微调（`--no-lora`）和 LoRA 微调 |
| `sft_lora-explain.py` | 教学版，带详细中文注释 |
| `evaluate.py` | 评估脚本：计算 PPL、生成样例、可选 LoRA vs 全参对比 |
| `export.py` | 合并 LoRA 权重并导出可独立推理的 checkpoint（`--check` 验证一致性） |
| `model.py` | Decoder-only LM 实现，含 LoRALinear 低秩适配层 |
| `seed_data/` | 种子指令模板（gittracked，用于数据生成） |
| `data/alpaca_style.jsonl` | 生成的指令数据集（gitignored） |
| `checkpoints/` | 训练检查点（latest.pt / best.pt / merged.pt，gitignored） |
| `results/eval.json` | 评估结果（gitignored） |
| `step-11-sft-lora.md` | 详细教程文档 |
| `requirements.txt` | Step 11 额外依赖 |

---

## 产出

| 类型 | 路径 | gitignored？ |
|------|------|-------------|
| 指令数据集 | `data/alpaca_style.jsonl`（约 389–420 条，由 prepare_data.py 生成） | ✅ |
| LoRA 检查点 | `checkpoints/latest.pt`（每次训练覆盖） | ✅ |
| 最佳检查点 | `checkpoints/best.pt`（验证损失最优时更新） | ✅ |
| 合并后检查点 | `checkpoints/merged.pt`（export.py 生成） | ✅ |
| 评估结果 | `results/eval.json` | ✅ |

---

## 测试

```bash
.env/bin/python -m pytest tests/test_step11_prepare_data.py -q
.env/bin/python -m pytest tests/test_step11_sft.py -q
.env/bin/python -m pytest tests/test_step11_evaluate.py -q
.env/bin/python -m pytest tests/test_step11_export.py -q
```

---

## 详细教程

📖 [step-11-sft-lora.md](./step-11-sft-lora.md)

---

## 常见问题

**Q1：为什么必须先运行 `prepare_data.py`？**  
`sft_lora.py` 默认从 `data/alpaca_style.jsonl` 加载指令数据；如果文件不存在，训练会失败。`prepare_data.py --expand 330` 会从 `seed_data/` 中的模板合成约 389 条指令数据。

**Q2：LoRA 和全参数微调有什么区别？**  
LoRA 只训练低秩适配矩阵（默认 rank=4，约 0.57% 参数可训练），冻结原始权重；全参数微调（`--no-lora`）训练全部参数。LoRA 显存占用更低，训练更快。

**Q3：`evaluate.py --baseline-checkpoint` 有什么用？**  
可以传入另一个 checkpoint（如全参数微调的结果）进行对比评估，帮助直观比较 LoRA 与全参微调的效果差异。

**Q4：`export.py --check` 的作用是什么？**  
导出前后各跑一次前向传播，验证合并后的模型 logits 与原始 LoRA 模型完全一致，确保权重合并正确。
