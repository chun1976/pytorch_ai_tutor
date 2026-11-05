# Step 13：对齐训练 — Reward Model & DPO

> **状态**：✅ 已完成  
> **运行设备**：云端 GPU（≥8GB 显存）建议；以下数字为 CPU smoke 基线。  
> **前置依赖**：完成 Step 11（SFT + LoRA），需要 `step11/checkpoints/latest.pt`。

本 Step 在 SFT 模型基础上引入**人类偏好反馈**，通过 Reward Model（Bradley-Terry 标量头）和
Direct Preference Optimization（DPO）让模型输出更符合人类期望。

## 快速开始

```bash
cd step13

# 1) 准备偏好数据集（若 data/preferences.jsonl 不存在）
../.env/bin/python make_preference_data.py --limit 400

# 2) 训练 Reward Model（Bradley-Terry）
../.env/bin/python train_rm.py \
  --sft-checkpoint ../step11/checkpoints/latest.pt \
  --epochs 3 --batch-size 8 --device cpu

# 3) 训练 DPO（基于同一 SFT 参考模型）
../.env/bin/python dpo_train.py \
  --sft-checkpoint ../step11/checkpoints/latest.pt \
  --epochs 2 --max-steps 120 --device cpu

# 4) 评估 Win Rate（可选，需 rm.pt / dpo.pt）
../.env/bin/python evaluate_winrate.py \
  --rm-checkpoint checkpoints/rm.pt \
  --policy-checkpoint checkpoints/dpo.pt \
  --baseline-checkpoint ../step11/checkpoints/latest.pt
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `make_preference_data.py` | 从 SFT 指令集构造 chosen/rejected 偏好对（策略：truncate / repeat / shuffle） |
| `reward_model.py` | RewardModel 类（DecoderOnlyLM + 线性投影标量头） |
| `train_rm.py` | RM 训练入口，Bradley-Terry 交叉熵损失 |
| `dpo_train.py` | DPO 训练入口，length-normalized log-prob Δ |
| `evaluate_winrate.py` | 基于规则 judge 对比 policy vs baseline 胜率和分数 |
| `_step11.py` | importlib 加载 step11 模块的兼容性 shim |
| `data/preferences.jsonl` | 389 对偏好数据（已跟踪） |
| `checkpoints/rm.pt` | RM 检查点（gitignored） |
| `checkpoints/dpo.pt` | DPO 检查点（gitignored） |
| `results/rm.json` | RM 训练指标（loss / accuracy） |
| `results/dpo.json` | DPO 训练指标（loss / margin） |
| `results/winrate.json` | Win Rate 评估结果 |
| `step-13-alignment-dpo.md` | 详细教程（292 行） |

## 产出

| 指标 | 数值（CPU smoke） |
|------|-------------------|
| RM 最佳准确率 | **0.881**（3 epochs） |
| DPO margin（epoch 2） | **+0.294** |
| DPO 总步数 | 120 steps |
| Win Rate（10 样本规则 judge） | 平局 10/10（小模型区分度有限） |

> checkpoint 与 results 目录均被 `.gitignore` 排除，新克隆以 `results/*.json` 为准。

## 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step13_alignment.py -q
# 17 passed
```

## 详细教程

参见 [step-13-alignment-dpo.md](step-13-alignment-dpo.md)，覆盖 Bradley-Terry 推导、DPO 公式、
length-normalized log-prob 设计原因、代码走读与思考题。

## 常见问题

**Q：为什么 Win Rate 显示 10/10 平局？**  
A：当前模型仅 ~4.3M 参数，规则 judge（关键词重叠+长度+重复惩罚）对微小差异不敏感。
实际 RLHF 场景中需更大模型和更精细的 judge。

**Q：`--sft-checkpoint` 是必需的吗？**  
A：是。RM 和 DPO 都以 SFT 模型为骨干，缺少 checkpoint 会报 ImportError。

**Q：GPU 有什么额外收益？**  
A：RM/DPO 训练在 GPU 上约快 5–10×，但对当前小模型而言差别不大；真正需要 GPU 的是后续 Step 14–15。
