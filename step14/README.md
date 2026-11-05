# Step 14：强化学习微调 — PPO & GRPO

> **状态**：✅ 已完成  
> **运行设备**：云端 GPU（≥8GB 显存）建议；30 步 smoke 可在 CPU 验证。  
> **前置依赖**：Step 11（SFT checkpoint）、Step 13（可选：RM checkpoint）。

本 Step 聚焦 RLHF 第三阶段：在 SFT 模型基础上，用 **PPO（Proximal Policy Optimization）**
或 **GRPO（Group Relative Policy Optimization）** 进行在线强化学习微调。

> **重要说明**：在 ~4.3M 参数的小模型上，reward 信号趋于饱和（规则 reward 变化幅度有限），
> 本 Step 的核心价值在于**理解算法机制**，而非复现真实 RLHF 的 reward 增长曲线。
> 进阶定位：掌握 GAE 计算、importance ratio clipping、KL 惩罚项的设计。

## 快速开始

```bash
cd step14

# PPO 训练（30 步 CPU smoke）
../.env/bin/python ppo_train.py \
  --sft-checkpoint ../step11/checkpoints/latest.pt \
  --steps 30 --batch-prompts 4 --reward rule --device cpu \
  --checkpoint-dir checkpoints

# GRPO 训练（30 步 CPU smoke）
../.env/bin/python grpo_train.py \
  --sft-checkpoint ../step11/checkpoints/latest.pt \
  --steps 30 --batch-prompts 4 --group-size 4 --reward rule --device cpu \
  --checkpoint-dir checkpoints

# 使用 RM reward（需 Step 13 的 rm.pt）
../.env/bin/python ppo_train.py \
  --sft-checkpoint ../step11/checkpoints/latest.pt \
  --rm-checkpoint ../step13/checkpoints/rm.pt \
  --steps 30 --reward rm --device cpu
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `rewards.py` | RuleReward（关键词/长度/重复惩罚）、LengthHackReward、compute_rewards() |
| `rollout.py` | sample_responses、sequence_logprobs、compute_gae（GAE(γ,λ)） |
| `value_head.py` | 独立标量 value network（与 policy 共享 backbone 架构但不共享参数） |
| `ppo_train.py` | PPO 训练入口（clip surrogate + value loss + KL penalty）；含 `load_policy_checkpoint()` |
| `grpo_train.py` | GRPO 训练入口（group-relative advantage，无需 value head）；可 import `load_policy_checkpoint` |
| `_step11.py` | importlib 加载 step11 模块的兼容性 shim |
| `_step13.py` | importlib 加载 step13 RewardModel 的兼容性 shim |
| `results/ppo.json` | PPO 训练日志（mean_reward / policy_loss / KL / entropy） |
| `results/grpo.json` | GRPO 训练日志 |
| `checkpoints/ppo.pt` | PPO latest policy checkpoint（每轮训练后覆盖） |
| `checkpoints/ppo_best.pt` | PPO best policy checkpoint（mean_reward 最高时保存） |
| `checkpoints/grpo.pt` | GRPO latest policy checkpoint |
| `checkpoints/grpo_best.pt` | GRPO best policy checkpoint |
| `step-14-ppo-grpo.md` | 详细教程（254 行） |

## 产出

| 指标 | 数值（CPU smoke） |
|------|-------------------|
| PPO 初始 mean_reward | ~0.46（rule reward） |
| GRPO 初始 mean_reward | ~0.46 |
| KL 近似值 | 小幅波动（−0.1 ~ +0.05） |
| clip_frac | 0.0–0.75（早期更新较大） |

> reward 在少数步骤后趋于饱和，这是小模型的正常现象；算法正确性由测试验证。

### Checkpoint 格式

每个 checkpoint（`.pt`）包含以下 key：

```python
{
  "model_state_dict": <policy 参数>,
  "config": <PPOConfig / GRPOConfig 序列化>,
  "model_config": {"d_model","n_heads","n_layers","vocab_size","max_seq_len",
                   "apply_lora","lora_rank","lora_alpha"},
  "step": int,                    # 保存时的训练步数
  "final_metrics": {"mean_reward","approx_kl","entropy","clip_frac"},
  "sft_checkpoint": <原始 SFT 路径或 None>,
  "tokenizer": "step11-char",
}
```

使用 `load_policy_checkpoint(path, device)` 加载并验证 logits 一致性（详见 `tests/test_step14_checkpoint.py`）。

**Step 16** 的评估脚本将通过此接口加载 PPO/GRPO 训练后的 policy 模型。

## 测试

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step14_rl.py tests/test_step14_checkpoint.py -q
# 39 passed
```

测试覆盖：RuleReward 评分逻辑、LengthHackReward、GAE 形状与 next_mask、
PPO/GRPO 的 k-epochs 独立计算、KL 估计器、checkpoint 保存与加载（含 logits 复现验证）。

## 详细教程

参见 [step-14-ppo-grpo.md](step-14-ppo-grpo.md)，覆盖：
- PPO clip surrogate + GAE + KL penalty 三件套公式推导
- GRPO 的 group-relative advantage 与无 value head 设计
- 本实现中 length-normalized completion log-prob 的原因
- 代码走读与思考题

## 常见问题

**Q：reward 为什么不增长？**  
A：当前规则 reward 在小模型上的区分度有限（10 个 prompt 只有 2–3 种分数档次），
加上 clip 范围较宽，policy 更新幅度小。真实 RLHF 需要更大的模型和更精细的 reward signal。

**Q：PPO 和 GRPO 的区别是什么？**  
A：GRPO 不需要独立的 value head，通过同组内 sample 的 reward 均值归一化得到 advantage，
参数更少但方差更大；PPO 有显式 value network 提供更低方差的 baseline。

**Q：能否使用 Step 13 的 RM 作为 reward？**  
A：可以。`--reward rm` 会加载 `step13/checkpoints/rm.pt`，对小模型效果仍然有限，
但能展示多模块组合用法。
