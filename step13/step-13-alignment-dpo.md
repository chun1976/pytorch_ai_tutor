# Step 13：对齐训练 — Reward Model & DPO

> **运行设备**：RM/DPO 建议在云端 GPU（**≥8GB 显存**）执行；本文实测数字为 CPU smoke 基线，GPU 上更快。

> **前置知识**：完成 Step 11（SFT + LoRA）后，模型已具备基础指令跟随能力。
> Step 13 在 SFT 基础上引入**人类偏好反馈**，通过 Reward Model（RM）和
> Direct Preference Optimization（DPO）让模型输出更符合人类期望。

---

## 1. 总体架构

```
SFT 模型（step11）
    │
    ├─→ Reward Model（标量头投影）
    │       训练目标：Bradley-Terry 损失
    │       L_BT = -log σ(r_chosen - r_rejected)
    │
    └─→ DPO（无需显式 RM）
            参考模型 π_ref（冻结的 SFT 副本）
            策略模型 π_θ（可训练）
            损失：L_DPO = -log σ( β · (Δπ_w - Δπ_l) )
```

### 1.1 RM / RLHF / DPO 关系图

```
┌─────────────────────────────────────────────────────┐
│                 RLHF 训练流程                        │
│                                                     │
│   SFT 模型  ──→  收集偏好数据  ──→  奖励模型 (RM)    │
│                   (chosen/rejected)     │            │
│                                         ▼            │
│                                   PPO / GRPO        │
│                                   (对 LM 做强化学习)  │
│                                         │            │
│                                         ▼            │
│                                   最终对齐模型        │
└─────────────────────────────────────────────────────┘

DPO 是对 RLHF 的简化：
  - 不需要显式训练 RM
  - 不需要 PPO 强化学习循环
  - 直接优化语言模型，利用 Bradley-Terry 假设将 RM 融入损失函数
```

---

## 2. Bradley-Terry 模型与 DPO 公式推导

### 2.1 Bradley-Terry 模型

给定两个响应 $y_w$（chosen，优选）和 $y_l$（rejected，拒绝），
Bradley-Terry 模型定义人类选择 $y_w$ 的概率为：

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

其中 $r(\cdot)$ 是奖励模型（Reward Model）的输出，$\sigma$ 是 sigmoid 函数。

训练 RM 的交叉熵损失：

$$\mathcal{L}_{BT} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

### 2.2 DPO 损失推导

DPO（Rafael et al., 2023）的关键思想：**不需要显式训练 RM**。

假设奖励模型由政策模型 $\pi_\theta$ 和参考模型 $\pi_{ref}$ 的 log-prob 差定义：

$$r(x, y) = \frac{1}{\beta} \log \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)} + \frac{1}{\beta} \log Z(x)$$

代入 Bradley-Terry 并消去配分函数 $Z(x)$，得到 DPO 损失：

$$\boxed{\mathcal{L}_{DPO} = -\log \sigma\!\left(\beta \Big[ \underbrace{(\log \pi_\theta(y_w|x) - \log \pi_{ref}(y_w|x))}_{\Delta_w} - \underbrace{(\log \pi_\theta(y_l|x) - \log \pi_{ref}(y_l|x))}_{\Delta_l} \Big]\right)}$$

> **本实现的变体**：上式中的 $\log \pi(y|x)$ 取 **completion token 的平均 log-prob**
> （除以有效 token 数），而不是整段求和。原因是本实验的 chosen/rejected 长度差异较大，
> 直接用 sum 会让「更短的序列 log-prob 更接近 0」成为捷径，导致长度偏置和训练震荡。
> 这属于 length-normalized DPO，公式结构不变，只改变 log-prob 的聚合方式。

### 2.3 Reference Model 的作用

- **防止模式崩溃**：若无 $\pi_{ref}$，模型可能趋向退化分布
- **约束偏离程度**：DPO 损失等价于在 KL 散度约束下优化奖励
- **理论保证**：DPO 的最优策略满足 $\pi^* \propto \pi_{ref} \cdot \exp(r^*/\beta)$

### 2.4 Beta 参数的作用

| β 值 | 效果 |
|------|------|
| β → 0 | 退化为最大 margin 分类器，忽略 SFT 先验 |
| β → ∞ | 退化为 SFT 损失，几乎不对齐 |
| β = 0.1（推荐）| 适中对齐强度，兼顾 SFT 质量与偏好拟合 |

---

## 3. 数据构造

### 3.1 偏好数据来源

从 step11 的 Alpaca 风格指令数据（389 条）自动构造：

```python
# make_preference_data.py
# 策略：truncate(截断到30%) / repeat(重复开头) / shuffle(打乱字符)
# chosen = 原始 gold output
# rejected = 经过确定性扰动后的 output
```

### 3.2 Prompt 模板

复用 step11 的 `InstructionSample.prompt`：

```
{instruction}

输入：{input}

输出：
```

完整序列 = `prompt + response`，训练时 **仅对 completion tokens 计算损失**（prompt tokens mask 掉）。

### 3.3 生成命令

```bash
cd step13
CUDA_VISIBLE_DEVICES="" ../.env/bin/python make_preference_data.py --check
CUDA_VISIBLE_DEVICES="" ../.env/bin/python make_preference_data.py --limit 400
```

---

## 4. Reward Model 训练

### 4.1 架构

```
DecoderOnlyLM（可选：--sft-checkpoint 从 step11 初始化）
    │
    └── 取最后一个非 pad token 的 hidden state
            │
            └── Linear(d_model, 1)  ← 新增标量头
                    │
                    v
                reward (B,)
```

> 注：默认从头训练；传入 `--sft-checkpoint ../step11/checkpoints/latest.pt`
> 可复用 SFT 的 backbone。下文 0.881 的准确率是**从头训练**的结果。

### 4.2 损失函数

$$\mathcal{L} = -\text{logsigmoid}(r_{\text{chosen}} - r_{\text{rejected}})$$

### 4.3 训练命令

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python train_rm.py \
    --epochs 3 \
    --batch-size 8 \
    --lr 1e-3 \
    --device cpu \
    --max-samples 400
```

**预期结果**：
- 389 对数据，3 epoch，CPU ~70s
- Val accuracy: **0.881**（chosen reward > rejected reward 的比例）

---

## 5. DPO 训练

### 5.1 架构

```
Policy Model π_θ  ← 来自 SFT checkpoint（可训练）
Reference Model π_ref ← π_θ 的副本（冻结）

输入：prompt + chosen / prompt + rejected
Mask：仅对 prompt_len 之后的 token 计算 log-prob
```

### 5.2 关键细节

1. **Prompt masking**：只对 completion 部分计算 log-prob。实现上，completion 的第一个 token 由 prompt 最后一个位置预测，因此 mask 从 `prompt_len - 1` 开始（不是 `prompt_len`）
2. **Reference 冻结**：`ref_model.requires_grad_(False)` + `eval()`，不产生梯度（仍占用一份权重显存）
3. **Logprob 归一化**：按 completion token 数量取平均，避免长度偏置（见 §2.2 说明）
4. **policy 初始化**：通过 `--sft-checkpoint` 加载 step11 的 LoRA SFT 权重；不传则从头训练

### 5.3 训练命令

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python dpo_train.py \
    --sft-checkpoint ../step11/checkpoints/latest.pt \
    --beta 0.1 \
    --epochs 2 \
    --max-steps 120 \
    --batch-size 4 \
    --lr 5e-5 \
    --device cpu
```

**预期结果（实测）**：
- 120 steps CPU ~60s
- Loss：`0.694 → 0.678`（从 ln2 缓慢下降）
- Implicit reward margin：从 ~0 升到 **+0.29**（chosen 的 log-prob 超过 rejected）
- 前 30 步 margin 在 0 附近波动属正常；持续为负说明 β 或 lr 需要调整

---

## 6. 评估 Win Rate

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python evaluate_winrate.py \
    --policy-checkpoint checkpoints/dpo.pt \
    --baseline-checkpoint ../step11/checkpoints/latest.pt \
    --rm-checkpoint checkpoints/rm.pt
```

**评分规则**：
- `format_score`：包含 "输出：" 结构或非空
- `keyword_overlap`：词级 Jaccard 相似度（权重 0.4）
- `length_score`：长度合理性（权重 0.3）

**实测（10 条，tiny 模型）**：Policy 0 胜 / Baseline 0 胜 / **10 平**，双方平均分 0.526。
这是预期结果：3.1M 模型 + 120 步 DPO 不足以改变贪心解码输出，
规则评分器也无法区分。**要看真实提升需要更大模型、更多偏好数据和更长的 DPO 训练**。

---

## 7. DPO vs SFT 对比

| 维度 | SFT | DPO |
|------|-----|-----|
| 训练目标 | 下一个 token 预测 | 偏好排序 |
| 所需数据 | (prompt, response) | (prompt, chosen, rejected) |
| 是否需要 RM | 否 | 否（隐式） |
| 是否需要 RL | 否 | 否 |
| 模式崩溃风险 | 低 | 需调 β |
| 对齐强度 | 弱 | 可控（通过 β）|

---

## 8. 常见失败模式

### 8.1 Reward Hacking
RM 过度拟合训练数据，给"看起来像正确答案"的回复高分，但不一定真正有用。
**对策**：用 held-out 数据评估 win rate，不要只看训练集 accuracy。

### 8.2 β 过大 / 过小
- β 过小：模型过度偏离 SFT，可能生成无意义内容
- β 过大：几乎等同于 SFT，对齐效果不明显
**建议**：从 0.1 开始调参。

### 8.3 长度偏置
Longer outputs 往往有更高的 log-prob（更多 token 累加），导致模型偏向长回复。
**本实现已采用 per-token 平均 log-prob**；若改回 sum，可复现 margin 剧烈震荡的现象。

### 8.4 偏好数据质量差
若 rejected 与 chosen 差异太小（如只是字符打乱），模型难以学习 meaningful preference。
**对策**：确保 rejected 在语义上明显劣于 chosen。

---

## 9. 局限与思考题

1. **数据依赖**：DPO 的偏好数据质量直接决定最终效果。如果 chosen/rejected 标注噪声大怎么办？
2. **单奖励模型**：本实现只用一个标量 RM。能否引入多个奖励信号（格式、事实性、安全性）？
3. **β 敏感性**：为什么 β=0.1 是经验值？不同任务需要不同的 β 吗？
4. **Reference 选择**：reference model 必须初始化自 SFT checkpoint 吗？用随机初始化会有什么后果？
5. **扩展性**：当前用字符级 tokenizer，DPO 序列长度 256（RM 为 128）。扩展到 BPE tokenizer 和更长序列时，memory 瓶颈在哪里？
6. **在线 DPO**：本实现用静态偏好数据。如果能在线生成新的 rejected samples（用当前 policy 采样），效果会如何变化？

---

## 10. 文件说明

| 文件 | 功能 |
|------|------|
| `make_preference_data.py` | 从 step11 JSONL 构造偏好数据 |
| `reward_model.py` | RewardModel 类（DecoderOnlyLM + 标量头） |
| `train_rm.py` | Bradley-Terry 损失训练 RM |
| `dpo_train.py` | DPO 损失训练策略模型（length-normalized） |
| `evaluate_winrate.py` | 规则评分 + win rate 统计 |
| `_step11.py` | 按文件路径加载 step11 模块，避免与 step12/model.py 冲突 |
| `data/preferences.jsonl` | 生成的偏好数据集（gitignored） |
| `checkpoints/rm.pt` | 训练好的 Reward Model（gitignored） |
| `checkpoints/dpo.pt` | 训练好的 DPO 策略模型（gitignored） |
| `results/rm.json` / `dpo.json` / `winrate.json` | 训练与评估日志 |
