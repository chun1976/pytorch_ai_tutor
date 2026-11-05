# Step 14：PPO & GRPO 强化学习微调（RLHF）

## 1. 背景：RLHF 三阶段

| 阶段 | 方法 | 说明 |
|------|------|------|
| SFT | 监督微调 | 用高质量指令数据训练模型，得到初始策略 $\pi_\theta$ |
| 奖励模型 | Reward Model | 训练一个判别模型 $R_\phi(x,y)$ 评估回复质量 |
| 策略优化 | **PPO / GRPO** | 用奖励信号进一步对齐模型输出 |

本 Step 聚焦第三阶段：如何在 SFT 模型基础上，用 **PPO（Proximal Policy Optimization）** 或 **GRPO（Group Relative Policy Optimization）** 进行在线强化学习微调。

> **注意**：本实现使用 CPU 可运行的超小模型（~3.5M 参数），目的是理解算法原理而非复现真实 RLHF 规模。

---

## 2. PPO 算法

### 2.1 核心组件

- **Policy $\pi_\theta$**：可训练的 DecoderOnlyLM（可从 SFT checkpoint 初始化）
- **Value Network $V_\psi$**：独立的标量头（与 policy 共享 backbone 架构但不共享参数），输出每个 token 位置的 value
- **Reference $\pi_{\text{ref}}$**：冻结的 policy 初始副本，用于 KL 惩罚

### 2.2 PPO 目标函数

$$
\mathcal{L}^{\text{PPO}} = \mathbb{E}\left[
-\min\left(r_t(\theta) \cdot A_t, \; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \cdot A_t\right)
\right] + c_1 \mathcal{L}^{\text{VF}} + c_2 \cdot \widehat{KL}
$$

其中：
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ 是 **importance ratio**
- $A_t$ 是 **GAE（Generalized Advantage Estimation）** 计算的 advantage：
  $$
  A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}, \quad
  \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
  $$
- $\mathcal{L}^{\text{VF}} = (V(s_t) - R_t)^2$ 是 value loss（$R_t$ 是 GAE return）
- $\widehat{KL} = (\bar{r} - 1) - \log(\bar{r})$ 是 **k3 估计器**（$\bar{r}$ 是 mean ratio）

### 2.3 本实现的 GAE 计算流程

```
1. 采样 prompt batch → rollout → 得到序列 [prompt + response]
2. 计算 rewards（rule / length / RM）
3. 计算 policy logprobs 和 ref logprobs → importance ratio
4. Value net 输出 (B,T) → GAE → advantages (B,T) → returns (B,T)
5. 对 completion 位置求平均得到 per-sample advantage 和 return
6. PPO clip surrogate + value loss + KL penalty → backward → step
```

---

## 3. GRPO 算法

### 3.1 与 PPO 的关键区别

| 特性 | PPO | GRPO |
|------|-----|------|
| Value Network | ✅ 有（独立训练） | ❌ 无 |
| Advantage 计算 | GAE（时序差分） | Group-relative（组内归一化） |
| 计算开销 | 高（需维护 value net） | 低（仅需 policy） |
| 适合场景 | 小规模精调 | 大规模训练（DeepSeek-R1 风格） |

### 3.2 GRPO Advantage

对每个 prompt 采样 $G$ 个响应 $\{y_i\}_{i=1}^{G}$，计算组内奖励均值和标准差：

$$
A_i = \frac{r_i - \frac{1}{G}\sum_{j=1}^{G} r_j}{\sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \bar{r})^2} + \epsilon}
$$

- 优势天然均值 ≈ 0、标准差 ≈ 1
- 相同奖励 → 优势全为 0（无更新）
- Loss 仅含 PPO clip + KL 惩罚，无 value loss

### 3.3 GRPO Loss

$$
\mathcal{L}^{\text{GRPO}} = -\mathbb{E}\left[\min\left(r_t(\theta) \cdot A_t, \; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \cdot A_t\right)\right] + \beta \cdot \widehat{KL}
$$

---

## 4. 奖励函数

### 4.1 RuleReward（规则奖励）

组合三个子评分（加权归一化）：

| 子评分 | 权重 | 计算方式 |
|--------|------|----------|
| format_score | 30% | 非空 + 无 8+ 字符循环 + 合理结尾 |
| keyword_score | 50% | 与 reference（chosen 文本）的 Jaccard 二元组重叠 |
| length_score | 20% | 5~120 字符范围内线性衰减 |

### 4.2 LengthHackReward（奖励黑客演示）

故意返回 `min(len(response)/50, 1.0)`，用于演示 **reward hacking** 现象：模型学会刷长度而非提升质量。

### 4.3 RMReward（可选）

包装 step13 的 `RewardModel`，若 checkpoint 不可用则自动回退到 RuleReward。

---

## 5. 运行命令与实测数字

> **运行设备**：PPO/GRPO 建议云端 GPU（**≥8GB 显存**）；本文数字为 CPU smoke 基线。

> **注意**：本环境 cuDNN 损坏，必须设置 `CUDA_VISIBLE_DEVICES=""`。部分系统需要 `-u` 参数禁用 Python 输出缓冲才能看到实时日志。

### 5.1 PPO 训练（rule reward）

```bash
cd step14
CUDA_VISIBLE_DEVICES="" ../.env/bin/python -u ppo_train.py --steps 40 --device cpu
```

**实测结果（CPU，step11 SFT 初始化，4.3M 参数）**：
- 耗时：**48.1s**（40 steps，k_epochs=2）
- 初始 mean_reward：**0.5000** → 最终 mean_reward：**0.5000**
- 最终 approx_kl：0.0174（相对 ref 的漂移很小）
- 最终 entropy：6.7163（step 20 时一度降到 2.19，随后回升）

> **为什么 reward 不涨？** 规则奖励 = 0.3×格式 + 0.5×关键词重叠 + 0.2×长度。
> 这个 4.3M 字符级模型生成的回复基本不含参考文本的关键词，
> 关键词项恒为 0；格式与长度项也接近饱和 → reward 卡在 0.5。
> 这是**模型能力**限制，不是 PPO 实现错误（见下方 KL/entropy 与测试）。

### 5.2 GRPO 训练（rule reward）

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python -u grpo_train.py --steps 20 --device cpu
```

**实测结果**：
- 耗时：**73.4s**（20 steps，每组采样 4 条）
- 初始 mean_reward：**0.4625** → 最终 mean_reward：**0.4625**
- 最终 approx_kl：0.0054
- 最终 entropy：6.6374

### 5.3 Reward Hacking 实验（length reward）

```bash
CUDA_VISIBLE_DEVICES="" ../.env/bin/python -u ppo_train.py --steps 10 --reward length --device cpu
```

**实测结果**：
- 初始 mean_reward：0.1200 → 最终 mean_reward：0.1100
- 最终 approx_kl：-0.0080

> **重要修正**：在固定 `max_new_tokens=24` 的设定下，生成长度恒定，
> length reward 不会随训练增长，因此本实验**无法**复现「模型越写越长」的现象。
> 要真正演示 reward hacking，需要可变生成长度（例如遇到 `<eos>` 提前停止），
> 这留作扩展练习。当前结果只能说明：奖励函数设计不当不会自动产生 hacking，
> 还需要策略有改变该奖励维度的自由度。

---

## 6. 文件结构

```
step14/
├── _step11.py          # importlib-by-path 加载 step11（避免与 step12/model.py 冲突）
├── _step13.py          # importlib-by-path 加载 step13/reward_model.py
├── rewards.py          # RuleReward、LengthHackReward、RMReward、compute_rewards
├── rollout.py          # sample_responses、sequence_logprobs、compute_gae
├── ppo_train.py        # PPO 训练入口（含 ValueHead）
├── grpo_train.py       # GRPO 训练入口（无 value net）
├── value_head.py       # ValueHead 模块（独立文件）
├── requirements.txt    # torch>=2.0, numpy
├── step-14-ppo-grpo.md # 本教程文档
├── results/
│   ├── ppo.json        # PPO 训练日志
│   └── grpo.json       # GRPO 训练日志
└── checkpoints/        # （训练时创建）
```

---

## 7. 常见失败模式

### 7.1 KL 爆炸

- **症状**：approx_kl 持续增长，超过 0.1~0.2
- **原因**：kl_coef 太小或 lr 太大
- **修复**：增大 `--kl-coef`（如 0.1→0.5）或减小 `--lr`

### 7.2 Advantage 全零

- **症状**：policy_loss ≈ 0，参数不更新
- **原因**：组内所有奖励相同（GRPO）或 GAE 计算的 advantage 接近 0
- **修复**：增加 group_size（更多采样 → 更多奖励方差）或使用更有区分度的奖励函数

### 7.3 Entropy Collapse

- **症状**：entropy 快速下降到接近 0
- **原因**：reward signal 太强，模型过度集中到单一输出模式
- **修复**：增大 entropy bonus 或降低 lr

### 7.4 奖励饱和（本实验实际遇到）

- **症状**：mean_reward 长期不变（如恒为 0.5 或 0.4625）
- **原因**：奖励函数的某一项对当前模型恒为 0（如关键词重叠），
  其余项（格式/长度）已经饱和，策略没有可优化的维度
- **修复**：换用有区分度的奖励（RM 分数、任务正确性）、提高模型能力，
  或检查生成是否被固定长度截断

### 7.4 Reward Hacking

- **症状**：reward 数值上升但回复质量下降（如不断重复、无意义拉长）
- **原因**：奖励函数有漏洞可被 exploit
- **修复**：使用更 robust 的奖励（如结合 RM + rule），或增加 KL 惩罚

---

## 8. 思考题

1. **为什么 GRPO 在 DeepSeek-R1 中被优先选用而不是 PPO？** 从计算开销和 scaling 角度分析。

2. **GAE 的 $\lambda$ 参数如何影响 advantage 的偏差-方差权衡？** 当 $\lambda=0$ 和 $\lambda=1$ 时分别对应什么估计器？

3. **PPO 的 clip 机制为什么能防止 policy 更新过大？** 如果去掉 clip（即直接用 ratio * advantage），会出现什么问题？

4. **k3 KL 估计器 $\widehat{KL} = (\bar{r}-1) - \log(\bar{r})$ 为什么总是非负？** 这与 Jensen 不等式有什么关系？

5. **在 GRPO 中，如果某个 prompt 的所有 G 个回复获得完全相同的奖励，该 prompt 对训练是否有贡献？** 为什么？

6. **RuleReward 的 keyword_score 使用 Jaccard 二元组重叠而非词级重叠，这对中文文本有什么优势？**

7. **如果要用本框架训练一个真正的中文指令跟随模型，你需要做哪些改动？**（从数据、模型规模、奖励函数三个角度分析）

---

## 9. 验证测试

```bash
cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step14_rl.py -q
```

**实测**：29 passed（22 项功能测试 + 7 项回归测试）

回归测试对应 commit `12a4841` 修复的 5 个 bug，在修复前的代码上会失败：

- `sample_responses` 只返回 completion（不含 prompt）
- 解码文本不含 prompt
- 奖励随 completion 内容变化
- GAE 在 `mask=0` 位置不计入 next value（旧实现 `adv[1]=1.8`，正确值 `0.8`）
- KL 使用 policy vs reference（扰动 policy 后 `kl_ref != 0`）
- PPO/GRPO 在 `k_epochs=2` 时不复用计算图
