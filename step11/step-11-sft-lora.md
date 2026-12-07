# Step 11：指令微调（SFT）+ LoRA 低秩适配

## 学习目标

- 理解 Decoder-only 因果语言模型（Causal LM）的架构设计
- 掌握 LoRA（Low-Rank Adaptation）低秩适配的原理与实现
- 完成从数据加载 → 分词 → 训练 → 推理的完整 SFT 流程
- 对比 LoRA 微调与全参数微调的参数效率和训练效果

## 前置条件

- 已完成 Step 01–10，熟悉 Transformer 基础架构和训练流程
- PyTorch 2.0+（支持 `F.scaled_dot_product_attention` 和 `is_causal=True`）
- 复用 Step 09 的 SimpleTokenizer 概念

## 总览

| 组件 | 说明 |
|------|------|
| `model.py` | Decoder-only LM + LoRALinear + RoPE 位置编码 |
| `sft_lora.py` | 完整训练脚本：数据加载、tokenizer 训练、训练循环、检查点 |
| `sft_lora-explain.py` | 教学版：详细中文注释解释每个概念 |
| `prepare_data.py` | 重建指令数据集（可选，先运行 `python prepare_data.py --expand 330`） |
| `data/alpaca_style.jsonl` | Alpaca 风格指令数据集（字符级 tokenizer） |
| `step-11-sft-lora.md` | 本教程文档 |

---

## 1. 为什么需要 LoRA？

### 1.1 大模型微调的挑战

训练一个大语言模型（如 LLaMA-70B）需要 700 亿参数，全参数微调需要：
- 数百 GB 显存
- 数天训练时间
- 昂贵的 GPU 集群

### 1.2 LoRA 的核心思想

**冻结**预训练模型的绝大部分参数，只训练两个**低秩矩阵** A 和 B：

```
原始线性层: y = Wx,  W ∈ R^(d×k)
LoRA 修正:  y = Wx + (α/r) * B(Ax),  B∈R^(d×r), A∈R^(r×k), r≪min(d,k)
```

以 LLaMA-7B 为例：
- 全参数微调：需要训练 7B 个参数
- LoRA (r=8)：只需训练约 0.1% 的参数（~7M vs 7B）

### 1.3 为什么 LoRA 有效？

**秩低下假设（Low-Rank Hypothesis）**：模型微调时，权重更新量 ΔW 的秩很低。

换句话说，微调只需要在少数几个「方向」上调整权重，而不是在所有方向上同时调整。

---

## 2. Decoder-only 语言模型

### 2.1 架构对比

| 架构类型 | 注意力方向 | 典型用途 |
|----------|-----------|----------|
| Encoder-only (BERT) | 双向 | 分类、NER、问答 |
| Encoder-Decoder (T5) | 双向 + 因果 | 翻译、摘要 |
| **Decoder-only (GPT)** | **单向（因果）** | **文本生成、指令跟随** |

Step 11 采用 **Decoder-only** 架构，因为：
1. 所有现代大语言模型（GPT、LLaMA、ChatGLM）都使用这种架构
2. 因果注意力天然适合自回归生成
3. 通过指令微调，可以实现指令跟随能力

### 2.2 字符级 Tokenizer

本步骤使用**字符级 tokenizer**（非 BPE），将每个汉字/字母视为一个 token。
这对于教学场景足够，且避免了 BPE 训练的成本。

### 2.2 因果自注意力（Causal Self-Attention）

核心约束：**每个 token 只能看到它之前的 token**。

```python
# PyTorch 2.x 的简洁写法
attn_output = F.scaled_dot_product_attention(
    q, k, v,
    dropout_p=0.0,
    is_causal=True  # ← 自动施加下三角掩码
)
```

`is_causal=True` 等价于手动构造下三角掩码：
```
[1 0 0 0]
[1 1 0 0]
[1 1 1 0]
[1 1 1 1]
```

### 2.3 RoPE 位置编码

Rotary Position Embedding 将位置信息编码为**旋转矩阵**：

```
pos_emb(i) = [cos(iθ), -sin(iθ)]
             [sin(iθ),  cos(iθ)]
```

优势：
- 外推性好：训练时看到的序列长度为 256，推理时可以生成更长的序列
- 相对位置感知：注意力计算只依赖于 token 之间的相对距离

### 2.4 SwiGLU 激活函数

相比传统 GELU，SwiGLU 在多个现代模型中表现更好：

```
SwiGLU(x) = Swish(xW + b) ⊗ (xV + c)
          = (xW + b) · σ(xW + b) ⊗ (xV + c)
```

其中 σ 是 SiLU 激活函数，⊗ 是逐元素乘法。

---

## 3. 训练流程详解

### 3.1 数据格式（Alpaca 风格）

```json
{"instruction": "将以下句子翻译成英语：今天天气真好", "input": "", "output": "The weather is really nice today."}
{"instruction": "总结以下段落", "input": "AI 是...", "output": "该段落介绍了..."}
```

每条样本包含：
- **instruction**：用户指令
- **input**：附加输入（可选）
- **output**：期望输出

### 3.2 教师强制（Teacher Forcing）

训练时，我们将指令和答案拼接成完整文本：

```
完整文本: [bos] 翻译为英语 [tok1] [tok2] [eos] The weather is nice [eos]
```

然后让模型学习：看到前面的 token，预测下一个 token。

```
输入:  [bos] 翻译为英语 [tok1] [tok2]
目标:  翻译为英语 [tok1] [tok2] [eos]
```

这就是「教师强制」—— 训练时模型总是看到正确的上一个 token，就像老师手把手教一样。

### 3.3 损失计算

```python
# 前向传播
logits = model(input_ids)  # (B, T, vocab_size)

# 左移 logits 和 labels
logits_shifted = logits[:, :-1, :]  # 去掉最后一个位置的输出
labels_shifted = input_ids[:, 1:]   # 去掉第一个位置的标签

# 交叉熵损失，忽略 padding
loss = F.cross_entropy(
    logits_shifted.view(-1, vocab_size),
    labels_shifted.view(-1),
    ignore_index=0  # padding token 的 ID 为 0
)
```

### 3.4 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| d_model | 256 | 隐藏层维度 |
| n_heads | 8 | 注意力头数 |
| n_layers | 4 | Transformer 层数 |
| vocab_size | 0 | 词汇表大小（0=自动对齐到8的倍数） |
| lora_rank | 4 | LoRA 低秩维度 |
| lora_alpha | 8.0 | LoRA 缩放因子 |
| epochs | 20 | 训练轮数 |
| batch_size | 4 | 批次大小 |
| lr | 1e-3 | 学习率 |

**总参数量**：约 4.3M（LoRA 模式下可训练参数约 24.6K，占 0.57%）

---

## 4. 代码结构

### 4.1 model.py

```
DecoderOnlyLMConfig    → 数据类配置（frozen + slots）
LoRALinear             → LoRA 低秩适配线性层
CausalSelfAttention    → 因果自注意力（RoPE + SDPA）
DecoderBlock           → Transformer 解码块（预归一化 + SwiGLU）
DecoderOnlyLM          → 完整语言模型（嵌入 + 解码块 + LM head）
```

### 4.2 sft_lora.py

```
SimpleTokenizer        → 字符级分词器（train → encode → decode）
InstructionSample      → 单条指令样本（prompt/full_text 属性）
InstructionDataset     → PyTorch Dataset（JSONL 加载 + 编码 + padding）
TrainConfig            → 训练配置（dataclass）
Trainer                → 训练器（训练循环 + 检查点 + 学习率调度）
```

### 4.3 关键类方法

**Trainer.train()** 的流程：
```
for epoch in range(epochs):
    for batch in dataloader:
        logits = model(batch["input_ids"])       # 前向传播
        loss = compute_loss(logits, batch["labels"])  # teacher forcing
        loss.backward()                          # 反向传播
        clip_gradients()                         # 梯度裁剪
        optimizer.step()                         # 参数更新
        scheduler.step()                         # 学习率调整
```

---

## 5. 运行指南

### 5.1 准备数据（可选）

```bash
cd step11
python prepare_data.py --expand 330
```

### 5.2 基础训练（LoRA 微调）

```bash
cd step11
python sft_lora.py --epochs 20 --batch-size 4 --lr 1e-3 --lora-rank 4
```

预期输出（第一次运行，CPU，1 epoch 示例）：
```
[1/4] 训练 Tokenizer...
[Tokenizer] 字符级分词器: 词汇表大小 = 1064
[Tokenizer] 实际词汇表大小: 1064 → 对齐到 1064

[2/4] 加载数据集...
[Dataset] 加载了 389 条指令样本

[3/4] 初始化模型和训练器...
============================================================
模型配置:
  d_model=256, n_heads=8, n_layers=4
  vocab_size=1064, max_seq_len=256
  总参数量: 4,303,360
  可训练参数量: 24,576
  LoRA 可训练比例: 0.57%
============================================================

[Optimizer] 仅优化 LoRA 参数 (24 个参数组)

[4/4] 开始训练...

开始训练: 1 epochs, batch_size=2
学习率: 0.001, LoRA: 启用

Epoch   1/1 | Loss: 3.3999 | LR: 0.000100 | Time: 9.3s | Best: 3.3999 ✓ 新最优
[Checkpoint] 已保存到: checkpoints/latest.pt

训练完成！最终 Loss: 3.3999
```

### 5.2 全参数微调（禁用 LoRA）

```bash
python sft_lora.py --epochs 20 --batch-size 4 --no-lora
```

### 5.3 从检查点恢复训练

```bash
python sft_lora.py --epochs 40 --batch-size 4 --resume checkpoints/latest.pt
```

### 5.4 训练后推理评估

```bash
python sft_lora.py --epochs 20 --batch-size 4 --eval-after-train
```

### 5.5 导出合并后的模型

LoRA 训练只保存低秩分支。推理前可以把 LoRA 折叠进 `W_q/W_k/W_v`：

```bash
python export.py --checkpoint checkpoints/latest.pt --output checkpoints/merged.pt --check
```

`--check` 会在折叠前后各跑一次前向，要求 `max|Δlogits| < 1e-4`。
实测：参数量 `4,303,360 → 3,492,352`，`max|Δlogits| = 5.2e-06`。

> 注意：LoRA 必须在 **RoPE 之前**叠加（`q = (W_q + ΔW_q)x` 后再旋转）。
> 若先做 RoPE 再加 LoRA，LoRA 输出会绕过位置编码，既不符合数学定义，也无法在推理时折叠。

### 5.6 评估（PPL + LoRA/全参对比）

```bash
# 评估单个 checkpoint（默认取数据集最后 10% 作为评估集）
python evaluate.py --checkpoint checkpoints/latest.pt --device cpu

# 对比 LoRA 与全参数微调
python sft_lora.py --epochs 20 --no-lora --checkpoint-dir checkpoints/full
python evaluate.py \
  --checkpoint checkpoints/latest.pt \
  --baseline-checkpoint checkpoints/full/latest.pt \
  --out results/eval.json
```

输出内容：

| 指标 | 说明 |
|------|------|
| `total_params` | 模型总参数量 |
| `trainable_params` | 实际参与训练的参数量（LoRA 模式只计 A/B） |
| `eval_loss` | 评估集交叉熵（忽略 pad） |
| `eval_ppl` | `exp(eval_loss)` |
| `tokens_per_sec` | 评估吞吐 |
| `samples` | 固定 prompt 的贪心生成 |

实测（LoRA，1 epoch）：`loss=2.60, ppl=13.5`，可训练参数 `24,576`。

---

## 6. 实验建议

### 6.1 消融实验

尝试以下配置对比效果：

| 实验 | lora_rank | lora_alpha | 预期效果 |
|------|-----------|------------|----------|
| 基准 | 4 | 8.0 | 基线性能 |
| 更大秩 | 16 | 32.0 | 更多参数，可能过拟合 |
| 更小秩 | 2 | 4.0 | 更少参数，可能欠拟合 |
| 全参数 | N/A | N/A | 最多参数，最慢 |

### 6.2 学习率搜索

```bash
python sft_lora.py --lr 1e-4    # 较小学习率
python sft_lora.py --lr 1e-2    # 较大学习率
```

### 6.3 数据规模影响

尝试使用更少的训练样本（修改 `data/alpaca_style.jsonl`），观察模型性能如何随数据量变化。

---

## 7. 核心概念总结

| 概念 | 一句话解释 |
|------|-----------|
| **Decoder-only** | 单向注意力，每个 token 只看前面的 token |
| **LoRA** | 冻结基座权重，只训练低秩矩阵 A 和 B |
| **Teacher Forcing** | 训练时用真实标签作为模型输入 |
| **RoPE** | 用旋转矩阵编码位置信息，支持相对位置感知 |
| **SDPA** | PyTorch 的高效注意力实现，`is_causal=True` 自动施加掩码 |
| **SwiGLU** | 门控线性单元，现代 LLM 常用的激活函数 |
| **Checkpoints** | 保存模型状态，支持中断恢复和后续推理 |

---

## 8. 下一步

完成 Step 11 后，你已经掌握了：
1. ✅ 从 MLP 到 Vision Transformer 的完整深度学习架构
2. ✅ 分布式训练（DDP）和大规模训练工程（AMP/FSDP）
3. ✅ 数据工程和 tokenizer 训练
4. ✅ **因果语言模型 + LoRA 指令微调**

接下来的进阶方向：
- **RLHF**：用人类反馈强化学习对齐模型输出
- **DPO**：直接偏好优化，比 RLHF 更简单的对齐方法
- **多模态**：将视觉编码器与语言模型结合
- **扩散模型**：学习图像生成

---

## 附录：常见问题

### Q: 为什么 LoRA 要零初始化 B 矩阵？

如果 B 初始化为随机值，初始的 ΔW = B@A 不为零，会改变模型的初始行为，可能导致训练不稳定。零初始化确保 ΔW = 0，前向传播等价于原始模型。

### Q: 为什么只给 Q/K/V 加 LoRA，不给 FFN 加？

实验表明，给 Q/K/V 加 LoRA 就能获得大部分性能提升。FFN 层已经有很强的表示能力，加 LoRA 的收益相对较小。

### Q: 训练完成后如何保存合并后的模型？

可以使用 `LoRALinear.merge_and_unload()` 将 LoRA 参数合并回基座权重，然后保存合并后的模型。这样可以减少推理时的计算开销。

### Q: 这个模型能用来做什么？

虽然这是一个教学用的小模型（4.3M 参数），但它展示了完整 SFT + LoRA 流程。在实际应用中，你可以：
1. 用更大的模型（如 LLaMA-7B）
2. 用更多数据（百万级指令）
3. 用更强的硬件（多 GPU）
4. 重复相同的训练流程

---

## 数学视角：LoRA 为什么只训一小块

![lowrank](../docs/figures/03-low-rank-lora.png)

- **原理**：`W = UΣVᵀ`；若谱快速衰减，`W ≈ U_rΣ_rV_rᵀ`，即秩 r 的低秩近似。
- **几何**：前若干奇异值占据大部分能量；rank-r 重构误差随 r 迅速下降。
- **应用**：`model.py` 的 `LoRALinear`（ΔW = BA，r 远小于 d）。
- **边界**：真实权重谱比示意更平；**不要**用这张图论证"r=8 一定够"，它只解释机制。
