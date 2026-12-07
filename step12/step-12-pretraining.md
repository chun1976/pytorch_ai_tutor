# Step 12：GPT 预训练

## 学习目标

- 掌握解码器型（Decoder-only）语言模型的完整架构
- 理解 RMSNorm、GQA（Grouped-Query Attention）、门控 SwiGLU、RoPE 等关键技术
- 实现从数据准备到模型训练的完整流水线
- 学习训练稳定性技巧：warmup/cosine、梯度裁剪、z-loss、loss spike 回滚

## 前置条件

完成 Step 11（SFT + LoRA），熟悉 PyTorch 基础。建议先理解 Transformer 自注意力机制（Step 3/5）和词元化（Step 9/12 tokenizer）。

## 与 Step 11 的区别

| 维度 | Step 11（SFT + LoRA） | Step 12（预训练） |
|------|----------------------|------------------|
| 目标 | 让模型学会遵循指令 | 从大规模语料中学习通用语言能力 |
| 数据 | 结构化指令对（instruction-input-output） | 纯文本语料（句子/段落） |
| 模型 | 小型 LM + LoRA 适配 | 完整 GPT，全参数训练 |
| 任务 | 指令跟随、对话 | 下一词预测（Next-Token Prediction） |
| 规模 | ~4.3M 参数 | tiny ~3.1M / small ~9.8M / base ~22.3M |

## 模型架构

### 整体结构

```
input_ids → Embedding → Dropout → [DecoderBlock] × N → RMSNorm → LM Head → logits
```

每个 DecoderBlock：
```
x = x + Attn(LN1(x))
x = x + FFN(LN2(x))
```
（预归一化 Pre-Norm 残差连接）

### RMSNorm

相比 LayerNorm，RMSNorm 去掉均值中心化，只保留均方根归一化：

$$y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{j=1}^{n}x_j^2 + \epsilon}} \cdot \gamma_i$$

其中 $\gamma$ 是可学习标量参数。相比 LayerNorm 少一个可学习偏置，计算更轻量，在 LLaMA 中被广泛验证有效。

代码位置：`step12/model.py` → `RMSNorm`

### GQA（Grouped-Query Attention）

传统 MHA（Multi-Head Attention）中，Q/K/V 头数相同（如各 8 头）。GQA 减少 K/V 头数，让多个 Q 头共享同一组 K/V 头：

```
n_heads = 8, n_kv_heads = 4  →  每个 KV 组被 2 个 Q 头共享
n_heads = 16, n_kv_heads = 8 →  每个 KV 组被 2 个 Q 头共享
```

**K/V 扩展**：在计算注意力前，将 K/V 沿头维度重复 `n_heads / n_kv_heads` 次：

```python
if repeat_kvs > 1:
    k = k.repeat_interleave(repeat_kvs, dim=1)
    v = v.repeat_interleave(repeat_kvs, dim=1)
```

好处：推理时 KV Cache 显存占用减少（`n_kv_heads` 头而非 `n_heads` 头），加速解码；同时保持 Q 的表达能力不变。

代码位置：`step12/model.py` → `CausalSelfAttention`

### 门控 SwiGLU FFN

LLaMA 采用 SwiGLU 结构替代传统 FFN（`Linear → GELU → Linear`）：

$$\text{FFN}(x) = W_2\left(\text{SiLU}(W_1 x) \otimes W_3 x\right)$$

其中 $W_1, W_3 \in \mathbb{R}^{d_{ff} \times d}$，$W_2 \in \mathbb{R}^{d \times d_{ff}}$，$d_{ff} = \text{round}(8d/3/64) \times 64$（对齐到 64 的倍数）。

隐层维度按 LLaMA 约定自动计算：`round(8 * d_model / 3 / 64) * 64`。

代码位置：`step12/model.py` → `GatedSwiGLU`

### RoPE（Rotary Positional Encoding）

RoPE 将位置信息编码进 Q/K 向量的旋转角度中：

$$\text{RoPE}_p(x) = \exp(p \cdot \Theta) \cdot x, \quad \Theta_{2i} = -\Theta_{2i+1} = \theta_i, \quad \theta_i = 10000^{-2i/d}$$

旋转操作等价于对每对 $(x_{2i}, x_{2i+1})$ 做二维旋转：

$$x'_{2i} = x_{2i}\cos(p\theta_i) - x_{2i+1}\sin(p\theta_i)$$
$$x'_{2i+1} = x_{2i}\sin(p\theta_i) + x_{2i+1}\cos(p\theta_i)$$

优势：Q·K 的内积只依赖于位置差 $p-q$，天然满足平移不变性，外推能力优于绝对位置编码。

代码位置：`step12/model.py` → `CausalSelfAttention._build_rope_buffers` 和 `_apply_rope`

### 权重共享（Weight Tying）

嵌入层和 LM Head 共享同一组权重参数：

```python
if config.tie_weights:
    self.lm_head.weight = self.embed.weight  # 同一个 Parameter 对象
```

效果：参数量减少约 $2 \times d_{model} \times V$（V 为词汇表大小），对中小模型有一定帮助。

## 数据管线

### 流程

```
原始语料 → 清洗（过滤短行、Unicode 规范化） → 去重 → train/val split (98%/2%)
→ 重复补齐到目标字符数 → BPE Tokenizer 训练 → 文本编码
→ PackedDataset：文档间插入 <eos>，切成固定长度 seq_len 块
```

### 关键设计

1. **Split-before-repeat**：先分好 train/val，再各自重复，防止数据泄露
2. **BOS/EOS 包裹**：每个文档加上 `<bos>` 和 `<eos>` 标记
3. **Packing**：文档之间用 `<eos>` 连接，切成连续 `seq_len` 块，丢弃尾部不足一块的数据

### 训练命令

```bash
# 准备语料（约 20 万字符）
CUDA_VISIBLE_DEVICES="" python step12/prepare_corpus.py --chars 200000

# 训练 tokenizer
CUDA_VISIBLE_DEVICES="" python step12/tokenizer.py \
    --corpus step12/data/train.txt --vocab-size 1024 --out step12/data/tokenizer.json

# 运行预训练（tiny 模型，30 步）
CUDA_VISIBLE_DEVICES="" python step12/train_pretrain.py \
    --preset tiny --max-steps 30 --device cpu
```

## 训练稳定性

### 学习率调度

- Warmup 5% 步数：线性从 0 升到峰值 LR
- Cosine decay：余弦衰减到峰值 LR 的 10%
- AdamW 参数：betas=(0.9, 0.95)，weight_decay=0.1

### 梯度裁剪

全局梯度范数限制在 1.0，防止梯度爆炸。

### z-loss

惩罚 logsumexp 的过大值，鼓励 softmax 输出更"柔和"的分布：

```python
z_loss = weight * mean(logsumexp(logits)^2)
total_loss = ce_loss + z_loss   # weight = 1e-4
```

### Loss Spike 回滚

跟踪 EMA 滑动平均的 loss。如果某步 loss > 3×EMA（且已过 warmup 阶段），则：
1. 重新加载最近检查点
2. 学习率减半
3. 最多回滚 2 次

## 运行命令与预期输出

### 快速验证（30 步）

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python step12/train_pretrain.py \
    --preset tiny --max-steps 30 --device cpu
```

预期输出（前几步）：
```
Model: 256d-8h-4L, params=3,105,536, tying=True, norm=rmsnorm
Train chunks: 805, Val chunks: 634
  step     5  loss=7.2140  z=0.005196  lr=3.00e-05  gnorm=2.190  tok/s= 14480.1
  step    10  loss=6.9558  z=0.005181  lr=6.00e-05  gnorm=2.242  tok/s= 14073.2
  ...
  step    30  loss=5.9423  z=0.005089  lr=1.80e-04  gnorm=1.099  tok/s= 11154.5
    val_loss=5.6503  ppl=284.38
    ★ best model saved (val=5.6503)
    sample: The quick brown fox ...
[Epoch 1] step=30/30  loss=5.9423  lr=1.80e-04

Done. 30 steps. Results → step12/results/pretrain.json
```

### 完整训练（200 步）

```bash
CUDA_VISIBLE_DEVICES="" .env/bin/python step12/train_pretrain.py \
    --preset tiny --max-steps 200 --device cpu
```

200 步后预期（CPU 上约 90 秒）：
- Train loss: ~1.94（从初始 7.19 下降）
- Val loss: ~3.39，Perplexity ~29.7
- Tokens/sec: ~9,000–11,000
- Loss 曲线平滑下降，无 spike rollback

## 参数表

| Preset | d_model | n_heads | n_kv_heads | n_layers | vocab_size | 参数量 | 说明 |
|--------|---------|---------|------------|----------|------------|--------|------|
| tiny | 256 | 8 | 2 | 4 | 自动 | ~3.1M | 快速验证 |
| small | 384 | 12 | 4 | 6 | 自动 | ~9.8M | 中等规模 |
| base | 512 | 16 | 4 | 8 | 自动 | ~22.3M | 较大规模 |

## 消融实验建议

1. **RMSNorm vs LayerNorm**：对比两种归一化方式对收敛速度和最终 loss 的影响
2. **GQA vs MHA**：`--n-kv-heads 8`（tiny）退回 MHA，对比参数量与 tok/s
3. **Weight Tying vs 不共享**：`--no-tie`，观察参数量变化和训练效果
4. **z-loss 贡献**：注释掉 z-loss 项，对比 loss 曲线是否更平稳
5. **不同 learning rate**：3e-4 / 1e-3 / 3e-5，观察收敛速度

## 局限

- **语料重复**：本教程使用本地样本反复拼接，真实场景应避免重复
- **规模有限**：CPU 上 tiny 模型只能演示原理，无法真正"学会"语言
- **不能外推到大模型**：真实大模型训练需要分布式、混合精度、数据并行等工程优化
- **评估指标单一**：仅用 perplexity，缺少 MMLU/HumanEval 等综合能力评测

## 思考题

1. GQA 的 K/V 重复操作在内存访问上有什么代价？如何在 GPU 上高效实现？
2. 为什么 RoPE 比绝对位置编码有更好的外推能力？从 Q·K 内积的角度解释。
3. z-loss 的正则化效应从何而来？为什么它能缓解 logits 过尖锐的问题？
4. 梯度累积（grad_accum）如何模拟大 batch 效果？有效 batch size = ?
5. 如果训练过程中 loss 突然上升 10 倍，可能的原因有哪些？对应什么对策？
6. 权重共享（tie_weights）在多大规模的模型上仍然有效？为什么？
7. PackedDataset 中为什么要插入 `<eos>` token？如果省略会有什么影响？
8. Cosine decay 为什么要从 warmup 结束后开始？提前衰减有什么风险？

## 从预训练到指令微调（完整链路）

Step 12 不仅包含从零预训练，还完成了 **预训练 → 指令微调** 的完整链路。

### 两条训练路径

| 路径 | 说明 |
|------|------|
| **(A) 预训练 → SFT** | 先运行 `train_pretrain.py` 得到 `checkpoints/latest.pt`，再用 `sft_from_base.py --pretrained` 微调 |
| **(B) 随机初始化 SFT** | 用 `--from-scratch` 直接在一个随机初始化的 tiny 模型上做指令微调，作为消融实验对比 |

### 完整命令

```bash
# 1. 准备语料
python prepare_corpus.py --chars 200000

# 2. 训练 tokenizer
python tokenizer.py --corpus data/train.txt --vocab-size 1024 --out data/tokenizer.json

# 3. 预训练（路径 A 的前提）
python train_pretrain.py --preset tiny --max-steps 200 --device cpu

# 4a. 从预训练 checkpoint 做 SFT
python sft_from_base.py --pretrained checkpoints/latest.pt --max-steps 100 --device cpu

# 4b. 从随机初始化做 SFT（消融）
python sft_from_base.py --from-scratch --max-steps 100 --device cpu
```

### 实测结果（CPU, 100 步, batch=4）

| 指标 | 路径 A（预训练→SFT） | 路径 B（随机→SFT） |
|------|---------------------|-------------------|
| 训练前 Val Loss | 5.8588 | 7.1214 |
| 训练后 Val Loss | 4.7494 | 5.2629 |
| Val Loss 下降 | −1.1094 | −1.8585 |
| 耗时 | ~5.0s | ~4.4s |
| Tokens/sec | ~11,000 | ~11,000 |

路径 A 的初始 val loss 更低（预训练已学到语言分布），路径 B 的下降幅度更大（随机初始化有更多学习空间）。两种路径在 100 步后 val loss 均显著下降，路径 A 的最终 val loss 更优（4.75 vs 5.26），说明预训练为指令微调提供了更好的起点。

### 与其他步骤的关系

- **Step 11**：使用 LoRA 对已有解码器模型做指令微调（更高效，参数量更少）
- **Step 13**： Reward Model + DPO，基于偏好数据进一步优化
- **Step 15**：PTQ/GPTQ/QLoRA 量化，压缩微调后的模型用于部署

SFT 之后的进一步对齐（DPO/RLHF）和量化（PTQ/QLoRA）分别由 Step 13 和 Step 15 覆盖。

---

## 数学视角：温度、熵与交叉熵

![entropy](../docs/figures/04-entropy-temperature.png)

- **原理**：`H(p) = −Σ p log p`；`CE = −log p_true`；PPL = `exp(CE)`。
- **几何**：温度升高 → 分布更平、熵更高；`p_true→0` 时交叉熵发散，这是训练早期 loss 很大的原因。
- **应用**：训练目标的 CE + z-loss；采样温度；评估的 PPL/BPC 换算。
- **边界**：PPL 跨分词器不可比，必须换成 BPC；低 PPL 不等于好回答（Step 16 的口径问题）。
