# Step 10: Scaling Laws 与 Compute-Optimal 实验复现

## 10.1 学习目标

在本节中，我们将复现 AI 领域最重要的经验定律之一 —— **Scaling Laws（缩放定律）**。

具体来说，你将学会：

1. 理解 Kaplan et al. (2020) 和 Hoffmann et al. (2022, Chinchilla) 的核心发现
2. 设计并运行多组 scaling 实验，观察模型大小、数据量和算力之间的关系
3. 计算模型的参数量和 FLOPs，理解 compute-optimal 的含义
4. 绘制 Chinchilla 曲线，找到给定算力预算下的最优模型配置

## 10.2 背景知识

### 什么是 Scaling Laws？

Scaling Laws 描述的是：**随着模型大小、数据量和算力的增加，模型性能如何变化。**

2020 年，Kaplan 等人发表论文《Scaling Laws for Neural Language Models》，发现了一个惊人的规律：

> **模型的损失函数（Loss）随着参数量 N 和数据量 D 的增加，遵循幂律衰减。**

公式如下：

```
L(N, D) = a * N^(-α) + b * D^(-β) + L_∞
```

其中：
- `L` 是归一化的交叉熵损失
- `N` 是模型参数量
- `D` 是训练 token 数
- `a, b, α, β, L_∞` 是拟合得到的常数

### Chinchilla 的核心发现

2022 年，DeepMind 发表了著名的 Chinchilla 论文《Training Compute-Optimal Large Language Models》。他们的核心发现是：

> **对于固定的计算预算 C，存在最优的模型大小 N* 和数据量 D*。**

换句话说，如果你只有 10^23 FLOPs 的算力预算，你不应该：
- 只用它训练一个巨大的模型（数据不够，欠拟合）
- 也不应该只用它训练一个很小的模型（模型容量不够）

而应该找到**参数量和数据的最佳平衡点**。

Chinchilla 的经验法则是：

```
N ≈ C / (6 * D)
```

或者说，**模型大小和数据量应该以相同的速率增长**。

### 为什么 Scaling Laws 重要？

1. **节省算力**：知道在给定预算下如何分配资源
2. **指导硬件采购**：决定买多少 GPU、多大显存
3. **理解模型行为**：为什么 GPT-3 之后大家都做更大的模型？因为 scaling law 告诉我们还有空间
4. **可复现性**：任何 AI 研究员都应该能复现这些定律

## 10.3 实验设计

本节提供**两套互补实验**：

| 实验 | 代码 | 任务 | 损失 | 作用 |
|------|------|------|------|------|
| 视觉代理实验 | `scaling_laws.py` | MNIST 分类 | 交叉熵 | 训练快、曲线清晰，用于观察规模规律 |
| 语言模型实验 | `scaling_laws_lm.py` | 字符级语言建模 | 交叉熵（next-token） | 与真实 LLM 的 scaling 设定一致 |

> **为什么要两套？** MNIST 是「代理任务」：它无法直接外推到 LLM，但能在几分钟内展示「参数量 × 数据量 → 损失」的幂律趋势。语言模型实验则把同一套方法论搬到 next-token 预测上，损失语义与 Chinchilla 论文一致。

### 视觉代理实验矩阵

我们设计以下实验组合：

| 模型大小 | d_model | num_heads | num_layers | 参数量 (约) |
|---------|---------|-----------|------------|------------|
| Tiny    | 32      | 2         | 1          | ~1K        |
| Small   | 64      | 4         | 2          | ~10K       |
| Medium  | 128     | 4         | 4          | ~50K       |
| Large   | 128     | 8         | 6          | ~150K      |
| XLarge  | 192     | 8         | 8          | ~400K      |

| 数据量 | MNIST 训练样本 |
|-------|---------------|
| 5%    | 3,000         |
| 10%   | 6,000         |
| 25%   | 15,000        |
| 50%   | 30,000        |
| 100%  | 60,000        |

### 组合实验

每个模型大小 x 每个数据比例 = 25 个实验（full 配置）

每个实验记录：
- **参数量** (parameter count)
- **单次前向 FLOPs**
- **总训练 FLOPs**（前向 + 反向 + 优化器）
- **验证准确率**
- **训练损失曲线**

## 10.4 代码结构

```
step10/
├── model.py                    # 可缩放 Vision Transformer 模型
├── scaling_laws.py             # 视觉代理实验运行器（MNIST）
├── scaling_laws_lm.py          # 语言模型 scaling 实验（next-token 交叉熵）
├── lm_data.py                  # 字符级 tokenizer + 语料加载/切分
├── fit_scaling_law.py          # 幂律拟合 L(N,D) + compute-optimal 外推
├── scaling_laws-explain.py     # 带详细中文注释的教学版
├── requirements.txt            # 依赖声明
├── step-10-scaling-laws.md     # 本教程文档
└── results/                    # 实验结果输出目录
    ├── scaling_laws.csv        # 视觉代理实验（CSV）
    ├── scaling_laws.json       # 视觉代理实验（含训练历史）
    ├── scaling_laws_lm.json    # 语言模型实验
    ├── fit.json                # 幂律拟合结果
    └── plots/
        ├── scaling_laws.png
        └── scaling_laws_lm.png
```

## 10.5 运行实验

### 环境准备

```bash
# 激活虚拟环境
source ../.env/bin/activate

# 进入 step10 目录
cd step10
```

### 最小配置（快速验证）

```bash
python scaling_laws.py --config minimal --epochs 3
```

这将运行单个小实验，验证代码是否正确。

### 默认配置（推荐）

```bash
python scaling_laws.py --config default --epochs 5
```

这将运行 9 个实验（3 模型大小 x 3 数据比例），CPU 上约需十几分钟。

> 注意：本机 CUDA 的 cuDNN 可能不可用（`CUDNN_STATUS_NOT_INITIALIZED`）。遇到时用
> `CUDA_VISIBLE_DEVICES="" python scaling_laws.py ...` 强制走 CPU。

### 语言模型实验

```bash
# 快速验证（单点，CPU < 5 分钟）
python scaling_laws_lm.py --config minimal --device cpu

# 完整扫描（4 模型 × 2 数据量，CPU 约 15–20 分钟）
python scaling_laws_lm.py --config default --epochs 2 --device cpu

# 拟合幂律并外推 compute-optimal 配置
python fit_scaling_law.py --input results/scaling_laws_lm.json --plot
```

### 完整配置

```bash
python scaling_laws.py --config full --epochs 5
```

这将运行 25 个实验（5 模型大小 x 5 数据比例），可能需要较长时间。

### 查看结果

```bash
# CSV 结果
cat results/scaling_laws.csv

# JSON 结果（含完整训练历史）
cat results/scaling_laws.json

# 查看生成的图表
# results/plots/scaling_laws.png
```

## 10.6 关键概念详解

### 6.1 参数量计算

```python
param_count = model.param_count()
```

参数量决定了模型的**表达能力**。更大的模型可以学习更复杂的模式，但也更容易过拟合。

### 6.2 FLOPs 估算

```python
flops_per_sample = model.flops_per_sample()
total_flops = compute_training_flops(model, seq_len, num_tokens)
```

FLOPs（Floating Point Operations）表示一次计算需要多少次浮点运算。

对于 Transformer 模型：
- **Self-Attention**: 2 × seq_len × d_model²
- **FFN**: 2 × seq_len × d_model × d_ff
- **总训练 FLOPs**: 6 × 前向 FLOPs × token 数

系数 6 的来源：
- 1× 前向传播
- 1× 反向传播
- 4× Adam 优化器（动量、方差、梯度）

### 6.3 学习率调度

我们使用 **线性 Warmup + Cosine Decay** 调度器：

```python
scheduler = get_lr_scheduler(optimizer, total_steps, warmup_epochs)
```

- **Warmup**: 前 warmup_epochs 个 epoch 线性增加 LR，避免训练初期梯度爆炸
- **Cosine Decay**: 之后用余弦函数逐渐降低 LR，使训练更稳定

## 10.7 预期结果

### 视觉代理实验结果（`--config default --epochs 5`，CPU）

下表为实际运行结果（`results/scaling_laws.json`）：

| 实验 | 参数量 | 训练样本 | 验证准确率 |
|------|--------|----------|-----------|
| tiny_data0.1 | 15,146 | 6,000 | 30.85% |
| tiny_data0.5 | 15,146 | 30,000 | 30.54% |
| tiny_data1.0 | 15,146 | 60,000 | 30.72% |
| small_data0.1 | 104,842 | 6,000 | 50.02% |
| small_data0.5 | 104,842 | 30,000 | 52.49% |
| small_data1.0 | 104,842 | 60,000 | 52.32% |
| medium_data0.1 | 802,826 | 6,000 | 65.49% |
| medium_data0.5 | 802,826 | 30,000 | 73.02% |
| medium_data1.0 | 802,826 | 60,000 | 74.17% |

### 观察 1: 参数量是主导因素

在相同数据量下，准确率随参数量单调上升：

```
15K 参数 → ~31%
105K 参数 → ~50%
803K 参数 → ~65–74%
```

这与 scaling law 的「损失随 N 幂律下降」方向一致。

### 观察 2: 数据收益取决于模型容量

- **tiny / small**：数据从 6k 增到 60k，准确率几乎不变（±2pp）——
  模型容量或训练步数是瓶颈，增加数据没有转化为收益。
- **medium**：数据 6k → 30k 带来 +7.5pp，30k → 60k 只有 +1.2pp——
  典型的数据收益递减。

这正是 Chinchilla 的核心：**N 和 D 要匹配增长**，单方面堆数据或堆参数都会浪费算力。

### 观察 3: 训练充分性是前提

5 个 epoch 下 tiny 模型仍未收敛（训练损失还在下降），
此时比较「小模型 vs 大模型」会被**欠训练**污染。
做 scaling 实验必须固定训练 token 预算或固定「训练到收敛」，否则结论不可靠。

### 语言模型实验结果（`--config default --epochs 2`，CPU）

任务为 next-token 预测，损失直接是语言交叉熵，与 Chinchilla 论文设定一致。
默认使用**本地语料**（`step09` 文本 + `step11` 指令数据 + 内置段落，重复拼接至 3M 字符），
保证离线可复现；加 `--hf-data` 可尝试下载 wikitext-2。

> **局限**：本地语料靠重复拼接扩展，验证集与训练集内容同源，
> 因此 val loss 主要反映「拟合程度」而非「真实泛化」。
> 需要可信的泛化指标时，请使用 `--hf-data` 或换成自己的大规模语料。

| 实验 | 参数量 | 训练 token | 验证损失 |
|------|--------|-----------|---------|
| d64h2l2_data300k | 168,320 | 569,856 | 5.9336 |
| d64h2l2_data1200k | 168,320 | 2,279,936 | 4.3927 |
| d96h3l4_data300k | 536,064 | 569,856 | 5.6126 |
| d96h3l4_data1200k | 536,064 | 2,279,936 | 3.6191 |
| d128h4l4_data300k | 878,592 | 569,856 | 5.3886 |
| d128h4l4_data1200k | 878,592 | 2,279,936 | 2.8761 |
| d192h4l6_data300k | 2,843,520 | 569,856 | 4.6653 |
| d192h4l6_data1200k | 2,843,520 | 2,279,936 | 1.3484 |

**观察 5：数据量的收益远大于参数量（在本实验设定下）**

- 固定模型翻倍数据：d192 从 4.67 → 1.35（-3.3）
- 固定数据翻倍模型：300k 语料下 d64 → d192 仅 5.93 → 4.67（-1.26）

原因是模型都很小、训练只有 2 epoch，容量不是瓶颈，数据量才是。

**观察 6：幂律拟合结果**

```json
{
  "alpha": 0.33,
  "beta": 0.99,
  "L_inf": 0.0015,
  "r2_log_space": 0.85
}
```

- `beta` 落在搜索上界 1.0 附近，说明当前实验规模下「数据项」仍在快速下降，
  还没有进入 Chinchilla 论文中那种 20:1 的 token/参数最优比例区间。
- 这正是小规模复现的价值：**结论的方向（幂律）成立，常数和最优比例依赖实验设定**。
- 想更接近论文结论，需要：更大模型、更长训练、更多真实语料（`--hf-data`）。

> **局限**：本地语料靠重复拼接扩展，验证集与训练集内容同源，
> 因此 val loss 主要反映「拟合程度」而非「真实泛化」。
> 需要可信的泛化指标时，请使用 `--hf-data` 或换成自己的大规模语料。

运行 `fit_scaling_law.py` 后会输出：

- 拟合参数 `a, b, α, β, L∞`
- 拟合质量 `R²`
- 给定算力预算 `C` 下的最优 `N*, D*`

实际数值以 `results/fit.json` 为准（每次运行的语料与随机种子不同，数值会有小幅波动）。

### 观察 4: Compute-Optimal

对于给定的 FLOPs 预算：

- 存在一个**最优的模型大小**
- 存在一个**最优的数据量**
- 两者应该**同步增长**

这就是 Chinchilla 定律的核心：**N 和 D 应该以相同速率增长**。

## 10.8 进阶思考

1. **为什么我们在 MNIST 上做这个？**
   - MNIST 是**视觉代理任务**：几千个样本、几秒钟一个 epoch，适合快速观察规律
   - 但它不能直接外推到 LLM；语言模型版见 `scaling_laws_lm.py`
   - 两套实验对照，才能理解「哪些结论是通用的，哪些依赖任务」

2. **Scaling Law 只在语言模型上成立吗？**
   - 不，视觉模型（ViT、CNN）也遵循类似的规律
   - 这就是为什么我们可以用 MNIST 来演示

3. **如果算力无限，我们应该怎么做？**
   - 理论上，更大的模型 + 更多的数据总是更好
   - 但实际上，收益是递减的（幂律衰减）
   - 所以我们需要在成本和收益之间权衡

## 10.9 参考资料

1. Kaplan et al. (2020). "Scaling Laws for Neural Language Models."
2. Hoffmann et al. (2022). "Training Compute-Optimal Large Language Models (Chinchilla)."
3. Hickcox, Milo. "The Chinchilla Scaling Laws." https://www.mileswiki.ai/chinchilla-scaling-laws
4. Wei et al. (2022). "Emergent Abilities of Large Language Models."
