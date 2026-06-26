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

在本节中，我们将在 MNIST 上复现 scaling law 实验。虽然 MNIST 很小，但 scaling law 的规律在大模型上同样适用。

### 实验矩阵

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
├── scaling_laws.py             # 实验运行器（生产代码）
├── scaling_laws-explain.py     # 带详细中文注释的教学版
├── requirements.txt            # 依赖声明
├── step-10-scaling-laws.md     # 本教程文档
└── results/                    # 实验结果输出目录
    ├── scaling_laws.csv        # CSV 格式的实验结果
    ├── scaling_laws.json       # JSON 格式的完整结果（含训练历史）
    └── plots/
        └── scaling_laws.png    # 四张 scaling 曲线图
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

这将运行 9 个实验（3 模型大小 x 3 数据比例），大约需要几分钟。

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

### 观察 1: 模型越大越好？

不一定。在固定数据量下：
- 太小的模型会**欠拟合**（capacity 不够）
- 太大的模型会**过拟合**（数据不够，memorize 训练集）

### 观察 2: 数据越多越好？

在固定模型大小下：
- 数据太少 → 过拟合
- 数据适中 → 最佳泛化
- 数据很多 → 收益递减（但不会变差）

### 观察 3: Compute-Optimal

对于给定的 FLOPs 预算：
- 存在一个**最优的模型大小**
- 存在一个**最优的数据量**
- 两者应该**同步增长**

这就是 Chinchilla 定律的核心：**N 和 D 应该以相同速率增长**。

## 10.8 进阶思考

1. **为什么我们在 MNIST 上做这个？**
   - MNIST 太小了，真实的 scaling law 在大模型上更明显
   - 但原理是一样的，只是规模不同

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
