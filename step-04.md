### Step 04 教程：AI 模型训练相关的基本概念、训练流程、代码框架、参数化、工程化

**教程目标**：根据 `ai grow path.md` 中的“中级 → 高级”路径（Transformer 深入：注意力机制分析与可视化），本步聚焦于构建 Vision Transformer (ViT) 模型的训练框架。通过理论讲解、代码实践和优化，确保你掌握从“会跑模型”到“工程级可靠训练”的能力。这对应路径中的“训练体系”和“模型构建”。  
**预计时间**：45-60 分钟（分解为子步，确保不超过 1 小时）。  
**前提**：你已完成 Step 1-3（MLP 到 ViT 基础）。我们使用 MNIST 数据集作为示例。  
**完成标准**：运行代码，达到 98%+ 准确率，并理解每个部分设计。完成后回复“Step 4 完成”，我们进入 Step 5（迁移学习）。

---

#### 子步 1: 基本概念详解（15 分钟）
理解 ViT 训练的核心概念，用高中老师风格讲解（基于会话中的解释）。

- **Vision Transformer (ViT) 概述**：ViT 把图像当成“序列”处理，像处理文本一样。核心想法：切成小块 (patch)，加位置编码，用 Transformer 捕捉全局关系，最后分类。优势：比 CNN 更好捕捉长距离依赖。
  - 图像 → 16 个小块 (patch_size=7, 28/7=4, 4x4=16)。
  - 每个块嵌入成向量 (d_model=384)。
  - 堆叠 TransformerBlock (num_layers=6) 学习特征。

- **MultiHeadAttention**：像 8 个学习小组从不同角度 (heads) 讨论。Q (提问)、K (答案)、V (信息) 计算注意力权重。公式：scores = (Q · K^T) / sqrt(d_k) → softmax → output = weights · V。  
  - 为什么多头？捕捉多维度模式 (e.g., 一个头看边缘，一个看纹理)。

- **TransformerBlock**：一个完整“学习单元”。流程：注意力讨论 + 残差 → Feed-Forward (MLP) 小灶 + 残差。残差连接像“高速公路”，防止信息丢失。LayerNorm 标准化，避免分布偏移。

- **训练机制**：Autograd 自动梯度，Adam 优化，CrossEntropyLoss 损失。学习率调度 (CosineAnnealing) 让收敛平滑。

- **工程概念**：模块化 (分离 model/utils/train)，断点续传 (checkpoint)，可视化 (注意力热图)。

**练习**：问自己：“ViT 为什么快收敛？” (答：全局注意力 + 残差)。

---

#### 子步 2: 训练流程详解（10 分钟）
ViT 训练是一个循环：数据加载 → 前向 → 损失 → 反向 → 更新。

- **完整流程**：
  1. 数据准备：MNIST (60k 训练, 10k 测试)，标准化 (mean=0.1307, std=0.3081)。
  2. 模型初始化：ViT (patch_size=7, num_layers=6)。
  3. 训练循环：每个 epoch 遍历 batch，前向计算 logits，反向 backward，优化 step。
  4. 测试：no_grad 模式计算准确率。
  5. 保存/加载：checkpoint 存 model/optimizer/scheduler。
  6. 可视化：提取 attn_weights_list，imshow 热图。

- **收敛分析** (基于你的运行结果)：
  - Epoch 1: ~93% (快速下降)。
  - Epoch 10: ~98.3% (稳定)。
  - Epoch 20: **98.86%** (天花板，耗时翻倍但精度+0.11%)。
  - 无过拟合：Test Acc 持续升，Train Loss 低但泛化好。

**练习**：运行 TensorBoard (`tensorboard --logdir=logs/vit_mnist`)，观察曲线。问：“为什么 Epoch 20 更高？” (答：更长调度 + 随机种子)。

---

#### 子步 3: 代码框架 & 参数化（15 分钟）
代码分为 3 文件：model.py (模型定义)、utils.py (Trainer 类)、train_transformer.py (入口)。

- **参数化**：lr=1e-3, epochs=20, batch_size=256, num_layers=6, num_heads=8, d_model=384。CosineAnnealingLR 衰减 lr，避免爆炸。

- **完整代码** (直接复制运行)：
  - **model.py** (详解见会话)：
    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math

    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model=384, num_heads=8):
            super().__init__()
            assert d_model % num_heads == 0
            self.d_k = d_model // num_heads
            self.num_heads = num_heads

            self.W_q = nn.Linear(d_model, d_model)
            self.W_k = nn.Linear(d_model, d_model)
            self.W_v = nn.Linear(d_model, d_model)
            self.W_o = nn.Linear(d_model, d_model)

        def forward(self, x):
            B = x.size(0)
            Q = self.W_q(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
            K = self.W_k(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
            V = self.W_v(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn_weights = F.softmax(scores, dim=-1)
            attn_output = torch.matmul(attn_weights, V)
            attn_output = attn_output.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_k)
            return self.W_o(attn_output), attn_weights

    class TransformerBlock(nn.Module):
        def __init__(self, d_model=384, num_heads=8, dropout=0.1):
            super().__init__()
            self.attn = MultiHeadAttention(d_model, num_heads)
            self.norm1 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_model*4),
                nn.GELU(),
                nn.Linear(d_model*4, d_model)
            )
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            attn_out, attn_weights = self.attn(x)
            x = self.norm1(x + self.dropout(attn_out))
            ff_out = self.ff(x)
            x = self.norm2(x + self.dropout(ff_out))
            return x, attn_weights

    class VisionTransformer(nn.Module):
        def __init__(self, patch_size=7, d_model=384, num_heads=8, num_layers=6):
            super().__init__()
            self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
            num_patches = (28 // patch_size) ** 2
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

            self.transformer = nn.ModuleList([
                TransformerBlock(d_model, num_heads) for _ in range(num_layers)
            ])

            self.mlp_head = nn.Linear(d_model, 10)
            self.num_layers = num_layers

        def forward(self, x):
            x = self.patch_embed(x)
            x = x.flatten(2).transpose(1, 2)
            x = x + self.pos_embed

            attn_weights_list = []
            for block in self.transformer:
                x, attn_w = block(x)
                attn_weights_list.append(attn_w)

            x = x.mean(dim=1)
            logits = self.mlp_head(x)
            return logits, attn_weights_list
    ```

  - **utils.py** (Trainer 类，工程化核心)：详见会话，包含断点续传、调度、TensorBoard。
  - **train_transformer.py** (入口)：详见会话，包含信号处理、训练循环、可视化。

**练习**：改 num_layers=3，跑 5 epoch，比较精度 (预期掉 1%)。

---

#### 子步 4: 工程化详解 & 验证（15 分钟）
- **工程化要点**：
  - **模块化**：模型/工具/入口分离，便于复用。
  - **参数化**：argparse 支持命令行 (e.g., --lr=1e-3)。
  - **鲁棒性**：Ctrl+C 保存、兼容旧 checkpoint、no_grad 测试。
  - **监控**：TensorBoard 曲线 (Loss/Acc/LR)。
  - **可视化**：注意力热图，观察层级关注 (早期局部，后期全局)。

- **验证**：运行代码，观察 20 epoch 结果 (98.86%)。无过拟合 (Acc 稳定升)。

**反思**：写笔记：“工程化让训练可靠，精度从 94% 到 98.86%。” 回复“Step 4 完成”进入 Step 5。