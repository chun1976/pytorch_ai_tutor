# Step 03：从零构建 Vision Transformer

## 学习目标

- 理解 Vision Transformer（ViT）的整体架构和数据流
- 掌握多头自注意力（Multi-Head Attention）的实现细节
- 掌握 Transformer Encoder Block 的残差连接 + LayerNorm 结构
- 学会用卷积实现 Patch Embedding（比线性投影更高效）
- 完成 ViT 在 MNIST 上的完整训练

## 前置条件

- 已完成 Step 01–02，熟悉 MLP 基础和 Trainer 训练框架
- PyTorch 基础：`nn.Module`、`nn.Linear`、`nn.Conv2d`
- 了解 Transformer 的基本概念（attention、encoder）

---

## 一、ViT 架构总览

ViT（Vision Transformer）由 Dosovitskiy 等人于 2020 年提出，核心思想是：**把图像看作一系列 patch tokens，直接用 Transformer 编码**。

```
输入图像 (B, 1, 28, 28)
    │
    ▼
Conv2d Patch Embedding → (B, d_model, 4, 4)
    │
    ▼
Flatten + Transpose → (B, 16, d_model)
    │
    ▼
+ 可学习位置编码 → (B, 16, d_model)
    │
    ▼
Transformer Encoder × N 层
    │
    ▼
Global Average Pooling → (B, d_model)
    │
    ▼
Linear(d_model, 10) → (B, 10)
```

**关键设计选择：**

| 组件 | 方案 | 为什么 |
|------|------|--------|
| Patch Embedding | Conv2d(kernel=patch_size, stride=patch_size) | 比 Linear 省参数量，天然保持空间结构 |
| 位置编码 | 可学习标量 | 简单有效，MNIST 序列短（仅 16 个 token） |
| 池化方式 | Global Average Pooling | 比取 [CLS] token 更直观 |
| 分类头 | 单层 Linear | MNIST 简单任务不需要多层 |

---

## 二、核心组件详解

### 2.1 多头自注意力（Multi-Head Attention）

这是 Transformer 的核心。标准 Scaled Dot-Product Attention：

```
Q = XW_Q,  K = XW_K,  V = XW_V

attn_scores = QKᵀ / √d_k          # 缩放点积
attention_weights = softmax(attn_scores)
output = attention_weights · V
```

**为什么要缩放？** QKᵀ 的方差随 d_k 增大，不缩放会导致 softmax 梯度消失。

**为什么要多头？** 不同头可以学习不同的子空间特征：

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0  # 保证整除
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 投影并拆成多头: (B, L, d_model) → (B, heads, L, d_k)
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 注意力计算
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # 拼接多头输出: (B, heads, L, d_k) → (B, L, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(attn_output)
```

**数据流可视化（以 d_model=512, num_heads=8 为例）：**

```
输入: (B, 16, 512)
  │
  ├─ W_q: (512, 512) → (B, 16, 512) → 拆分 → (B, 8, 16, 64)
  ├─ W_k: (512, 512) → (B, 16, 512) → 拆分 → (B, 8, 16, 64)
  ├─ W_v: (512, 512) → (B, 16, 512) → 拆分 → (B, 8, 16, 64)
  │
  ├─ QKᵀ: (B, 8, 16, 16)  ← 每个头独立做 16×16 注意力
  ├─ softmax: (B, 8, 16, 16)
  ├─ ×V: (B, 8, 16, 64)
  │
  └─ 拼接重组: (B, 16, 512) ✓
```

### 2.2 Transformer Encoder Block

每个 Block 包含两层子结构，都带残差连接 + LayerNorm：

```
          ┌─────────────────────────┐
          │                         ▼
input ──► [Multi-Head Attention] ──► + ──► LayerNorm
          │                          ▲
          └──────────────────────────┘
                                        │
                                        ▼
                                   [FFN: Linear→GELU→Linear]
                                        │
                                        ▼
                                   + ──► LayerNorm ──► output
                                   ▲
          └──────────────────────────┘
```

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),   # 扩维到 4x
            nn.GELU(),                   # 非线性激活
            nn.Linear(d_ff, d_model),   # 缩回原维度
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # 注意力子层
        attn_out, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN 子层
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        
        return x, attn_weights
```

**为什么用 Pre-LN（LayerNorm 在前）？**

| 变体 | 顺序 | 优点 | 缺点 |
|------|------|------|------|
| Post-LN | LN → sublayer + x | 原始 Transformer 做法 | 深层训练不稳定 |
| **Pre-LN** | x → sublayer(LN(x)) + x | 深层训练更稳定 | 需要 LR warmup |

Step 03 使用的是 **Post-LN**（LayerNorm 在残差之后），因为 MNIST 任务简单，不需要 Pre-LN 的稳定性优势。

### 2.3 Patch Embedding（卷积实现）

```python
# 卷积实现
self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
```

对于 MNIST（28×28），`patch_size=7`：
- 输出空间尺寸：28/7 = 4×4
- 共 16 个 patches，即 16 个 tokens
- 每个 token 维度 = d_model

**为什么用 Conv2d 而不是 Linear？**

| 方案 | 参数量 | 说明 |
|------|--------|------|
| Conv2d | d_model × 1 × 7×7 = **49·d_model** | 权重共享，同 patch 位置用同一卷积核 |
| Linear | (7×7) × d_model = **49·d_model** | 相同参数量，但 Conv2d 更简洁 |

实际上参数量一样，但 Conv2d 写法更简洁，且天然适合空间结构。

---

## 三、完整模型

```python
class VisionTransformer(nn.Module):
    def __init__(self, patch_size=7, d_model=512, num_heads=8, num_layers=2):
        super().__init__()
        self.patch_size = patch_size
        
        # 1. Patch Embedding
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))
        
        # 2. Transformer Encoder
        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])
        
        # 3. 分类头
        self.mlp_head = nn.Linear(d_model, 10)
    
    def forward(self, x):
        # Patch Embedding
        x = self.patch_embed(x)                    # (B, d_model, 4, 4)
        x = x.flatten(2).transpose(1, 2)           # (B, 16, d_model)
        x = x + self.pos_embed                     # 加位置编码
        
        # Transformer 编码
        attn_weights_list = []
        for block in self.transformer:
            x, attn_weights = block(x)
            attn_weights_list.append(attn_weights)
        
        # 分类
        x = x.mean(dim=1)                          # 全局平均池化
        logits = self.mlp_head(x)
        return logits, attn_weights_list
```

**参数规模（以 patch_size=7, d_model=384, num_heads=8, num_layers=6 为例）：**

| 组件 | 参数量 |
|------|--------|
| Patch Embedding (Conv2d) | 1 × 384 × 7×7 = 18,816 |
| Position Embedding | 16 × 384 = 6,144 |
| 每个 Transformer Block | ~1.5M |
| 6 个 Blocks | ~9M |
| MLP Head | 384 × 10 = 3,840 |
| **总计** | **~9M** |

---

## 四、训练流程

### 4.1 数据预处理

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

MNIST 的均值 0.1307、标准差 0.3081 来自 Step 01 的数据集统计。

### 4.2 训练入口

```python
model = VisionTransformer(patch_size=7, d_model=384, num_heads=8, num_layers=6)
trainer = Trainer(model, train_loader, test_loader)
trainer.run()
```

使用了 Step 02 的 `Trainer` 类，自动处理：
- 训练循环 + 进度打印
- Checkpoint 保存（latest.pt + best.pt）
- TensorBoard 日志

### 4.3 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| patch_size | 7 | MNIST 28×28 → 4×4 = 16 patches |
| d_model | 384 | 隐藏维度，平衡能力和速度 |
| num_heads | 8 | 8 头，每头 48 维 |
| num_layers | 6 | 6 层 encoder |
| d_ff | 1536 | FFN 内层维度 = d_model × 4 |
| dropout | 0.1 | 防止过拟合 |
| lr | 1e-3 | Adam 优化器 |
| batch_size | 256 | 配合 pin_memory=True |

---

## 五、预期输出

```
TensorBoard: tensorboard --logdir=logs
Loaded checkpoint from epoch 5          # 如果有 checkpoint

Train Epoch: 1 [0/60000] Loss: 2.301537
Train Epoch: 1 [1000/60000] Loss: 0.456123
Train Epoch: 1 [2000/60000] Loss: 0.234567
...

Test Accuracy: 59200/10000 (59.20%)

Train Epoch: 2 [0/60000] Loss: 0.123456
...
Test Accuracy: 97800/10000 (97.80%)

训练完成！最佳测试准确率: 98.50%
```

**典型收敛过程：**
- Epoch 1: ~85% — 注意力刚开始学习
- Epoch 3: ~95% — 快速上升期
- Epoch 8+: ~98% — 接近饱和

---

## 六、与 Step 01 的对比

| 特性 | Step 01 (MLP) | Step 03 (ViT) |
|------|--------------|---------------|
| 输入表示 | 展平为 784 向量 | 16 个 patch tokens |
| 模型容量 | ~500K 参数 | ~9M 参数 |
| 归纳偏置 | 无（全连接） | 局部性（Conv patch embed）+ 全局注意力 |
| 位置信息 | 隐含在展平顺序 | 显式位置编码 |
| 典型准确率 | ~97.5% | ~98.5% |

**ViT 的优势：** 注意力机制让每个 token 可以直接看到所有其他 token，天然具备全局感受野。这对复杂图像（CIFAR-100、ImageNet）的优势远大于 MNIST。

---

## 七、相关文件

- `model.py` — VisionTransformer、TransformerBlock、MultiHeadAttention 完整实现
- `train_transformer.py` — 训练入口，数据加载 + Trainer
- `utils.py` — Trainer 类（Checkpoint + TensorBoard）

## 八、扩展练习

1. **尝试不同的 patch_size**：改为 4（49 patches）或 14（4 patches），观察准确率和速度的变化
2. **增加层数**：num_layers=12，观察是否需要调整学习率
3. **可视化注意力权重**：将 `attn_weights_list` 保存下来，用 TensorBoard 画注意力热力图
4. **换到 CIFAR-10**：28×28 → 32×32，需要调整 patch_size 或加 padding

---

## 数学视角：注意力是内积，温度是锐度

![attention](../docs/figures/02-attention-and-rope.png)
![entropy](../docs/figures/07-attention-entropy.png)

- **原理**：`softmax(q·k / √d / T)`。`q·k` 是相似度；`1/√d` 不是技巧，是**方差归一**：
  `q·k` 的方差随维度线性增长，不除 `√d`，logits 会随维度爆炸，softmax 退化成 one-hot。
- **几何**：左图固定 key，只改温度；右图显示不缩放时注意力熵随 `d` 崩塌，缩放后保持稳定。
- **边界**：熵低不等于"专注"，也可能是"死掉"（所有 token 都看同一个位置）。熵要和注意力图一起看。
