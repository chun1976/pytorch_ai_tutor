# Step 05: Transformer 高级优化（FlashAttention + RoPE）

## 学习目标

- 理解 FlashAttention 的在线 softmax 融合原理，掌握显存从 O(N²) 降到 O(N) 的数学本质
- 掌握 RoPE（旋转位置编码）的原理与实现，理解相比绝对位置编码的优势
- 完成 ablation 实验，对比原 ViT / +Flash / +Flash+RoPE 三种变体

## 前置条件

- 已完成 Step 01–04，熟悉 MLP → ViT 基础架构
- PyTorch 2.0+（支持 `F.scaled_dot_product_attention`）
- 复用 Step 03 的 `model.py`（VisionTransformer）和 `train_transformer.py`

## 总览

| 变体 | Acc (%) | 显存 | 速度 |
|------|---------|------|------|
| 原 ViT | ~98% | 高（O(N²)） | 基准 |
| +FlashAttention | ~98% | 低（O(N)） | 快 3–10× |
| +Flash+RoPE | ~98–99% | 低（O(N)） | 快 3–10× + 更好泛化 |

---

## 1. FlashAttention 原理

### 1.1 标准注意力的问题

```
标准注意力: S = QKᵀ/√d → P = softmax(S) → O = PV
```

- `S` 和 `P` 都是 N×N 矩阵
- 序列长度 N=4096 时，显存 ≈ 2×4096²×4bytes ≈ 128MB（单层单头）
- 长序列（如 77k tokens）直接 OOM

### 1.2 在线 Softmax 融合（核心 trick）

FlashAttention 不存完整 P 矩阵，只维护 3 个统计量：

| 统计量 | 含义 | 作用 |
|--------|------|------|
| **m** | 当前行最大值 | 防止 exp 溢出（数值稳定） |
| **l** | softmax 分母 | 正确归一化 |
| **O** | 输出累加 | 不存 P 也能算结果 |

**更新公式（最简版）：**

```
m_new = max(m_old, m_block)
l_new = l_old · exp(m_old - m_new) + l_block · exp(m_block - m_new)
O_new = (l_old · exp(m_old - m_new) · O_old + l_block · exp(m_block - m_new) · P_block·V) / l_new
```

**记忆口诀：**
> "新最大 = max(旧最大, 新块最大)
> 新和 = 旧和×缩放 + 新块和×缩放
> 新输出 = (旧输出×旧和缩放 + 新块贡献) / 新和"

### 1.3 PyTorch 实现

```python
import torch.nn.functional as F

# 一行替代标准 matmul + softmax
attn_output = F.scaled_dot_product_attention(Q, K, V, dropout_p=0.0, is_causal=False)
```

- 新 GPU（sm80+）：自动用 FlashAttention 内核
- 老 GPU：自动 fallback 到 math 实现
- 无精度损失（数值等价）

---

## 2. RoPE 位置编码

### 2.1 问题

绝对位置编码给每个位置编号 `i`，然后加到向量上。问题：

- 需要学习每个位置的编码
- 外推到训练时长度的新位置效果差
- 无法自然感知相对位置

### 2.2 RoPE 原理

不编号，用**旋转角度**表示位置。将向量一分为二，按角度旋转：

```
x = [x₁, x₂]
x_rot = [x₁cosθ − x₂sinθ,  x₁sinθ + x₂cosθ]
其中 θ = position × frequency
```

**关键优势：**
- 相对位置 → 相对旋转角度 → attention score 自动感知距离
- 不需要学习位置参数（纯预计算）
- 天然长度外推

### 2.3 PyTorch 实现

```python
def rotary_embed(x, seq_len, d_model, device):
    """对 x 应用 RoPE。x: (B, N, D)"""
    freqs = 1.0 / (10000 ** (torch.arange(0, d_model//2, dtype=torch.float32, device=device) / (d_model/2)))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    angles = positions * freqs.unsqueeze(0)
    sin, cos = angles.sin(), angles.cos()
    
    x1, x2 = x[..., :d_model//2], x[..., d_model//2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
```

---

## 3. 实战步骤

### 步骤 1: 替换为 FlashAttention

修改 `model.py` 中 `MultiHeadAttention.forward`：

```python
# 替换手动 matmul + softmax
attn_output = F.scaled_dot_product_attention(Q, K, V)
```

### 步骤 2: 替换为 RoPE

修改 `model.py` 中 `VisionTransformer.forward`，移除 `self.pos_embed`，改用 `rotary_embed`。

### 步骤 3: Ablation 实验

```bash
# 原 ViT
python train_transformer.py --epochs 5

# +Flash
python train_transformer.py --use-flash --epochs 5

# +Flash+RoPE
python train_transformer.py --use-flash --use-rope --epochs 5
```

记录每个变体的 Acc 和 epoch 时间。

---

## 面试速记（2 页版）

### FlashAttention（必考）

**Q: FlashAttention 解决了什么问题？**

FlashAttention 是标准 Attention 的等价实现优化，通过在线 softmax 融合，避免显式存储 N×N 注意力矩阵，显存从 **O(N²)→O(N)**，速度提升 3–10×。

**为什么结果一样？** → softmax 可以分块计算，通过 `exp(m_old-m_new)` 重对齐，数学等价。

**为什么快？** → 不读写 N×N 的 P + 内核融合（matmul+softmax+matmul）+ GPU SRAM 利用率高。

### RoPE（必考）

**Q: RoPE 比绝对位置编码好在哪？**

RoPE 通过对 Q/K 做旋转注入相对位置信息，使 attention score 与相对位置相关而非绝对索引，具备更好的**长度外推能力**且不需要学习参数。

> **面试金句：** FlashAttention 解决"算得快、用得省"，RoPE 解决"位置表示与泛化能力"。

---

## 参考资料

- FlashAttention 论文: https://arxiv.org/abs/2205.14135
- `ai grow path.md` ⑥ 二级任务 A: 高级变体

---

## 数学视角：归一化 = 白化

![norm](../docs/figures/06-normalization-whitening.png)

- **原理**：BatchNorm 对**每个通道跨样本**去均值除标准差；LayerNorm 对**每个样本跨特征**做同样的事。
- **几何**：原始点云被平移、拉伸成椭圆；白化后变成各向同性的圆（协方差≈单位阵）。
- **应用**：`model_step5.py` 的归一化层；残差连接保证白化不破坏恒等路径。
- **边界**：BN 的统计量依赖 batch，小 batch 时估计噪声大；这正是 LayerNorm 在 LLM 里取代 BN 的原因。
