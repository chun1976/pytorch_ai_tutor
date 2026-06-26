# Vision Transformer 模型（教学注释版）
# ========================================
# 本模块实现完整的 ViT（Vision Transformer），用于图像分类任务。
# 适用于 MNIST（28x28）和更大数据集。
#
# 架构说明：
#   输入图像 -> Patch Embedding（Conv2d）-> 位置编码 -> Transformer 编码块 ->
#   全局平均池化 -> 分类头
#
# 参考论文: "An Image is Worth 16x16 Words: Transformers for Image Recognition"

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 多头自注意力机制
# ============================================================
'''
1. 什么是多头自注意力（Multi-Head Self-Attention）？
   自注意力机制是 Transformer 的核心组件。它让模型在处理每个 token 时，
   能够同时关注序列中的所有其他 token。
   
   多头注意力的思想：
   - 将高维空间投影到多个子空间（"头"）
   - 在每个子空间中独立计算注意力
   - 将结果拼接回原始维度
   - 好处：模型可以同时关注不同位置的不同表示子空间
'''
class MultiHeadAttention(nn.Module):
    """标准 Scaled Dot-Product Attention 多头实现。"""

    def __init__(self, d_model: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        '''
        2. d_model 必须被 num_heads 整除
           每个头需要相同的维度，所以 d_model / num_heads 必须是整数。
           例如：d_model=512, num_heads=8 -> 每个头 64 维
        '''
        assert d_model % num_heads == 0, "d_model 必须被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        '''
        3. Q/K/V 投影矩阵
           Q (Query)、K (Key)、V (Value) 是注意力机制的三个核心概念：
           - Q：查询向量，代表"我在找什么"
           - K：键向量，代表"我有什么"
           - V：值向量，代表"实际的内容"
           注意力分数 = Q @ K^T / sqrt(d_k)，然后 softmax
           输出 = 注意力分数 @ V
           
           为什么要除以 sqrt(d_k)？
           当 d_k 很大时，点积的方差也会很大，导致 softmax 梯度消失。
           缩放因子将方差归一化到 1，稳定训练。
        '''
        self.W_q: nn.Linear = nn.Linear(d_model, d_model)
        self.W_k: nn.Linear = nn.Linear(d_model, d_model)
        self.W_v: nn.Linear = nn.Linear(d_model, d_model)
        self.W_o: nn.Linear = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        4. 缩放点积注意力计算
           公式：Attention(Q,K,V) = softmax(Q @ K^T / sqrt(d_k)) @ V
           
           张量形状（以 1 个 batch 为例）：
           - Q: (batch, num_heads, seq_len, d_k)
           - K: (batch, num_heads, seq_len, d_k)
           - V: (batch, num_heads, seq_len, d_k)
           - 输出: (batch, num_heads, seq_len, d_k)
        '''
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_weights, V), attn_weights

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)

        '''
        5. Q/K/V 投影并拆头
           原始输入 x 的形状是 (batch, seq_len, d_model)
           经过线性投影后仍然是 (batch, seq_len, d_model)
           然后通过 view 和 transpose 拆成多头：
           (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
           
           注意：transpose(1, 2) 将 (batch, seq_len, heads, d_k)
                 变为 (batch, heads, seq_len, d_k)
                 这是因为注意力计算需要在 seq_len 维度上进行
        '''
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V)

        '''
        6. 拼接多头输出
           将 (batch, num_heads, seq_len, d_k) 转回
           (batch, seq_len, d_model)，然后经过输出投影 W_o。
        '''
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )
        return self.W_o(attn_output), attn_weights


# ============================================================
# 2. Transformer 编码块
# ============================================================
'''
7. Transformer 编码块的结构
   每个编码块包含两个子层：
   1. 多头自注意力 + 残差连接 + LayerNorm
   2. 前馈网络 + 残差连接 + LayerNorm
   
   残差连接的作用：
   - 缓解梯度消失：梯度可以直接流过残差路径
   - 允许深层网络：ResNet 证明了 100+ 层网络是可行的
   - 等价于：x -> x + sublayer(x)
   
   LayerNorm 的作用：
   - 对每个样本的每个特征维度分别做归一化
   - 与 BatchNorm 不同，LayerNorm 不依赖 batch 统计量
   - 在 Transformer 中总是使用 LayerNorm（而非 BatchNorm）
'''
class TransformerBlock(nn.Module):
    """含残差连接 + LayerNorm 的 Transformer 编码器块。"""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1: nn.LayerNorm = nn.LayerNorm(d_model)
        self.norm2: nn.LayerNorm = nn.LayerNorm(d_model)
        '''
        8. 前馈网络（FFN）
           Transformer 中的 FFN 是两个线性层之间夹一个 GELU 激活：
           Linear(d_model, d_ff) -> GELU -> Linear(d_ff, d_model)
           
           为什么 d_ff > d_model？
           通常 d_ff = 4 * d_model（即 2048 = 4 * 512）
           这提供了一个更高的维度空间来进行特征变换，
           然后再投影回原始维度。
           
           为什么用 GELU 而不是 ReLU？
           GELU(x) = x * Phi(x)（Phi 是标准正态 CDF）
           它是 ReLU 的光滑近似，具有随机正则化效果，
           在 Transformer 中通常表现更好。
        '''
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        9. 前向传播：注意力子层 + 前馈子层
           每个子层都有残差连接和 LayerNorm：
           x -> LayerNorm(x + Sublayer(x))
           
           注意：是先加残差，再做 LayerNorm（Post-LN）
           另一种做法是先做 LayerNorm，再加残差（Pre-LN）
           Pre-LN 在深层网络中更稳定
        '''
        attn_out, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights


# ============================================================
# 3. Vision Transformer（主模型）
# ============================================================
'''
10. Vision Transformer (ViT) 的整体架构
    核心思想：将图像视为一系列 patch（补丁/色块），
    像处理单词序列一样处理这些 patch。
    
    流程：
    1. 将图像切成固定大小的 patches（如 7x7 或 16x16）
    2. 将每个 patch 展平为向量，通过线性投影到 d_model 维
    3. 加上可学习的位置编码（因为 Transformer 本身没有位置信息）
    4. 通过 Transformer 编码块
    5. 对 [CLS] token 或全局平均池化后的输出进行分类
    
    对于 MNIST（28x28）：
    - patch_size=7 -> 4x4 = 16 个 patches
    - patch_size=14 -> 2x2 = 4 个 patches
    - patch_size=28 -> 1x1 = 1 个 patch（退化为 MLP）
'''
class VisionTransformer(nn.Module):
    """
    ViT 模型：将图像切块为 tokens，经 Transformer 编码后分类。

    参数:
        patch_size: 图像分块大小（MNIST 推荐 7，ImageNet 推荐 16）
        d_model: 模型隐藏维度（默认 512）
        num_heads: 注意力头数（默认 8）
        num_layers: Transformer 层数（默认 2）
    """

    def __init__(
        self,
        patch_size: int = 7,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size

        '''
        11. Patch Embedding：用卷积实现分块
            使用 Conv2d(kernel_size=patch_size, stride=patch_size)
            可以将图像自然地分割成不重叠的 patches。
            
            例如：输入 (B, 1, 28, 28)，patch_size=7
            输出：(B, d_model, 4, 4)
            
            为什么用 Conv2d 而不是手动 reshape？
            - Conv2d 的参数是可学习的，可以适应不同的 patch 大小
            - 代码更简洁，PyTorch 自动处理所有维度变换
        '''
        self.patch_embed: nn.Conv2d = nn.Conv2d(
            1, d_model, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (28 // patch_size) ** 2

        '''
        12. 可学习的位置编码
            Transformer 的自注意力机制是排列不变的（permutation invariant）。
            也就是说，它不知道 patch 之间的空间关系。
            位置编码将每个 patch 的空间位置信息注入到其特征中。
            
            为什么用可学习的而不是正弦/余弦的？
            - 可学习的：参数量小（num_patches x d_model），可以适应任何序列长度
            - 正弦/余弦（如原始 Transformer）：理论上可以外推到更长序列，
              但在图像任务中，可学习的通常效果更好且更简单
        '''
        self.pos_embed: nn.Parameter = nn.Parameter(torch.randn(1, num_patches, d_model))

        '''
        13. Transformer 编码块
            将 num_layers 个 TransformerBlock 串联起来。
            使用 ModuleList 而不是 Sequential：
            - ModuleList 保持每个子模块的独立性
            - 可以方便地访问单个 block（用于可视化注意力权重）
            - 自动注册参数，被 .parameters() 遍历
        '''
        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])

        '''
        14. 分类头
            全局平均池化后接一个线性层。
            不经过 softmax，因为 CrossEntropyLoss 内部会自动处理。
        '''
        self.mlp_head: nn.Linear = nn.Linear(d_model, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        '''
        15. 前向传播流程
            1. Patch Embedding: (B,1,28,28) -> (B, d_model, 4, 4)
            2. Flatten: (B, d_model, 4, 4) -> (B, 16, d_model)
            3. 加位置编码: (B, 16, d_model) + (1, 16, d_model)
            4. 通过 Transformer 块
            5. 全局平均池化: (B, 16, d_model) -> (B, d_model)
            6. 分类: (B, d_model) -> (B, 10)
        '''
        # Patch Embedding: (B,1,28,28) -> (B, d_model, 4, 4)
        x = self.patch_embed(x)
        # Flatten: (B, d_model, 4, 4) -> (B, 16, d_model)
        x = x.flatten(2).transpose(1, 2)
        # 加位置编码
        x = x + self.pos_embed

        # 通过 Transformer 块
        attn_weights_list: list[torch.Tensor] = []
        for block in self.transformer:
            x, attn_weights = block(x)
            attn_weights_list.append(attn_weights)

        # 全局平均池化 -> 分类
        x = x.mean(dim=1)
        logits = self.mlp_head(x)
        return logits, attn_weights_list
