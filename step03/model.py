# Vision Transformer 模型
# ========================
# 本模块实现完整的 ViT（Vision Transformer），用于图像分类任务。
# 适用于 MNIST（28×28）和更大数据集。
#
# 架构说明：
#   输入图像 → Patch Embedding（Conv2d）→ 位置编码 → Transformer 编码块 →
#   全局平均池化 → 分类头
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
class MultiHeadAttention(nn.Module):
    """标准 Scaled Dot-Product Attention 多头实现。"""

    def __init__(self, d_model: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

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
        """缩放点积注意力计算。"""
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_weights, V), attn_weights

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)

        # Q, K, V 投影并拆头
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V)

        # 拼接多头输出
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )
        return self.W_o(attn_output), attn_weights


# ============================================================
# 2. Transformer 编码块
# ============================================================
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
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights


# ============================================================
# 3. Vision Transformer（主模型）
# ============================================================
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

        # Patch Embedding：用卷积实现分块
        self.patch_embed: nn.Conv2d = nn.Conv2d(
            1, d_model, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (28 // patch_size) ** 2

        # 可学习的位置编码
        self.pos_embed: nn.Parameter = nn.Parameter(torch.randn(1, num_patches, d_model))

        # Transformer 编码块
        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads)
            for _ in range(num_layers)
        ])

        # 分类头
        self.mlp_head: nn.Linear = nn.Linear(d_model, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Patch Embedding: (B,1,28,28) → (B, d_model, 4, 4)
        x = self.patch_embed(x)
        # Flatten: (B, d_model, 4, 4) → (B, 16, d_model)
        x = x.flatten(2).transpose(1, 2)
        # 加位置编码
        x = x + self.pos_embed

        # 通过 Transformer 块
        attn_weights_list: list[torch.Tensor] = []
        for block in self.transformer:
            x, attn_weights = block(x)
            attn_weights_list.append(attn_weights)

        # 全局平均池化 → 分类
        x = x.mean(dim=1)
        logits = self.mlp_head(x)
        return logits, attn_weights_list
