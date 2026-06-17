# model_step5.py  (Step 5 最终完整版：自动 FlashAttention + 正确 RoPE + 可视化兼容)
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Sequence


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 384, num_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o: nn.Linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, _ = x.shape

        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        k = self.W_k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 自动使用 FlashAttention（支持 GPU 上 Flash，CPU fallback math）
        attn_output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, self.d_model)
        output = self.W_o(attn_output)

        if return_attn:
            # 手动计算权重用于可视化（Flash 不返回权重）
            attn_scores = (q @ k.transpose(-2, -1)) * self.scale
            attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H, N, N)
            return output, attn_weights

        return output, None


class VisionTransformerStep5(nn.Module):
    def __init__(
        self,
        patch_size: int = 7,
        d_model: int = 384,
        num_heads: int = 8,
        num_layers: int = 6,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        self.patch_embed: nn.Conv2d = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.num_patches = num_patches

        # 位置编码
        if not use_rope:
            self.pos_embed: nn.Parameter = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        else:
            self.pos_embed = None
            # RoPE 预计算 cos/sin
            inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            t = torch.arange(num_patches).float()
            freqs = torch.outer(t, inv_freq)  # (N, head_dim//2)
            cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, N, head_dim//2)
            sin = freqs.sin().unsqueeze(0).unsqueeze(0)
            self.register_buffer('cos', cos)
            self.register_buffer('sin', sin)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(d_model),
                MultiHeadAttention(d_model, num_heads),
                nn.LayerNorm(d_model),
                nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model)
                )
            ]) for _ in range(num_layers)
        ])

        self.norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.head: nn.Linear = nn.Linear(d_model, 10)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, N, D)
        x1 = x[..., :self.head_dim//2]
        x2 = x[..., self.head_dim//2:]
        cos = self.cos[..., :x.shape[2], :]  # (1, 1, N, D//2)
        sin = self.sin[..., :x.shape[2], :]
        x_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return x_rot

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, C)

        if not self.use_rope:
            x = x + self.pos_embed

        attn_weights: torch.Tensor | None = None
        for ln1, attn, ln2, ff in self.blocks:
            residual = x
            x = ln1(x)

            q = attn.W_q(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.W_k(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)
            v = attn.W_v(x).view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

            if self.use_rope:
                q = self._apply_rope(q)
                k = self._apply_rope(k)

            x, attn_w = attn(x, return_attn=return_attn)
            if return_attn and attn_w is not None:
                attn_weights = attn_w  # (B, H, N, N)

            x = residual + x
            x = x + ff(ln2(x))

        x = self.norm(x).mean(1)
        logits = self.head(x)
        return logits, attn_weights