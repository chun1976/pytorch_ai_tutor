#!/usr/bin/env python3
"""
Advanced: RoPE (Rotary Positional Embedding) & ALiBi
=====================================================
对比三种位置编码方案：
1. 绝对位置编码（Absolute Position Embedding）— ViT 默认
2. RoPE（Rotary Positional Embedding）— PaLM/LLaMA 使用
3. ALiBi（Attention with Linear Biases）— T5 使用

RoPE 通过将位置信息注入到 query/key 的旋转矩阵中，
使注意力分数只依赖于 token 对的相对位置，具有良好的外推性。

ALiBi 则直接在注意力分数上减去一个与距离成正比的偏置，
不需要训练位置嵌入，天然支持任意长度外推。

用法：
    python advanced/rope_alibi/demo.py
"""
import torch
import torch.nn as nn
import math


# ============================================================
# 1. 绝对位置编码（Absolute Position Embedding）
# ============================================================

class AbsolutePositionalEmbedding(nn.Module):
    """标准可学习绝对位置编码。"""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → 加上位置编码。"""
        B, N, D = x.shape
        return x + self.embedding[:, :N, :]


# ============================================================
# 2. RoPE（Rotary Positional Embedding）
# ============================================================

def precompute_rope_freqs(
    dim: int,
    max_seq_len: int = 512,
    base: float = 10000.0,
) -> torch.Tensor:
    """预计算 RoPE 的频率向量。

    Args:
        dim: 每个 head 的维度（必须是偶数）
        max_seq_len: 最大序列长度
        base: 频率缩放基数

    Returns:
        (max_seq_len, dim//2) 的频率矩阵
    """
    assert dim % 2 == 0, "dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(t, inv_freq)  # (seq_len, dim//2)
    return freqs


def apply_rope(
    x: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """将 RoPE 应用到 query/key 张量。

    Args:
        x: (B, H, N, D) — 多头注意力的 q/k
        freqs: (N, D//2) — 预计算的频率

    Returns:
        旋转后的 (B, H, N, D)
    """
    B, H, N, D = x.shape
    assert D % 2 == 0, "D must be even"

    # 拆分偶数和奇数维度
    x_even = x[..., ::2].float()  # (B, H, N, D//2)
    x_odd = x[..., 1::2].float()

    freqs_even = freqs[:N, :D//2].unsqueeze(0).unsqueeze(0)  # (1, 1, N, D//2)
    freqs_odd = freqs[:N, :D//2].unsqueeze(0).unsqueeze(0)

    # 旋转
    x_rotated = torch.stack([
        x_even * freqs_even.cos() - x_odd * freqs_even.sin(),
        x_even * freqs_even.sin() + x_odd * freqs_even.cos(),
    ], dim=-1)  # (B, H, N, D//2, 2)

    return x_rotated.view(B, H, N, D).type_as(x)


class RoPEAttention(nn.Module):
    """带 RoPE 的多头注意力。"""

    def __init__(self, d_model: int = 256, num_heads: int = 8, max_seq_len: int = 512) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        # 预计算 RoPE 频率
        self.freqs = precompute_rope_freqs(self.head_dim, max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → (B, N, D)。"""
        B, N, D = x.shape

        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 应用 RoPE
        q = apply_rope(q, self.freqs)
        k = apply_rope(k, self.freqs)

        # 标准注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out)


# ============================================================
# 3. ALiBi（Attention with Linear Biases）
# ============================================================

class ALiBiAttention(nn.Module):
    """带 ALiBi 偏置的注意力。

    ALiBi 不在位置编码层面做文章，而是直接在注意力分数上
    减去一个与 token 对距离成正比的偏置。
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, max_seq_len: int = 512) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        # ALiBi 斜率：每个 head 一个斜率，按 2^(-8/h) 递减
        slopes = torch.Tensor([2 ** (-8 * (h + 1) / num_heads) for h in range(num_heads)])
        self.register_buffer("slopes", slopes)
        self.max_seq_len = max_seq_len

    def _build_alibi_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """构建 (num_heads, seq_len, seq_len) 的 ALiBi 偏置矩阵。"""
        # 相对距离矩阵
        rel_pos = torch.arange(seq_len, device=device).unsqueeze(0) - \
                  torch.arange(seq_len, device=device).unsqueeze(1)  # (N, N)
        rel_pos = rel_pos.abs().neg()  # 负距离

        # (num_heads, N, N)
        alibi_bias = self.slopes.unsqueeze(1).unsqueeze(1) * rel_pos.unsqueeze(0)
        return alibi_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → (B, N, D)。"""
        B, N, D = x.shape
        device = x.device

        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 标准注意力 + ALiBi 偏置
        attn = (q @ k.transpose(-2, -1)) * self.scale
        alibi_bias = self._build_alibi_bias(N, device)
        attn = attn + alibi_bias.unsqueeze(0)  # (B, H, N, N)
        attn = torch.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out)


# ============================================================
# 4. 对比测试
# ============================================================

def demo() -> None:
    """运行三种位置编码方案的对比演示。"""
    print("=" * 60)
    print("位置编码方案对比：Absolute / RoPE / ALiBi")
    print("=" * 60)

    B, N, D = 2, 16, 128
    H = 8
    x = torch.randn(B, N, D)

    # 绝对位置编码
    abs_pe = AbsolutePositionalEmbedding(D, max_len=512)
    x_abs = abs_pe(x)
    print(f"\n1. 绝对位置编码: input {tuple(x.shape)} → output {tuple(x_abs.shape)}")

    # RoPE 注意力
    rope_attn = RoPEAttention(d_model=D, num_heads=H, max_seq_len=512)
    out_rope = rope_attn(x)
    print(f"2. RoPE 注意力:  input {tuple(x.shape)} → output {tuple(out_rope.shape)}")

    # ALiBi 注意力
    alibi_attn = ALiBiAttention(d_model=D, num_heads=H, max_seq_len=512)
    out_alibi = alibi_attn(x)
    print(f"3. ALiBi 注意力: input {tuple(x.shape)} → output {tuple(out_alibi.shape)}")

    # 外推测试：训练时 16 token，测试时 32 token
    print(f"\n--- 外推测试 (训练 N=16, 测试 N=32) ---")
    x_long = torch.randn(B, 32, D)
    out_rope_long = rope_attn(x_long)
    out_alibi_long = alibi_attn(x_long)
    print(f"  RoPE 外推: {tuple(x_long.shape)} → {tuple(out_rope_long.shape)}")
    print(f"  ALiBi 外推: {tuple(x_long.shape)} → {tuple(out_alibi_long.shape)}")

    print("\n✅ 演示完成")


if __name__ == "__main__":
    demo()
