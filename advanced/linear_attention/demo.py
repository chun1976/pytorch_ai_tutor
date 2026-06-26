#!/usr/bin/env python3
"""
Advanced: Linear Attention (LinFormer / Performer)
====================================================
传统自注意力的复杂度是 O(N²·D)，序列长度翻倍 → 计算量翻四倍。
Linear Attention 将复杂度降为 O(N·D²)，实现线性缩放。

两种主流方案：
1. LinFormer — 将 K/V 投影到低维空间（learnable projection）
2. Performer — 使用正定核特征映射近似 softmax 注意力

用法：
    python advanced/linear_attention/demo.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. LinFormer — 低秩 K/V 投影
# ============================================================

class LinFormerAttention(nn.Module):
    """LinFormer: 将 K/V 投影到固定低维 seqlen_e。

    核心思想：自然语言的键值对其实只需要很少的维度就能表达，
    因此可以将 K/V 从 (B, H, N, D) 投影到 (B, H, seqlen_e, D)，
    其中 seqlen_e << N。

    参考：LinFormer, "LinFormer: Self-Attention with Linear Complexity", 2021
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, seqlen_e: int = 64) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.seqlen_e = seqlen_e
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        # K 投影到低维
        self.E_k = nn.Parameter(torch.randn(seqlen_e, d_model) * 0.02)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → (B, N, D)。"""
        B, N, D = x.shape

        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)

        # K 用可学习的低维矩阵投影
        e_k = self.E_k.unsqueeze(0)  # (1, seqlen_e, D)
        k = e_k.repeat(B, 1, 1)  # (B, seqlen_e, D)
        k = k.view(B, self.seqlen_e, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, seqlen_e, D)

        # v 也投影到低维
        v_low = v @ (self.E_k @ self.E_k.t() + self.seqlen_e * torch.eye(self.seqlen_e, device=v.device)).inverse() @ self.E_k.t()
        # 简化：直接用 E_k 投影 v
        alpha = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)  # (B, H, N, seqlen_e)
        out = alpha @ v  # (B, H, N, D)

        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out)


# ============================================================
# 2. Performer — 正定核特征映射
# ============================================================

class PerformerAttention(nn.Module):
    """Performer: 使用 FAITHFUL Attention 近似 softmax。

    核心思想：softmax(qk^T) = softmax(exp(q) * exp(k)^T)，
    用随机特征映射 ζ(·) 近似 exp(·)，将注意力变为：
      Attention(x) = V^T diag(1/Z) ζ(Q)^T ζ(K)
    复杂度从 O(N²D) 降到 O(ND²)。

    参考：Performer, "Do Transformers Need O(N² Attention)?", 2021
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        n_features: int = 64,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.n_features = n_features
        self.eps = eps

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

        # 随机投影矩阵（Orthogonal Random Features）
        self.R = nn.Parameter(torch.randn(d_model, n_features) * (1.0 / d_model ** 0.5))

    @staticmethod
    def _relu_feature_map(x: torch.Tensor) -> torch.Tensor:
        """ReLu 特征映射：ζ(x) = ReLU(x)^{1/√k}。"""
        return F.relu(x) / (x.shape[-1] ** 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) → (B, N, D)。"""
        B, N, D = x.shape

        q = self.W_q(x)  # (B, N, D)
        k = self.W_k(x)
        v = self.W_v(x)

        # 随机投影
        q_kern = self._relu_feature_map(q @ self.R)  # (B, N, k)
        k_kern = self._relu_feature_map(k @ self.R)

        # 带 epsilon 的归一化
        q_kern = q_kern + self.eps
        k_kern = k_kern + self.eps

        # KV 外积
        kv = k_kern.transpose(-2, -1) @ v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, k, H, D)
        kv = kv.reshape(B, self.n_features, -1)  # (B, k, D)

        # Q 加权
        q_norm = q_kern / (q_kern.sum(dim=-1, keepdim=True) + self.eps)  # (B, N, k)
        out = q_norm @ kv  # (B, N, D)

        return self.W_o(out)


# ============================================================
# 3. 标准注意力（对比基准）
# ============================================================

class StandardAttention(nn.Module):
    """标准 Scaled Dot-Product Attention 用于对比。"""

    def __init__(self, d_model: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q = self.W_q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out)


# ============================================================
# 4. 对比测试
# ============================================================

def demo() -> None:
    """运行三种注意力方案的对比演示。"""
    print("=" * 60)
    print("线性注意力对比：Standard / LinFormer / Performer")
    print("=" * 60)

    B, N, D = 2, 32, 128
    H = 8
    x = torch.randn(B, N, D)

    # 标准注意力
    std_attn = StandardAttention(d_model=D, num_heads=H)
    out_std = std_attn(x)
    print(f"\n1. 标准注意力: input {tuple(x.shape)} → output {tuple(out_std.shape)}")

    # LinFormer
    lin_attn = LinFormerAttention(d_model=D, num_heads=H, seqlen_e=16)
    out_lin = lin_attn(x)
    print(f"2. LinFormer:   input {tuple(x.shape)} → output {tuple(out_lin.shape)}")

    # Performer
    perf_attn = PerformerAttention(d_model=D, num_heads=H, n_features=32)
    out_perf = perf_attn(x)
    print(f"3. Performer:   input {tuple(x.shape)} → output {tuple(out_perf.shape)}")

    print("\n✅ 演示完成")


if __name__ == "__main__":
    demo()
