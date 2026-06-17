#!/usr/bin/env python3
"""
Step 08 - LLaMA-Style Decoder Model
====================================
Configurable 1B-2B parameter LLaMA-style decoder model.

Architecture based on:
- "LLaMA: Open and Efficient Foundation Language Models" (Meta)
- "Attention is All You Need" (Vaswani et al.)

Key features:
- SwiGLU feed-forward network (instead of standard FFN)
- RMSNorm normalization (instead of LayerNorm)
- Rotary Positional Embeddings (RoPE)
- SiLU activation

Configurable to produce ~1B or ~2B parameters by adjusting:
- n_layers (depth)
- n_embd (embedding dimension)
- n_heads (attention heads)
- n_kv_heads (key-value heads for GQA)

Example configurations:
    ~1B:  n_layers=24, n_embd=2048, n_heads=16, n_kv_heads=8
    ~2B:  n_layers=32, n_embd=2560, n_heads=16, n_kv_heads=8
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LLaMAConfig:
    """Configuration for the LLaMA-style model."""
    vocab_size: int = 32000          # tokenizer vocabulary size
    seq_len: int = 2048              # maximum sequence length
    n_layers: int = 24               # number of transformer blocks
    n_embd: int = 2048               # embedding dimension
    n_heads: int = 16                # number of attention heads
    n_kv_heads: int = 8              # number of KV heads (GQA)
    hidden_dim: int = 0              # FFN hidden dim (0 = auto from 4 * n_embd / 3)
    norm_eps: float = 1e-5           # RMSNorm / LayerNorm epsilon
    rope_base: float = 10000.0       # RoPE base frequency
    dropout: float = 0.1             # dropout rate

    def __post_init__(self) -> None:
        if self.hidden_dim == 0:
            self.hidden_dim = int(4 * self.n_embd / 3)


# ---------------------------------------------------------------------------
# Utility: Precompute RoPE cos/sin
# ---------------------------------------------------------------------------

def precompute_rope(
    dim: int,
    seq_len: int,
    base: float = 10000.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables for Rotary Positional Embeddings.

    Args:
        dim: Half the embedding dimension (used per head).
        seq_len: Maximum sequence length.
        base: Base for the frequency scaling.
        device: Target device.

    Returns:
        (cos, sin) tensors of shape (seq_len, dim).
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


# ---------------------------------------------------------------------------
# Normalization: RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    More stable and slightly faster than LayerNorm.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


# ---------------------------------------------------------------------------
# Feed-forward: SwiGLU
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit (SwiGLU) feed-forward network.

    FFN(x) = (x @ W) * SiLU((x @ V)) @ O
    """

    def __init__(self, n_embd: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)   # gate
        self.w2 = nn.Linear(n_embd, hidden_dim, bias=False)   # value
        self.w3 = nn.Linear(hidden_dim, n_embd, bias=False)   # output
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


# ---------------------------------------------------------------------------
# Attention: Multi-Query / Grouped-Query Attention with RoPE
# ---------------------------------------------------------------------------

class LLaMAAttention(nn.Module):
    """Multi-head attention with grouped-query attention (GQA) and RoPE."""

    def __init__(self, config: LLaMAConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_heads == 0
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_kv_groups = config.n_heads // config.n_kv_heads
        self.head_dim = config.n_embd // config.n_heads
        self.dim = config.n_embd

        # Projections
        self.wq = nn.Linear(config.n_embd, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Precompute RoPE tables
        self.register_buffer("cos", torch.empty(1, 1, config.seq_len, self.head_dim))
        self.register_buffer("sin", torch.empty(1, 1, config.seq_len, self.head_dim))
        self._update_rope_buffers(config.seq_len, config.rope_base)

    def _update_rope_buffers(self, seq_len: int, base: float) -> None:
        cos, sin = precompute_rope(self.head_dim, seq_len, base, device=self.cos.device)
        self.cos[:, :, :seq_len, :] = cos.unsqueeze(0).unsqueeze(0)
        self.sin[:, :, :seq_len, :] = sin.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary positional embeddings."""
        split = x.shape[-1] // 2
        x1, x2 = x[..., :split], x[..., split:]
        return torch.cat(
            [x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q = self._apply_rope(q, self.cos[:, :, :T, :], self.sin[:, :, :T, :])
        k = self._apply_rope(k, self.cos[:, :, :T, :], self.sin[:, :, :T, :])

        # Expand KV heads to match Q heads (GQA)
        if self.n_kv_groups > 1:
            k = k.repeat_interleave(self.n_kv_groups, dim=2)
            v = v.repeat_interleave(self.n_kv_groups, dim=2)

        # Scaled dot-product attention
        attn_output = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0.0,
        )

        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.dim)
        return self.wo(attn_output)


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class LLaMABlock(nn.Module):
    """One transformer block: attention + FFN with pre-norm."""

    def __init__(self, config: LLaMAConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = LLaMAAttention(config)
        self.ffn_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.ffn = SwiGLU(config.n_embd, config.hidden_dim, dropout=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------------------------
# Full LLaMA Model
# ---------------------------------------------------------------------------

class LLaMA(nn.Module):
    """Full LLaMA-style decoder model.

    Architecture:
        Token Embedding → Transformer Blocks (pre-norm) → RMSNorm → Linear Head
    """

    def __init__(self, config: LLaMAConfig | None = None) -> None:
        super().__init__()
        self.config = config or LLaMAConfig()
        self.embed_table = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        self.dropout = nn.Dropout(self.config.dropout)

        self.blocks = nn.ModuleList([
            LLaMABlock(self.config)
            for _ in range(self.config.n_layers)
        ])

        self.norm = RMSNorm(self.config.n_embd, eps=self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)

        # Weight tying
        self.embed_table.weight = self.lm_head.weight

        # Initialize
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            idx: Input token indices of shape (B, T).

        Returns:
            Logits of shape (B, T, vocab_size).
        """
        B, T = idx.shape

        # Embed
        x = self.embed_table(idx)
        x = self.dropout(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive text generation with KV cache."""
        for _ in range(max_new_tokens):
            # Crop sequence to max context
            cond = idx if idx.size(1) <= self.config.seq_len else idx[:, -self.config.seq_len:]
            logits = self.forward(cond)
            logits = logits[:, -1, :]

            if top_k is not None:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, [-1]]] = -float("Inf")

            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                idx_next = logits.argmax(dim=-1, keepdim=True)

            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ---------------------------------------------------------------------------
# Configuration presets
# ---------------------------------------------------------------------------

def llama_config_1b() -> LLaMAConfig:
    """~1B parameter configuration."""
    return LLaMAConfig(
        vocab_size=32000,
        seq_len=2048,
        n_layers=24,
        n_embd=2048,
        n_heads=16,
        n_kv_heads=8,
    )


def llama_config_2b() -> LLaMAConfig:
    """~2B parameter configuration."""
    return LLaMAConfig(
        vocab_size=32000,
        seq_len=4096,
        n_layers=32,
        n_embd=2560,
        n_heads=16,
        n_kv_heads=8,
    )


# ---------------------------------------------------------------------------
# Main: Quick parameter count and sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("LLaMA-Style Model Parameter Count")
    print("=" * 60)

    for name, cfg_factory in [("1B", llama_config_1b), ("2B", llama_config_2b)]:
        cfg = cfg_factory()
        model = LLaMA(cfg)
        total = model.total_parameters()
        trainable = model.trainable_parameters()
        size_mb = total * 4 / (1024 ** 2)  # float32
        print(f"\n  {name}: {total:,} params ({trainable:,} trainable)")
        print(f"  ~{size_mb:.0f} MB (float32)  |  ~{size_mb / 2:.0f} MB (float16)")
        print(f"  n_layers={cfg.n_layers}  n_embd={cfg.n_embd}  n_heads={cfg.n_heads}")

    print("\n" + "=" * 60)
    print("Sanity check: forward pass")
    print("=" * 60)

    cfg = llama_config_1b()
    model = LLaMA(cfg)
    dummy_input = torch.randint(0, cfg.vocab_size, (2, 64))
    with torch.no_grad():
        logits = model(dummy_input)
    print(f"  Input: {dummy_input.shape}  →  Logits: {logits.shape}")
    print("  Forward pass OK!")
