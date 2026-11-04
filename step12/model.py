#!/usr/bin/env python3
"""
Step 12: GPT Pretraining Model — pure PyTorch (no transformers).

Components:
  - GPTConfig          : dataclass with all hyper-parameters
  - RMSNorm            : root-mean-square layer normalisation (NoBias)
  - GatedSwiGLU        : w2( SiLU(w1(x)) ⊗ w3(x) )
  - CausalSelfAttention: GQA + RoPE + scaled_dot_product_attention
  - DecoderBlock       : pre-norm residual
  - GPT                : embedding → blocks → norm → lm_head

Designed to be runnable on CPU (cuDNN is broken on this machine).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Config
# ============================================================
@dataclass(frozen=True, slots=True)
class GPTConfig:
    """Decoder-only GPT config."""

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    vocab_size: int = 4096
    max_seq_len: int = 512
    n_kv_heads: int | None = None  # GQA: must divide n_heads; None → same as n_heads
    ffn_hidden: int | None = None  # None → round(8*d/3/64)*64
    dropout: float = 0.0
    tie_weights: bool = True
    norm_type: str = "rmsnorm"   # "rmsnorm" | "layernorm"

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        if self.n_kv_heads is None:
            object.__setattr__(self, "n_kv_heads", self.n_heads)
        assert self.n_kv_heads > 0, "n_kv_heads must be positive"
        assert self.n_heads % self.n_kv_heads == 0, "n_kv_heads must divide n_heads"
        if self.ffn_hidden is None:
            object.__setattr__(
                self, "ffn_hidden",
                round(8 * self.d_model / 3 / 64) * 64,
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


# ============================================================
# 2. RMSNorm
# ============================================================
class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation with learnable scale.

    Formula:  y = x / sqrt(mean(x^2) + eps) * scale
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.scale


# ============================================================
# 3. GatedSwiGLU FFN
# ============================================================
class GatedSwiGLU(nn.Module):
    """Gated SwiGLU feed-forward network.

    Formula:  y = w2( SiLU(w1(x)) ⊗ w3(x) )
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


# ============================================================
# 4. Causal Self-Attention with GQA & RoPE
# ============================================================
class CausalSelfAttention(nn.Module):
    """Causal self-attention with GQA and RoPE.

    GQA (Grouped-Query Attention) math:
      - Q has n_heads heads, each of dim head_dim = d_model / n_heads
      - K/V have n_kv_heads heads (n_kv_heads ≤ n_heads), same head_dim
      - To compute attention, K and V are repeated (n_heads / n_kv_heads)
        times along the head dimension so that all heads share the same
        key/value groups.

    RoPE (Rotary Positional Encoding):
      - Each pair (x_{2i}, x_{2i+1}) is rotated by angle θ_i * position
      - Applied to Q and K before dot-product attention
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.repeat_kvs = self.n_heads // self.n_kv_heads

        # Projections (no bias, matching LLaMA convention)
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_k = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=False)

        self.attn_dropout = nn.Dropout(config.dropout)

        # Precompute RoPE cos/sin buffers
        self._build_rope_buffers(config.max_seq_len)

    def _build_rope_buffers(self, max_seq_len: int) -> None:
        """Precompute rotary embedding cos/sin tables."""
        inv_freq = 1.0 / (10000 ** (
            torch.arange(0, self.head_dim, 2).float() / self.head_dim
        ))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)          # (max_seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)   # (max_seq_len, head_dim)
        self.register_buffer("rope_cos", emb.cos().unsqueeze(0).unsqueeze(0))  # (1,1,T,D)
        self.register_buffer("rope_sin", emb.sin().unsqueeze(0).unsqueeze(0))

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to (B, H, T, D) tensor."""
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2:]
        cos = self.rope_cos[..., : x.size(2), : self.head_dim // 2]
        sin = self.rope_sin[..., : x.size(2), : self.head_dim // 2]
        return torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos,
        ], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # Project to Q/K/V
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)     # (B,H,T,D)
        k = self.W_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,KH,T,D)
        v = self.W_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q = self._apply_rope(q)
        k = self._apply_rope(k)

        # GQA: repeat K/V heads to match Q heads
        if self.repeat_kvs > 1:
            k = k.repeat_interleave(self.repeat_kvs, dim=1)
            v = v.repeat_interleave(self.repeat_kvs, dim=1)

        # Scaled dot-product attention with causal mask
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads and output projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.attn_dropout(self.W_o(attn_output))


# ============================================================
# 5. Decoder Block (pre-norm residual)
# ============================================================
class DecoderBlock(nn.Module):
    """Decoder block with pre-normalisation and residual connections.

    x = x + attn(LN(x))
    x = x + ff (LN(x))
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        Norm = RMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.norm1 = Norm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = Norm(config.d_model)
        self.ff = GatedSwiGLU(config.d_model, config.ffn_hidden, dropout=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# ============================================================
# 6. GPT Model
# ============================================================
class GPT(nn.Module):
    """Complete decoder-only language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])

        # Final normalisation
        Norm = RMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.norm = Norm(config.d_model)

        # LM head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: lm_head.weight IS embed.weight (same Parameter object)
        if config.tie_weights:
            self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.scale)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> dict:
        """Forward pass.

        Args:
            input_ids: (B, T) token IDs
            labels:    (B, T) target token IDs (shifted internally)

        Returns:
            dict with 'logits' (B, T, vocab_size) and 'loss' (scalar or None)
        """
        x = self.embed(input_ids)          # (B, T, d_model)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)                   # (B, T, d_model)
        logits = self.lm_head(x)           # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Shift: predict position t+1 from position t
            logits_shift = logits[:, :-1, :].reshape(-1, logits.size(-1))
            labels_shift = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(logits_shift, labels_shift, ignore_index=-100)

        return {"logits": logits, "loss": loss}

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive generation.

        Args:
            input_ids:       (B, T_prompt) starting tokens
            max_new_tokens:  number of tokens to generate
            temperature:     sampling temperature (≤0 → greedy)
            top_k:           top-k filtering (None = disabled)

        Returns:
            (B, T_prompt + max_new_tokens)
        """
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            # Crop to max_seq_len if needed
            crop = min(generated.size(1), self.config.max_seq_len)
            x_crop = generated[:, -crop:]

            result = self.forward(x_crop)
            logits = result["logits"][:, -1, :]          # (B, vocab_size)

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            if temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, idx_next], dim=1)

        return generated

    def param_count(self) -> int:
        """Total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Parameter count, optionally excluding embedding."""
        total = 0
        for name, param in self.named_parameters():
            if non_embedding and "embed" in name:
                continue
            total += param.numel()
        return total


# ============================================================
# Smoke test
# ============================================================
if __name__ == "__main__":
    config = GPTConfig(d_model=64, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=64, n_kv_heads=4)
    model = GPT(config)
    print(f"Params: {model.param_count():,}")
    ids = torch.randint(0, config.vocab_size, (2, 16))
    out = model(ids, labels=ids)
    print(f"Loss: {out['loss'].item():.4f}")
    print(f"Logits shape: {out['logits'].shape}")
