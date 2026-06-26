# Scalable Vision Transformer for Scaling Law Experiments
# ==========================================================
# This module implements a configurable Transformer encoder that can be
# scaled across many orders of magnitude (tiny → large). Used for
# reproducing Kaplan/Chinchilla scaling law experiments.
#
# Key design: all hyperparameters are exposed as constructor args so that
# we can sweep them systematically in scaling_laws.py.

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Multi-Head Self-Attention
# ============================================================
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention."""

    def __init__(self, d_model: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.W_o(attn_output)


# ============================================================
# 2. Transformer Encoder Block
# ============================================================
class TransformerBlock(nn.Module):
    """Single Transformer encoder block with pre-LayerNorm."""

    def __init__(self, d_model: int = 512, num_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.ff(self.norm2(x))
        return x


# ============================================================
# 3. Scalable Vision Transformer
# ============================================================
class ScalableVisionTransformer(nn.Module):
    """
    Vision Transformer that can be scaled across many configurations.

    For MNIST (28x28 grayscale):
        - patch_size=7 → 16 patches (4x4 grid)
        - patch_size=4 → 49 patches (7x7 grid)

    The parameter count scales approximately as:
        params ~ seq_len * d_model^2 * num_layers

    So we can sweep d_model, num_layers, and num_heads systematically.
    """

    def __init__(
        self,
        patch_size: int = 7,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.1,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_ff = d_ff or d_model * 4
        self.num_classes = num_classes

        # Compute sequence length from image size and patch size
        img_size = 28  # MNIST is always 28x28
        num_patches = (img_size // patch_size) ** 2
        self.seq_len = num_patches

        # Patch embedding via Conv2d
        self.patch_embed = nn.Conv2d(
            1, d_model, kernel_size=patch_size, stride=patch_size
        )

        # Learnable positional encoding
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)

        # Dropout after embeddings
        self.embed_dropout = nn.Dropout(dropout)

        # Transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, self.d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Classification head (global average pooling → linear)
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize positional encoding and classifier weights."""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 1, 28, 28)

        Returns:
            Logits of shape (B, num_classes)
        """
        # Patch embedding
        x = self.patch_embed(x)  # (B, d_model, num_patches_sqrt, num_patches_sqrt)
        x = x.permute(0, 2, 3, 1).flatten(1, 2)  # (B, seq_len, d_model)
        x = x + self.pos_embed
        x = self.embed_dropout(x)

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        # Global average pooling
        x = x.mean(dim=1)  # (B, d_model)

        # Classification
        return self.classifier(x)

    def param_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def flops_per_sample(self, seq_len: int | None = None) -> int:
        """
        Estimate FLOPs for a single forward pass.

        Approximation:
            - Self-attention: 2 * seq_len * d_model^2 (QK^T + AV)
            - FFN: 2 * seq_len * d_model * d_ff (two linear layers)
            - Per layer: num_heads * (QK^T + AV) + FFN
            - Total: num_layers * per_layer_flops + embed + classifier
        """
        sl = seq_len or self.seq_len
        dm = self.d_model
        df = self.d_ff
        nl = self.num_layers

        # Self-attention FLOPs per layer: 2 * seq * d_model^2 (matrix mults)
        attn_flops = 2 * sl * dm * dm

        # FFN FLOPs per layer: 2 * seq * d_model * d_ff
        ffn_flops = 2 * sl * dm * df

        # Per layer total
        per_layer = attn_flops + ffn_flops

        # Total across all layers
        total = nl * per_layer

        # Add patch embedding (conv) and classifier FLOPs
        total += 2 * dm * (28 // self.patch_size) ** 2  # conv approx
        total += 2 * dm * self.num_classes  # classifier

        return total


# ============================================================
# 4. Helper: compute Chinchilla-style FLOPs
# ============================================================
def compute_training_flops(
    model: ScalableVisionTransformer,
    seq_len: int,
    num_tokens: int,
    num_classes: int = 10,
) -> int:
    """
    Estimate total FLOPs for training on num_tokens tokens.

    Following Kaplan et al. and Chinchilla paper conventions:
        FLOPs ≈ 6 * N * L * D^2  (for transformer, including backward pass)
    where N = params, L = layers, D = d_model.

    But we use the model's own flops_per_sample method and multiply by tokens.
    """
    fwd_flops = model.flops_per_sample(seq_len)
    # Training FLOPs ≈ 6 * forward FLOPs (forward + backward + optimizer step)
    return fwd_flops * num_tokens * 6
