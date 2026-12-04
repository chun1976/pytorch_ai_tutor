#!/usr/bin/env python3
"""Step 20: tiny CLIP + image-conditioned caption decoder.

Two encoders map into one L2-normalised space:

    image (1×28×28) → CNN → 128-d
    caption tokens  → 2-layer Transformer (mean pool) → 128-d

CLIP training uses the symmetric InfoNCE objective with a learnable temperature.
The caption decoder then reuses the *frozen* image encoder and learns p(token |
image) with teacher forcing.

Both are intentionally small: the chapter measures whether the alignment and the
decoding pipeline work on MNIST, not whether they scale.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """Three conv blocks + global average pool. 28×28 → 128-d."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 7
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.features(images).flatten(1)
        return F.normalize(self.proj(feats), dim=-1)


class TextEncoder(nn.Module):
    """Token embedding + 2 Transformer layers + masked mean pool."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, max_len: int = 32,
                 n_layers: int = 2, n_heads: int = 4, ffn: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=ffn,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).unsqueeze(0)
        x = self.embed(tokens) + self.pos(positions)
        padding_mask = tokens == 0
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        mask = (~padding_mask).unsqueeze(-1).float()
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return F.normalize(self.proj(pooled), dim=-1)


class TinyCLIP(nn.Module):
    """Image/text encoders + learnable temperature; symmetric InfoNCE."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, max_len: int = 32) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim, max_len)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, images: torch.Tensor, tokens: torch.Tensor):
        image_emb = self.image_encoder(images)
        text_emb = self.text_encoder(tokens)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * image_emb @ text_emb.t()
        return logits, image_emb, text_emb

    def loss(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self(images, tokens)
        targets = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) +
                      F.cross_entropy(logits.t(), targets))

    @torch.no_grad()
    def embed_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.image_encoder(images)

    @torch.no_grad()
    def embed_text(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(tokens)


class CaptionDecoder(nn.Module):
    """Prefix token (image) + causal transformer over caption tokens."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, d_model: int = 128,
                 max_len: int = 32, n_layers: int = 2, n_heads: int = 4,
                 ffn: int = 256) -> None:
        super().__init__()
        self.max_len = max_len
        self.image_prefix = nn.Linear(embed_dim, d_model)
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len + 1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, image_emb: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Inputs: image + tokens[:-1]; outputs logits for tokens[1:] positions."""
        batch = tokens.size(0)
        prefix = self.image_prefix(image_emb).unsqueeze(1)          # (B,1,d)
        inputs = self.token_embed(tokens[:, :-1])                   # (B,L-1,d)
        x = torch.cat([prefix, inputs], dim=1)                      # (B,L,d)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = x + self.pos(positions)
        mask = torch.triu(torch.full((x.size(1), x.size(1)), float("-inf"),
                                     device=x.device), diagonal=1)
        x = self.decoder(x, mask=mask)
        return self.head(x)

    def loss(self, image_emb: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        logits = self(image_emb, tokens)
        # Position 0 is the image prefix; positions 1.. predict tokens[1:].
        logits = logits[:, 1:, :]
        targets = tokens[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               targets.reshape(-1), ignore_index=0)

    @torch.no_grad()
    def generate(self, image_emb: torch.Tensor, max_new_tokens: int = 32,
                 start_id: int = 1, eos_id: int = 2) -> torch.Tensor:
        """Greedy decode from the image prefix; stops per row at <eos>."""
        batch = image_emb.size(0)
        generated = torch.full((batch, 1), start_id, dtype=torch.long,
                               device=image_emb.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=image_emb.device)
        for _ in range(max_new_tokens):
            logits = self(image_emb, torch.cat([generated, torch.zeros(
                batch, 1, dtype=torch.long, device=image_emb.device)], dim=1))
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_id], dim=1)
            finished |= next_id.squeeze(1) == eos_id
            if bool(finished.all()):
                break
        return generated[:, 1:]
