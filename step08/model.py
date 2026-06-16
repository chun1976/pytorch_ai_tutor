#!/usr/bin/env python3
"""
Step 08 - 大型 ViT 模型
=========================
用于大规模训练演示的稍大 ViT（d_model=512, num_layers=12）。
"""
import torch
import torch.nn as nn


class LargeViT(nn.Module):
    """稍大的 ViT 用于展示大规模训练。"""
    def __init__(self, patch_size=7, d_model=512, num_heads=8, num_layers=12, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
                dropout=dropout, batch_first=True
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.mlp_head = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = x.mean(dim=1)
        return self.mlp_head(x)
