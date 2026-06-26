#!/usr/bin/env python3
"""
Step 08 - 大型 ViT 模型（教学注释版）
======================================
用于大规模训练演示的稍大 ViT（d_model=512, num_layers=12）。
"""
import torch
import torch.nn as nn


class LargeViT(nn.Module):
    '''
    1. LargeViT — 为什么用 nn.TransformerEncoderLayer？
       与 step03/05 中手动实现的 TransformerBlock 不同，
       这里使用 PyTorch 内置的 nn.TransformerEncoderLayer。
       
       优势：
       - 经过充分测试，bug 少
       - 性能优化（内部使用 fused operations）
       - 代码更简洁
       
       劣势：
       - 灵活性较低（不能轻易替换注意力机制）
       - 不返回注意力权重（无法可视化）
       
       适合场景：
       - 大规模训练时追求性能和稳定性
       - 不需要注意力可视化
    '''
    def __init__(self, patch_size=7, d_model=512, num_heads=8, num_layers=12, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

        '''
        2. nn.TransformerEncoderLayer
           参数说明：
           - d_model：隐藏维度（512）
           - nhead：注意力头数（8）
           - dim_feedforward：FFN 中间维度（2048 = 512 * 4）
           - dropout：丢弃率（0.1）
           - batch_first=True：输入格式为 (B, N, D) 而非 (N, B, D)
           
           内部结构：
           MultiHeadAttention -> Add&Norm -> FFN -> Add&Norm
           使用 Pre-LN 架构（PyTorch 2.0+ 默认）
        '''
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
