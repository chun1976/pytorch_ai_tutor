import torch
import torch.nn as nn

# 从moe.py导入MoE
from moe import MoELayer

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=28, patch_size=7, in_channels=1, d_model=384):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)  # (B, D, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, D)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out), attn.mean(dim=1)  # 返回输出和注意力权重（预留可视化）

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = MoELayer(d_model)  # 用MoE替换原FFN
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, writer=None, global_step=None):
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + self.dropout(attn_out)
        ffn_out, aux_loss = self.ffn(self.norm2(x), writer, global_step)  # 获取aux_loss
        x = x + self.dropout(ffn_out)
        return x, attn_weights, aux_loss  # 返回aux_loss

class VisionTransformer(nn.Module):
    def __init__(self, img_size=28, patch_size=7, in_channels=1, d_model=384, num_heads=8, num_layers=6, num_classes=10, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.patch_embed.num_patches, d_model))
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x, writer=None, global_step=None):
        x = self.patch_embed(x) + self.pos_embed
        aux_losses = 0
        for block in self.blocks:
            x, attn_weights, aux_loss = block(x, writer, global_step)
            aux_losses += aux_loss  # 累加所有层的aux_loss
        x = self.norm(x).mean(dim=1)  # 全局平均池化
        return self.head(x), attn_weights, aux_losses / len(self.blocks)  # 返回logits、attn（预留）、平均aux_loss