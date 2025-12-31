# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=384, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B = x.size(0)
        Q = self.W_q(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_k)
        return self.W_o(attn_output), attn_weights

class TransformerBlock(nn.Module):
    def __init__(self, d_model=384, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model*4),
            nn.GELU(),
            nn.Linear(d_model*4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, attn_weights = self.attn(x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights

class VisionTransformer(nn.Module):
    def __init__(self, patch_size=7, d_model=384, num_heads=8, num_layers=6):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))

        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads) for _ in range(num_layers)
        ])

        self.mlp_head = nn.Linear(d_model, 10)

        # 关键一行，解决 visualize 报错
        self.num_layers = num_layers

    def forward(self, x):
        x = self.patch_embed(x)                    # (B, C, H, W)
        x = x.flatten(2).transpose(1, 2)           # (B, N, C)
        x = x + self.pos_embed

        attn_weights_list = []
        for block in self.transformer:
            x, attn_w = block(x)
            attn_weights_list.append(attn_w)

        x = x.mean(dim=1)  # global average pooling
        logits = self.mlp_head(x)
        return logits, attn_weights_list