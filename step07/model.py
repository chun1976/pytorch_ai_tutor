# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):  # 复用原有
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

    def forward(self, x):
        batch_size = x.size(0)

        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(attn_output), attn_weights

class MoEBlock(nn.Module):  # 新增：MoE层，替换原FFN
    def __init__(self, d_model=512, num_experts=8, d_ff=2048, top_k=2, aux_loss_weight=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight
        
        # 路由器：简单Linear层
        self.router = nn.Linear(d_model, num_experts)
        
        # 专家：每个是独立的FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)  # (tokens, d_model)
        num_tokens = x_flat.size(0)

        # 路由分数
        router_logits = self.router(x_flat)              # (tokens, num_experts)
        router_probs = F.softmax(router_logits, dim=-1)  # (tokens, num_experts)

        # 选 Top-K
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (tokens, k)

        # ------------------------------------------------------
        # 修复：正确的负载均衡辅助损失（Mixtral / GShard 风格）
        # 统计每个专家被多少 token 选中（top-k 内出现即算）
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            expert_counts += torch.bincount(
                topk_indices[:, k],
                minlength=self.num_experts
            ).float()

        f_i = expert_counts / num_tokens               # 选中比例 (num_experts,)
        P_i = router_probs.mean(dim=0)                 # 平均路由概率 (num_experts,)

        aux_loss = self.num_experts * (f_i * P_i).sum() # scalar
        # ------------------------------------------------------

        # 输出计算（保持不变）
        output = torch.zeros_like(x_flat)
        
        # 更高效的写法（推荐）：使用 scatter/gather 或 masked_select
        # 这里保留原逻辑，但可优化为 batch 处理
        for k in range(self.top_k):
            # 取出第 k 名的专家索引和对应概率
            expert_idx = topk_indices[:, k]               # (tokens,)
            prob_k = topk_probs[:, k]                     # (tokens,)

            # 为每个 token 选择对应专家
            expert_out = torch.zeros_like(x_flat)
            
            # 循环专家（实际生产中可用 torch.index_select 优化）
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    expert_in = x_flat[mask]
                    expert_out[mask] = self.experts[e](expert_in)

            output += expert_out * prob_k.unsqueeze(-1)

        output = output.view(batch_size, seq_len, d_model)
        return output, aux_loss * self.aux_loss_weight

class TransformerBlock(nn.Module):  # 修改：用MoE替换原FFN
    def __init__(self, d_model=512, num_heads=8, num_experts=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.moe = MoEBlock(d_model, num_experts, d_ff)  # 用MoE替换ff
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))
        
        moe_output, aux_loss = self.moe(x)  # MoE返回output + aux_loss
        x = self.norm2(x + self.dropout(moe_output))
        return x, attn_weights, aux_loss  # 多返回aux_loss

class VisionMoE(nn.Module):  # 继承ViT，但用MoE TransformerBlock
    def __init__(self, patch_size=7, d_model=384, num_heads=8, num_layers=6, num_experts=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = (28 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))
        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads, num_experts) for _ in range(num_layers)
        ])
        self.mlp_head = nn.Linear(d_model, 10)

    def forward(self, x):
        x = self.patch_embed(x)  # (B, d_model, 4,4)
        x = x.flatten(2).transpose(1, 2)  # (B, 16, d_model)
        x = x + self.pos_embed

        attn_weights_list = []
        total_aux_loss = 0.0
        for block in self.transformer:
            x, attn_weights, aux_loss = block(x)
            attn_weights_list.append(attn_weights)
            total_aux_loss += aux_loss  # 累加aux_loss

        x = x.mean(dim=1)  # 全局平均池化
        logits = self.mlp_head(x)
        return logits, attn_weights_list, total_aux_loss  # 多返回total_aux_loss