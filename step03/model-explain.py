# model.py
# 导入 PyTorch 核心库，用于张量计算和自动微分。
import torch
# 导入神经网络模块（如 Linear, LayerNorm, Module 等），用于构建模型。
import torch.nn as nn
# 函数式接口（如 F.softmax, F.gelu）
import torch.nn.functional as F
# 用于数学计算，例如 math.sqrt() 在缩放点积注意力中使用。
import math

# 多头自注意力机制（Transformer 的核心）
class MultiHeadAttention(nn.Module):
    '''
    初始化方法，接收两个关键参数：
    d_model：模型的隐藏维度（即 token 的向量长度），默认 512。
    num_heads：多头注意力的“头”数，默认 8。
    '''
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        '''
        硬性约束：d_model 必须能被 num_heads 整除，因为要均分到每个头。
            例如：512 ÷ 8 = 64 → 每个头处理 64 维。
        '''
        assert d_model % num_heads == 0     # 硬性要求
        self.d_model = d_model              # 总维度，例如 512     001
        self.num_heads = num_heads          # # 头数，例如 8
        self.d_k = d_model // num_heads     # 每个头的维度，256     003
        '''
        核心约束：
        d_model 必须被 num_heads 整除 → 因为我们要把它均匀切成 num_heads 份，每一份就是 d_k（也叫 d_v）。
        ViT-Base 就是 768 → 12 头 → 每头 64 维；这里默认 512 → 8 头 → 每头 64 维。
        '''

        '''
        定义 4 个线性变换层：
            W_q, W_k, W_v：将输入分别投影到 Query、Key、Value 空间。
            W_o（output projection）：将多头拼接后的结果映射回 d_model 维度。
            💡 为什么是 4 个？

            Q/K/V 是不同视角的表示（可学习）。
            W_o 实现“多头融合”，是原始论文中的标准设计。
        '''
        self.W_q = nn.Linear(d_model, d_model)      # Q 线性变换        
        self.W_k = nn.Linear(d_model, d_model)      # K 线性变换
        self.W_v = nn.Linear(d_model, d_model)      # V 线性变换
        self.W_o = nn.Linear(d_model, d_model)      # 输出合并线性层

    # 核心计算函数：scaled_dot_product_attention
    '''
    Q: [batch, heads, seq_len, d_k]
    K.transpose(-2,-1): [batch, heads, d_k, seq_len]
    matmul 后 → attn_scores: [batch, heads, seq_len, seq_len]
    除以 √d_k → 缩放点积，防止 d_k 太大时 softmax 梯度消失（论文第 3.2.1 节核心贡献）
    实现 缩放点积注意力（Scaled Dot-Product Attention），Transformer 的核心公式。
    '''
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        '''
        计算注意力分数：
            Q @ K^T 得到 [batch, heads, seq_len, seq_len] 的相似度矩阵。
            除以 √d_k 防止 softmax 梯度消失（当 d_k 大时，点积值过大导致 softmax 饱和）。
        '''
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        '''
        支持 mask（如 Decoder 中防止看未来 token），但 ViT 不需要 mask（因为是全局自注意力）。
        -1e9 是一个很大的负数，softmax 后接近 0。
        '''
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # 对最后一个维度（即 key 序列）做 softmax，得到注意力权重。
        attn_weights = F.softmax(attn_scores, dim=-1)
        '''
        用权重加权 Value，得到输出。
        返回 output 和 attn_weights（后者可用于可视化注意力图）。
        '''
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

    # forward 主干流程（最难也是最精彩的部分）
    def forward(self, x):
        # 第一步：生成 Q、K、V 并拆头
        batch_size = x.size(0)      # [B, seq_len, d_model]
        '''
        # 分解动作如下：
        Q = self.W_q(x)                        # [B, seq_len, d_model]
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k)   # [B, seq_len, heads, d_k]
        Q = Q.transpose(1, 2)                  # [B, heads, seq_len, d_k] ← 标准形状

        # view + transpose 的魔法：

        view 先把 d_model 维度切成 (num_heads, d_k)
        transpose(1,2) 把 heads 维度提前，便于并行计算所有头
        '''
        Q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # [B, heads, seq_len, d_k]
        K = self.W_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)  # [B, heads, seq_len, d_k] 
        V = self.W_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # 第二步：执行缩放点积注意力
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V)
        '''
          第三步：把多头拼接回去,分解动作：
          attn_output = attn_output.transpose(1, 2)      # [B, seq_len, heads, d_k]
            attn_output = attn_output.contiguous()         # 重要！让内存连续
            attn_output = attn_output.view(batch_size, -1, self.d_model)
            # → [B, seq_len, d_model]
        '''
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        '''
        为什么需要 contiguous()？
            transpose 后的张量在内存中是“跨步”的，view 要求内存连续，否则会报错。
            最后一步：输出投影

        transpose 后的张量在内存中是“跨步”的，view 要求内存连续，否则会报错。
         最后一步：输出投影
        '''
        return self.W_o(attn_output), attn_weights  # 返回权重用于可视化

# 一个完整的 Transformer 编码器块（含注意力 + 前馈网络 + LayerNorm + 残差连接）
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        # 多头自注意力子层。
        self.attention = MultiHeadAttention(d_model, num_heads)
        '''
        两个 LayerNorm，分别用于注意力后和前馈网络后。
            注意：这里是 Post-LN 结构（先残差再 norm），而原始 ViT 用的是 Pre-LN（先 norm 再子层）。不过这里代码是 Post-LN。
        '''
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        '''
        前馈网络（Feed-Forward Network）：
            先升维到 d_ff（默认 2048，通常是 d_model * 4）
            GELU 激活函数（ViT 和 BERT 使用 GELU，而非 ReLU）
            再降维回 d_model
        '''
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        # Dropout 用于正则化，防止过拟合。
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        '''
        残差连接 + LayerNorm：
            x + attn_output：残差
            dropout：对注意力输出加 dropout
            norm1：LayerNorm
        '''
        attn_output, attn_weights = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))
        # 同样对前馈网络做残差 + dropout + LayerNorm。
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))
        # 返回输出和注意力权重（用于可视化或分析）。
        return x, attn_weights

# 完整的 ViT 模型（含 patch embedding、位置编码、多个 Transformer 块、分类头）
class VisionTransformer(nn.Module):
    def __init__(self, patch_size=7, d_model=512, num_heads=8, num_layers=2):
        super().__init__()
        '''
        Patch Embedding：用卷积实现图像分块。
            输入通道：1（MNIST 是灰度图）
            输出通道：d_model
            kernel_size = stride = patch_size → 无重叠地将图像切成 patch。
            例如：28×28 图像，patch_size=7 → 输出 feature map 为 4×4，共 16 个 patch。
            ✅ 这是 ViT 的标准做法：把每个 patch 当作一个 “token”。
        '''
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        # 计算 patch 数量（假设输入是 28×28，MNIST 尺寸）。
        # 例如：28//7=4 → 4×4=16 个 patch。
        num_patches = (28 // patch_size) ** 2
        '''
        可学习的位置编码（Positional Embedding）：
            形状 [1, num_patches, d_model]
            加到 patch embeddings 上，提供位置信息（因为 Transformer 本身无序）。
            ⚠️ 注意：这里没有加 [class] token！而是直接对所有 patch 做 全局平均池化 得到分类特征。
        '''
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model))
        self.transformer = nn.ModuleList([
            TransformerBlock(d_model, num_heads) for _ in range(num_layers)
        ])
        # 分类头：将最终特征映射到 10 个类别（MNIST 有 10 个数字）。
        self.mlp_head = nn.Linear(d_model, 10)

    # 整个模型的总指挥。把整张图从像素 → patch → 序列 → 全局理解 → 分类
    def forward(self, x):
        '''
        输入 x: [B, 1, 28, 28]
        输出: [B, d_model, H', W']，其中 H' = W' = 28 // patch_size
        '''
        x = self.patch_embed(x)                    # (B,1,28,28) → (B,512,4,4)
        '''
        flatten(2): 将最后两个维度（H', W'）展平 → [B, d_model, num_patches]
        transpose(1,2): → [B, num_patches, d_model]，符合 Transformer 输入格式。
        '''
        x = x.flatten(2).transpose(1, 2)           # (B,512,16) → (B,16,512)
        # 加上位置编码（广播机制自动对 batch 维度扩展）。
        x = x + self.pos_embed

        # 依次通过每个 Transformer 块，并收集每层的注意力权重（可用于可视化哪一层关注哪些 patch）。
        attn_weights_list = []
        for block in self.transformer:
            x, attn_weights = block(x)
            attn_weights_list.append(attn_weights)

        '''
        对所有 patch 的特征取平均，得到一个 [B, d_model] 的全局表示。
        替代了 [class] token，简化设计。
        '''
        x = x.mean(dim=1)                          # 全局平均池化
        logits = self.mlp_head(x)
        # 输出分类 logits 和所有层的注意力权重。
        return logits, attn_weights_list
