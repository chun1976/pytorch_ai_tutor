import torch
import torch.nn as nn

class SimpleRouter(nn.Module):
    def __init__(self, d_model, num_experts):
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts)  # Router: 输入→专家分数

    def forward(self, x):  # x: (B, N, D)
        logits = self.gate(x)  # (B, N, num_experts)
        probs = torch.softmax(logits, dim=-1)  # 路由概率
        topk_probs, topk_indices = torch.topk(probs, k=2, dim=-1)  # 选Top-2专家（可参数化k）
        return topk_probs, topk_indices  # 返回概率和索引

class Expert(nn.Module):  # 每个专家是一个MLP
    def __init__(self, d_model, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

class MoELayer(nn.Module):
    def __init__(self, d_model, num_experts=8, k=2, aux_loss_weight=0.01):
        super().__init__()
        self.router = SimpleRouter(d_model, num_experts)
        self.experts = nn.ModuleList([Expert(d_model, d_model*4) for _ in range(num_experts)])
        self.k = k
        self.aux_loss_weight = aux_loss_weight

    def forward(self, x, writer=None, global_step=None):  # 支持TensorBoard
        B, N, D = x.shape
        probs, indices = self.router(x)  # (B,N,k), (B,N,k)

        # 负载均衡损失 (aux_loss): 鼓励均匀路由（简化版entropy-based）
        gate_probs = probs.mean(dim=(0,1))  # 专家平均概率 (num_experts,)
        aux_loss = torch.mean(gate_probs) * torch.log(torch.mean(gate_probs))  # 简化版
        aux_loss *= self.aux_loss_weight

        # 激活专家计算 (稀疏实现，简化版；实际生产用scatter/gather优化)
        outputs = torch.zeros_like(x)  # (B,N,D)
        for i in range(self.k):
            # 为每个Top-K专家收集输入（展平处理）
            flat_idx = indices[:,:,i].view(-1)  # (B*N,)
            selected_x = torch.zeros((B*N, D), device=x.device)
            selected_x.scatter_(0, flat_idx.unsqueeze(1).expand(-1, D), x.view(-1, D))  # 收集激活输入
            # 注意：实际中需mask非激活，但这里简化假设逐专家调用（低效，但易懂）
            for exp_id in range(len(self.experts)):
                mask = (flat_idx == exp_id)
                if mask.any():
                    exp_in = selected_x[mask]
                    exp_out = self.experts[exp_id](exp_in)
                    outputs.view(-1, D)[mask] += exp_out * probs[:,:,i].view(-1).unsqueeze(1)[mask]

        # TensorBoard日志 (路由分布)
        if writer:
            writer.add_histogram('moe/router_probs', probs.view(-1), global_step)

        return outputs, aux_loss  # 返回输出 + aux_loss (加到总loss)