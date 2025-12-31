import torch
import matplotlib.pyplot as plt
import numpy as np
from utils import get_device

def visualize_attention(model, data_loader, num_samples=3):
    model.eval()
    device = get_device()

    # 为了画热力图，固定显示 num_samples 行、每层一列
    fig, axs = plt.subplots(num_samples, model.num_layers, figsize=(3*model.num_layers, 3*num_samples))

    if num_samples == 1:
        axs = axs[None, :]  # 保证二维结构
    if model.num_layers == 1:
        axs = axs[:, None]

    with torch.no_grad():
        for sample_idx, (data, target) in enumerate(data_loader):
            if sample_idx >= num_samples:
                break

            data = data.to(device)
            _, attn_list = model(data, return_attn=True)

            # 取 batch 中第一个样本
            for layer_idx, attn in enumerate(attn_list):
                # attn shape: (batch, heads, T, T)
                attn_sample = attn[0]                 # (heads, T, T)
                attn_mean = attn_sample.mean(dim=0)   # head 平均 → (T, T)

                # 确保 reshape 不出意外（安全兜底）
                T = attn_mean.shape[0]
                attn_mean = attn_mean.reshape(T, T)

                ax = axs[sample_idx][layer_idx]
                ax.imshow(attn_mean.cpu().numpy(), cmap='hot')
                ax.set_title(f"Layer {layer_idx+1}")
                ax.axis("off")

    plt.tight_layout()
    plt.show()
