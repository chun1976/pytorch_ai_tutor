#!/usr/bin/env python3
"""
Advanced: 基础扩散模型（Diffusion Model）
==========================================
从零实现 DDPM（Denoising Diffusion Probabilistic Models），
包含前向加噪和反向去噪过程。

DDPM 核心思想：
1. 前向过程（Forward）：逐步给数据加高斯噪声，直到变成纯噪声
2. 反向过程（Reverse）：训练一个神经网络学习逐步去噪

参考：Ho et al., "Denoising Diffusion Probabilistic Models", 2020

用法：
    python advanced/diffusion/demo.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# 1. 噪声调度（Noise Schedule）
# ============================================================

class NoiseScheduler:
    """线性噪声调度器，管理 β（方差调度）和 α（累积信噪比）。

    β_t ∈ [β_min, β_max] 线性递增，控制每一步加多少噪声。
    α_t = 1 - β_t
    α_bar_t = ∏(α_i) for i=1..t
    """

    def __init__(self, num_steps: int = 100, beta_start: float = 0.0008, beta_end: float = 0.012) -> None:
        self.num_steps = num_steps
        # 线性调度
        betas = torch.linspace(beta_start, beta_end, num_steps)
        self.betas = betas
        self.alphas = 1.0 - betas
        # 累积信噪比 α_bar
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def get_alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        """获取指定时间步的 α_bar。"""
        return self.alpha_bars[t.clamp(0, self.num_steps - 1)]

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """前向采样：q(x_t | x_0) = N(x_t; √α_bar_t * x_0, (1-α_bar_t) * I)。

        直接采样公式：x_t = √α_bar_t * x_0 + √(1-α_bar_t) * ε, ε ~ N(0, I)
        """
        sqrt_alpha_bar = self.get_alpha_bar(t).sqrt()[:, None, None, None]
        sqrt_one_minus_alpha_bar = (1 - self.get_alpha_bar(t)).sqrt()[:, None, None, None]
        return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise


# ============================================================
# 2. 去噪网络（简化版 U-Net）
# ============================================================

class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码，用于时间步嵌入。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class SimpleUNet(nn.Module):
    """简化的 U-Net 用于扩散模型去噪。

    结构：
      Encoder → Bottleneck → Decoder
    每层包含：Conv → LayerNorm → SiLU → Conv
    时间步通过 MLP 注入到每层。
    """

    def __init__(self, in_channels: int = 1, dim: int = 64, time_dim: int = 128) -> None:
        super().__init__()

        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, dim, 3, padding=1),
            nn.LayerNorm((dim, 8, 8)),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1),
            nn.LayerNorm((dim * 2, 4, 4)),
            nn.SiLU(),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1),
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, 3, padding=1),
            nn.LayerNorm((dim * 4, 2, 2)),
            nn.SiLU(),
            nn.Conv2d(dim * 4, dim * 2, 3, padding=1),
        )

        # Decoder
        self.dec1 = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 2, 3, padding=1),  # 拼接 enc2 的 skip
            nn.LayerNorm((dim * 2, 4, 4)),
            nn.SiLU(),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1),  # 拼接 enc1 的 skip
            nn.LayerNorm((dim, 8, 8)),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

        # 输出层
        self.out = nn.Conv2d(dim, in_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W), t: (B,) → noise prediction (B, C, H, W)。"""
        # 时间嵌入
        t_emb = self.time_mlp(t)  # (B, time_dim)

        # Encoder
        h1 = self.enc1(x)  # (B, dim, 8, 8)
        h2 = self.enc2(h1)  # (B, dim*2, 4, 4)

        # Bottleneck
        h = self.bottleneck(h2)  # (B, dim*4, 2, 2)

        # Decoder with skip connections
        h = F.interpolate(h, size=(4, 4), mode="bilinear", align_corners=False)
        h = self.dec1(torch.cat([h, h2], dim=1))  # skip: (B, dim*2, 4, 4)
        h = F.interpolate(h, size=(8, 8), mode="bilinear", align_corners=False)
        h = self.dec2(torch.cat([h, h1], dim=1))  # skip: (B, dim, 8, 8)

        return self.out(h)


# ============================================================
# 3. DDPM 训练与采样
# ============================================================

class DDPM:
    """Denoising Diffusion Probabilistic Model。"""

    def __init__(
        self,
        model: nn.Module,
        num_steps: int = 100,
        beta_start: float = 0.0008,
        beta_end: float = 0.012,
    ) -> None:
        self.model = model
        self.scheduler = NoiseScheduler(num_steps, beta_start, beta_end)
        self.num_steps = num_steps

    def train_step(self, x0: torch.Tensor) -> torch.Tensor:
        """训练一步：随机采样 t，预测噪声，计算 MSE 损失。

        Args:
            x0: 真实数据 (B, C, H, W)

        Returns:
            噪声预测的 MSE 损失
        """
        B = x0.shape[0]
        # 随机时间步
        t = torch.randint(0, self.num_steps, (B,), device=x0.device)
        # 随机噪声
        noise = torch.randn_like(x0)
        # 加噪
        xt = self.scheduler.q_sample(x0, t, noise)
        # 模型预测噪声
        predicted_noise = self.model(xt, t)
        # MSE 损失
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """从噪声采样（反向去噪）。

        Args:
            shape: (B, C, H, W)

        Returns:
            生成的样本 (B, C, H, W)，值域 [-1, 1]
        """
        B, C, H, W = shape
        x = torch.randn(shape, device=device)

        for t in reversed(range(self.num_steps)):
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            predicted_noise = self.model(x, t_tensor)

            alpha = self.scheduler.alphas[t]
            alpha_bar = self.scheduler.get_alpha_bar(t_tensor)
            alpha_bar_prev = self.scheduler.alpha_bars[max(t - 1, 0)]

            # 计算去噪参数
            coeff1 = (1 - alpha_bar) / torch.sqrt(1 - alpha_bar)
            coeff2 = torch.sqrt(alpha_bar - alpha_bar_prev)
            x = (coeff1 * (x - predicted_noise * (1 - alpha_bar) / torch.sqrt(1 - alpha_bar))
                 + predicted_noise * coeff2 / torch.sqrt(1 - alpha_bar))

            # 最后一步不加噪声
            if t > 0:
                noise = torch.randn_like(x)
                x = x + noise  # 简化：省略标准差

        return x


# ============================================================
# 4. 演示
# ============================================================

def demo() -> None:
    """运行扩散模型演示。"""
    print("=" * 60)
    print("扩散模型 DDPM 演示")
    print("=" * 60)

    # 超参数
    B, C, H, W = 4, 1, 28, 28  # MNIST 尺寸
    num_steps = 50  # 演示用少一点
    dim = 32

    # 初始化
    model = SimpleUNet(in_channels=C, dim=dim)
    ddpm = DDPM(model, num_steps=num_steps)

    # 随机数据
    x0 = torch.randn(B, C, H, W)
    print(f"\n输入数据: {tuple(x0.shape)}")

    # 训练步骤
    loss = ddpm.train_step(x0)
    print(f"训练损失 (MSE): {loss.item():.6f}")

    # 前向加噪演示
    t = torch.tensor([10, 20, 30, 40])
    noise = torch.randn_like(x0)
    x_noisy = ddpm.scheduler.q_sample(x0, t, noise)
    print(f"加噪后 (t=[10,20,30,40]): mean={x_noisy.mean():.4f}, std={x_noisy.std():.4f}")

    # 采样演示
    print("\n采样中...")
    samples = ddpm.sample((B, C, H, W))
    print(f"生成样本: {tuple(samples.shape)}, range=[{samples.min():.3f}, {samples.max():.3f}]")

    print("\n✅ 演示完成")


if __name__ == "__main__":
    demo()
