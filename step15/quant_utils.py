"""Quantization utilities for step 15: PTQ, QAT, GPTQ-lite, NF4/QLoRA.

所有量化操作均为 simulated quantization（模拟量化），不依赖 int8 matmul 加速。
目标：教学演示 + 精度/存储/压缩率对比，而非追求极致推理速度。
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


# ============================================================
# 1. Int8 对称 per-channel 量化
# ============================================================

def quantize_per_channel_int8(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对称 int8 per-channel 量化。

    对 weight 的每个输出通道（行）独立计算 scale：
        scale_j = max(|W_j|) / 127
        q_j     = round(W_j / scale_j)  clamp to [-127, 127]

    Args:
        weight: float tensor of shape (out_features, in_features)

    Returns:
        qweight: int8 tensor, same shape as weight
        scales:  float tensor of shape (out_features, 1)
    """
    # weight: (out, in)
    abs_max = weight.abs().max(dim=-1, keepdim=True).values  # (out, 1)
    scales = abs_max / 127.0  # (out, 1)
    scales = scales.clamp(min=1e-8)  # avoid div-by-zero
    qweight = (weight / scales).round().clamp(-127, 127).to(torch.int8)
    return qweight, scales


def dequantize_int8(qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """将 int8 per-channel 量化权重还原为 fp32。

    Args:
        qweight: int8 tensor (out, in)
        scales:  float tensor (out, 1)

    Returns:
        weight_fp32: (out, in)
    """
    return qweight.float() * scales


def quantization_error(weight: torch.Tensor, deq: torch.Tensor) -> dict[str, float]:
    """计算量化误差。

    Args:
        weight: original fp32 weight
        deq:    dequantized weight

    Returns:
        dict with 'max_abs_error' and 'mean_abs_error'
    """
    err = (weight - deq).abs()
    return {
        "max_abs_error": err.max().item(),
        "mean_abs_error": err.mean().item(),
    }


# ============================================================
# 2. 模型权重存储大小计算
# ============================================================

def weight_storage_bytes(module: nn.Module) -> dict[str, float]:
    """统计模型在 fp32 / int8 / NF4 下**实际需要的存储字节数**。

    - 普通 Linear/Embedding：按权重 numel 计算
    - QuantLinear：按已保存的 int8 buffer + scales 计算
    - NF4Linear：按 packed uint8 + block scales + LoRA 参数计算
    - 权重共享（embed.weight is lm_head.weight）只计一次
    """
    fp32_b = 0.0
    int8_b = 0.0
    nf4_b = 0.0
    total = 0
    seen: set[int] = set()

    for m in module.modules():
        if isinstance(m, QuantLinear):
            n = int(m.qweight.numel())
            total += n
            fp32_b += n * 4.0
            int8_b += n * 1.0 + m.scales.numel() * 4.0
            nf4_b += n * 0.5 + math.ceil(n / 64) * 4.0
        elif isinstance(m, NF4Linear):
            n = int(math.prod(m.nf4_shape))
            total += n
            fp32_b += n * 4.0
            int8_b += n * 1.0 + math.ceil(n / 64) * 4.0
            nf4_b += n * 0.5 + m.nf4_scales.numel() * 4.0
        elif isinstance(m, (nn.Linear, nn.Embedding)):
            w = m.weight
            if id(w) in seen:
                continue
            seen.add(id(w))
            n = int(w.numel())
            total += n
            fp32_b += n * 4.0
            out_features = int(w.shape[0])
            int8_b += n * 1.0 + out_features * 4.0
            nf4_b += n * 0.5 + math.ceil(n / 64) * 4.0

    # 其余参数（bias、norm、LoRA、FakeQuantLinear.weight 等）始终以 fp32 存储
    for p in module.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = int(p.numel())
        total += n
        fp32_b += n * 4.0
        int8_b += n * 4.0
        nf4_b += n * 4.0

    return {
        "fp32_bytes": fp32_b,
        "int8_bytes": int8_b,
        "nf4_bytes": nf4_b,
        "total_params": total,
    }


def model_size_mb(model: nn.Module) -> dict[str, float]:
    """返回模型各量化格式的总大小（MB）。"""
    s = weight_storage_bytes(model)
    return {
        "fp32_mb": s["fp32_bytes"] / (1024 * 1024),
        "int8_mb": s["int8_bytes"] / (1024 * 1024),
        "nf4_mb": s["nf4_bytes"] / (1024 * 1024),
        "total_params": s["total_params"],
    }


# ============================================================
# 3. NF4 量化（BitsAndBytes 风格 codebook）
# ============================================================

NF4_CODEBOOK = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
     0.0796,  0.1609,  0.2461,  0.3379,  0.4407,  0.5626,  0.7230,  1.0,
], dtype=torch.float32)

NF4_INDEX_TO_VALUE: dict[int, float] = {i: v.item() for i, v in enumerate(NF4_CODEBOOK)}


def quantize_nf4(
    weight: torch.Tensor,
    block_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """NF4 量化（逐 block absmax 归一化后查 codebook）。

    每个 block 独立按 absmax 归一化到 [-1, 1]，然后贪心映射到最近 codebook 值。
    两个 uint8 索引打包进一个字节的高4位和低4位，故每 64 个 fp32 值
    只需 32 个 uint8 + 1 个 fp32 scale。

    Args:
        weight:     fp32 tensor, any shape
        block_size: 每个 block 包含的 fp32 元素数（默认 64）

    Returns:
        packed:      uint8 tensor of shape (ceil(numel/64)*32,)
        scales:      fp32 tensor of shape (ceil(numel/64),) 每个 block 的 absmax
        orig_shape:  原始 shape tuple
    """
    orig_shape = weight.shape
    flat = weight.detach().float().reshape(-1)
    numel = flat.size(0)
    n_blocks = math.ceil(numel / block_size)

    # 对齐到 block_size
    padded = torch.zeros(n_blocks * block_size, dtype=torch.float32)
    padded[:numel] = flat

    blocks = padded.view(n_blocks, block_size)  # (n_blocks, 64)

    absmax = blocks.abs().max(dim=-1).values.clamp(min=1e-8)  # (n_blocks,)
    scales = absmax

    # 归一化到 [-1, 1]
    normed = blocks / absmax.unsqueeze(-1)  # (n_blocks, 64)

    # 贪心映射到最近 codebook 值
    diff = (normed.unsqueeze(-1) - NF4_CODEBOOK.unsqueeze(0)).abs()  # (n_blocks, 64, 16)
    idx = diff.argmin(dim=-1)  # (n_blocks, 64)  uint or int

    # 两个索引打包成一个 uint8
    # idx_flat 长度 = n_blocks * 64，每两个打包
    idx_flat = idx.reshape(-1).to(torch.uint8)
    # pad 到偶数长度
    if idx_flat.size(0) % 2 != 0:
        idx_flat = torch.cat([idx_flat, torch.zeros(1, dtype=torch.uint8)])
    packed = idx_flat[::2] << 4 | idx_flat[1::2]  # (n_blocks * 32,)

    return packed, scales, orig_shape


def dequantize_nf4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    shape: Tuple[int, ...],
    block_size: int = 64,
) -> torch.Tensor:
    """将 NF4 packed 权重还原为 fp32。

    Args:
        packed:    uint8 tensor from quantize_nf4
        scales:    fp32 tensor from quantize_nf4
        shape:     original shape tuple
        block_size: must match quantize_nf4's block_size

    Returns:
        weight_fp32: reshape to `shape`
    """
    n_blocks = scales.size(0)
    high = (packed >> 4).to(torch.int64)   # (N,)  high 4 bits
    low = (packed & 0x0F).to(torch.int64)  # (N,)  low 4 bits
    # interleave: [high[0], low[0], high[1], low[1], ...]
    idx_flat = torch.stack([high, low], dim=1).reshape(-1)
    # idx_flat: (n_blocks * 32 * 2,) = (n_blocks * 64,)
    # Dequantize: map indices to codebook values, then rescale by absmax per block
    values = NF4_CODEBOOK[idx_flat] * scales.repeat_interleave(block_size)  # (n_blocks * block_size,)
    total = math.prod(shape) if hasattr(math, 'prod') else int(torch.prod(torch.tensor(shape)).item())
    flat = values[:total]
    return flat.reshape(shape)


# ============================================================
# 4. QuantLinear 模块
# ============================================================

class QuantLinear(nn.Module):
    """真实存储 int8 权重的线性层（simulated int8 matmul）。

    权重以 int8 + per-channel scale 的形式保存在 buffer 中，
    前向时反量化回 fp32 再乘；因此**实际显存/磁盘占用**确实下降，
    但没有使用 int8 matmul 指令，速度不一定更快。
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        qweight, scales = quantize_per_channel_int8(
            linear.weight.detach().float()
        )
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_quantized(
        cls,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> "QuantLinear":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = int(qweight.shape[1])
        obj.out_features = int(qweight.shape[0])
        obj.register_buffer("qweight", qweight.to(torch.int8))
        obj.register_buffer("scales", scales.float())
        if bias is not None:
            obj.bias = nn.Parameter(bias.detach().float().clone())
        else:
            obj.register_parameter("bias", None)
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = dequantize_int8(self.qweight, self.scales)
        return nn.functional.linear(x, w_deq, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, quant=int8-per-channel"


class FakeQuantLinear(nn.Module):
    """带 Straight-Through Estimator 的 fake-quant 线性层（用于 QAT）。

    前向：wq = round(w/scale*127)/127*scale （per-channel sym int8）
    反向：STE，梯度直接流过 w，不经过 quantize 操作。
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().float().clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)
        # 学习每个输出通道的 scale（可训练）
        self.scales = nn.Parameter(torch.ones(linear.out_features, 1, dtype=torch.float32))

    def _fake_quant(self, w: torch.Tensor) -> torch.Tensor:
        """per-channel symmetric fake quant with STE."""
        abs_max = w.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        scale = abs_max / 127.0
        # STE: 用可学习的 scale 但量化梯度走直通
        w_q = (w / scale).round().clamp(-127, 127)
        # STE: 让反向绕过 round/clamp
        w_deq = w + (w_q.float() * scale - w).detach()
        return w_deq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_fq = self._fake_quant(self.weight)
        return nn.functional.linear(x, w_fq, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, fake-quant=STE"


# ============================================================
# 5. NF4Linear（QLoRA 风格）
# ============================================================

class NF4Linear(nn.Module):
    """Frozen NF4-quantized base + trainable LoRA A/B。

    前向：
      1. dequantize NF4 base weight 到 fp32
      2. 计算 base @ x
      3. 加上 scale_lora * B(A(x))
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        weight_fp32: torch.Tensor | None = None,
        packed_nf4: torch.Tensor | None = None,
        nf4_scales: torch.Tensor | None = None,
        nf4_shape: Tuple[int, ...] | None = None,
        bias: bool = True,
        bias_tensor: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scale_lora = alpha / rank

        # Base weight: 以 NF4 形式存储（frozen，作为 buffer 随 .to(device) 移动）
        if weight_fp32 is not None and packed_nf4 is None:
            packed_nf4, nf4_scales, nf4_shape = quantize_nf4(weight_fp32)
        self.nf4_shape = nf4_shape or (out_features, in_features)
        self.register_buffer("packed_nf4", packed_nf4)
        self.register_buffer("nf4_scales", nf4_scales)

        # LoRA 可训练参数
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.normal_(self.lora_A.weight, std=math.sqrt(2.0 / in_features))
        nn.init.zeros_(self.lora_B.weight)

        if bias_tensor is not None:
            self.bias = nn.Parameter(bias_tensor.detach().float().clone())
        elif bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        # 冻结 base（NF4 不可训练），只训练 LoRA
        self.requires_grad_(False)
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)

    def _dequant_base(self) -> torch.Tensor:
        if self.packed_nf4 is None:
            raise RuntimeError("NF4Linear: packed_nf4 not set")
        return dequantize_nf4(self.packed_nf4, self.nf4_scales, self.nf4_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = self._dequant_base()  # (out, in)
        base_out = nn.functional.linear(x, w_base, self.bias)
        lora_out = self.lora_B(self.lora_A(x))
        return base_out + self.scale_lora * lora_out

    def trainable_params(self) -> list[nn.Parameter]:
        return list(self.lora_A.parameters()) + list(self.lora_B.parameters())


def prepare_model_qlora(
    model: nn.Module,
    r: int = 4,
    alpha: float = 8.0,
) -> nn.Module:
    """将模型的 attention Q/K/V 和 FFN w1/w2/w3 替换为 NF4Linear（QLoRA）。

    遵循 QLoRA 论文设计：仅量化注意力投影（q/k/v）和 FFN 投影，
    lm_head / embedding 保持 fp32。

    Args:
        model: DecoderOnlyLM instance
        r: LoRA rank
        alpha: LoRA alpha

    Returns:
        替换后的模型（原地修改）
    """
    from _step11 import DecoderOnlyLM, LoRALinear  # 避免循环导入

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        # 仅替换注意力 Q/K/V（qlora 目标层），跳过 lm_head / embedding
        if "lm_head" in name or "embed" in name:
            continue
        # 仅替换 q/k/v 投影（QLoRA 标准做法）
        if not any(kw in name for kw in (".W_q", ".W_k", ".W_v")):
            continue
        # 替换为 NF4Linear
        in_f, out_f = module.in_features, module.out_features
        weight_fp32 = module.weight.detach().float()
        has_bias = module.bias is not None
        nf4Lin = NF4Linear(
            in_features=in_f,
            out_features=out_f,
            rank=r,
            alpha=alpha,
            weight_fp32=weight_fp32,
            bias=module.bias is not None,
            bias_tensor=module.bias,
        )
        parent = model
        parent_name = ".".join(name.split(".")[:-1])
        attr = name.split(".")[-1]
        if parent_name:
            parent = dict(model.named_modules())[parent_name]
        setattr(parent, attr, nf4Lin)

    # 冻结所有非 LoRA 参数
    for param in model.parameters():
        param.requires_grad = False
    for module in model.modules():
        if isinstance(module, NF4Linear):
            for p in module.trainable_params():
                p.requires_grad = True

    return model
