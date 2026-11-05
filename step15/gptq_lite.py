"""Step 15: GPTQ-lite — layer-wise second-order quantization (simplified).

简化版 GPTQ：
- 使用完整 Hessian 逆（`torch.linalg.inv`），而非对角近似
- 不做 activation reorder（act-order）
- 按输入通道逐列量化，并把量化残差补偿到剩余列

用法：
    CUDA_VISIBLE_DEVICES="" python gptq_lite.py --device cpu --calib-batches 4 --out results/gptq.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from _step11 import (
    DecoderOnlyLM,
    DecoderOnlyLMConfig,
    InstructionDataset,
    SimpleTokenizer,
)
from quant_utils import model_size_mb, QuantLinear

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
DEFAULT_CKPT = PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"


# ============================================================
# GPTQ-lite 核心
# ============================================================

def collect_activation_hooks(
    model: nn.Module,
    target_layers: List[nn.Linear],
) -> List[torch.Tensor]:
    """为 target_layers 收集 calibration 输入的 hook。"""
    inputs: List[torch.Tensor] = []

    def hook_fn(module: nn.Linear, inp: Tuple, out: torch.Tensor) -> None:
        inputs.append(inp[0].detach())

    handles = []
    for layer in target_layers:
        handles.append(layer.register_forward_hook(hook_fn))
    return inputs, handles


def gptq_quantize_linear(
    linear: nn.Linear,
    calib_inputs: List[torch.Tensor],
    qbits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对单个 Linear 层做 GPTQ-lite 量化（完整 Hessian 逆 + 列级误差补偿）。

    算法（简化版 GPTQ，无 act-order）：
        H = XᵀX / N + λI
        对每一列 i：
            q_i = quant(W[:, i])
            err = W[:, i] - dequant(q_i)
            W[:, i+1:] -= err * H_inv[i, i+1:] / H_inv[i, i]

    Returns:
        qweight: int8 (out, in)
        scales:  float (out, 1)
    """
    qmin = -(2 ** (qbits - 1)) + 1  # -127
    qmax = 2 ** (qbits - 1) - 1     #  127

    W = linear.weight.detach().float()  # (out, in)
    out_f, in_f = W.shape

    # 校准输入 → Hessian
    all_inputs = torch.cat(
        [i.reshape(-1, in_f).float() for i in calib_inputs], dim=0
    )  # (N, in)
    n_samples = max(all_inputs.size(0), 1)
    H = all_inputs.t() @ all_inputs / n_samples  # (in, in)
    damp = 0.01 * torch.diag(H).mean().clamp(min=1e-6)
    H = H + torch.eye(in_f, device=H.device) * damp
    try:
        H_inv = torch.linalg.inv(H)
    except RuntimeError:
        H_inv = torch.linalg.pinv(H)

    scales = (
        W.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8) / qmax
    )  # (out, 1)
    scale_row = scales.squeeze(1)  # (out,)

    W_work = W.clone()
    qweight = torch.zeros_like(W, dtype=torch.int8)
    for i in range(in_f):
        w_col = W_work[:, i]
        q = (w_col / scale_row).round().clamp(qmin, qmax)
        qweight[:, i] = q.to(torch.int8)
        err = w_col - q * scale_row  # 量化残差
        if i + 1 < in_f:
            ratio = (
                H_inv[i, i + 1:] / H_inv[i, i].clamp(min=1e-8)
            ).clamp(-10.0, 10.0)
            W_work[:, i + 1:] -= err[:, None] * ratio[None, :]

    return qweight, scales


def gptq_quantize_model(
    model: nn.Module,
    calib_loader: DataLoader,
    calib_batches: int = 4,
    qbits: int = 8,
) -> None:
    """对模型所有 nn.Linear（除 lm_head/embedding）应用 GPTQ-lite 量化。"""
    target_layers: List[nn.Linear] = []
    layer_names: List[str] = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, nn.Embedding):
            if "lm_head" not in name and "embed" not in name:
                target_layers.append(module)
                layer_names.append(name)

    print(f"[GPTQ-lite] 共 {len(target_layers)} 个线性层需要量化")

    # 收集 calibration 数据
    all_inputs_per_layer: List[List[torch.Tensor]] = [[] for _ in target_layers]

    def make_hooks():
        handles = []
        for i, layer in enumerate(target_layers):
            def hook_fn(idx=i):
                def inner(_mod, inp, _out):
                    all_inputs_per_layer[idx].append(inp[0].detach())
                return inner
            handles.append(layer.register_forward_hook(hook_fn()))
        return handles

    handles = make_hooks()

    # 运行 calibration
    model.eval()
    batch_count = 0
    with torch.no_grad():
        for batch in calib_loader:
            input_ids = batch["input_ids"].to(next(model.parameters()).device)
            model(input_ids)
            batch_count += 1
            if batch_count >= calib_batches:
                break

    for h in handles:
        h.remove()

    print(f"[GPTQ-lite] 使用了 {batch_count} 个 calibration batch")

    # 对每个层做 GPTQ-lite 量化，并替换为真实 int8 存储
    for i, (name, layer) in enumerate(zip(layer_names, target_layers)):
        inputs = all_inputs_per_layer[i]
        if not inputs:
            continue
        qweight, scales = gptq_quantize_linear(layer, inputs, qbits=qbits)
        quant = QuantLinear.from_quantized(qweight, scales, layer.bias)
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, quant)
        print(
            f"  [{i+1}/{len(target_layers)}] {name}: "
            f"{tuple(layer.weight.shape)} → int8"
        )


def compute_ppl(
    model: nn.Module,
    dataset: InstructionDataset,
    tokenizer: SimpleTokenizer,
    device: torch.device,
    num_samples: int = 50,
    seq_len: int = 128,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    samples = min(num_samples, len(dataset))
    with torch.no_grad():
        for i in range(samples):
            batch = dataset[i]
            input_ids = batch["input_ids"][None, :seq_len].to(device)
            result = model(input_ids)
            logits = result["logits"]
            labels = input_ids[:, 1:]
            logits_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
            loss = torch.nn.functional.cross_entropy(
                logits_flat, labels.reshape(-1), ignore_index=0
            )
            total_loss += loss.item() * labels.size(0)
            total_tokens += labels.size(0)
    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def benchmark_forward(model: nn.Module, device: torch.device, iters: int = 30) -> float:
    model.eval()
    x = torch.randint(0, 100, (1, 32)).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x)
    dt = time.perf_counter() - t0
    return iters * 32 / dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: GPTQ-lite 量化评估")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--calib-batches", type=int, default=4)
    parser.add_argument("--eval-samples", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", type=str, default="results/gptq.json")
    args = parser.parse_args()

    device = torch.device(args.device)

    # 加载模型
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mc = ckpt.get("model_config", {})
        config = DecoderOnlyLMConfig(
            d_model=mc.get("d_model", 256),
            n_heads=mc.get("n_heads", 8),
            n_layers=mc.get("n_layers", 4),
            vocab_size=mc.get("vocab_size", 5025),
            max_seq_len=mc.get("max_seq_len", 256),
            apply_lora=mc.get("apply_lora", False),
            lora_rank=mc.get("lora_rank", 4),
            lora_alpha=mc.get("lora_alpha", 8.0),
        )
        model = DecoderOnlyLM(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"[GPTQ-lite] 从检查点加载: {ckpt_path}")
    else:
        print(f"[GPTQ-lite] 警告: 检查点不存在，使用随机初始化")
        config = DecoderOnlyLMConfig(d_model=128, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=args.seq_len, apply_lora=False)
        model = DecoderOnlyLM(config).to(device)

    # 加载 tokenizer + dataset
    tokenizer = SimpleTokenizer()
    texts: list[str] = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                s = data.get("instruction", "") + " " + data.get("output", "")
                if s.strip():
                    texts.append(s.strip())
            except json.JSONDecodeError:
                continue
    tokenizer.train_char_level(texts)
    dataset = InstructionDataset(DATA_PATH, tokenizer, max_seq_len=args.seq_len)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    # fp32 baseline
    sz_fp32 = model_size_mb(model)
    ppl_fp32 = compute_ppl(model, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_fp32 = benchmark_forward(model, device)
    print(f"[GPTQ-lite] fp32 PPL={ppl_fp32:.4f}, 存储={sz_fp32['fp32_mb']:.3f} MB")

    # GPTQ-lite 量化
    gptq_quantize_model(model, loader, calib_batches=args.calib_batches, qbits=8)

    sz_gptq = model_size_mb(model)
    ppl_gptq = compute_ppl(model, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_gptq = benchmark_forward(model, device)
    compression = sz_fp32["fp32_mb"] / max(sz_gptq["int8_mb"], 1e-9)
    ppl_delta = ppl_gptq - ppl_fp32
    print(f"[GPTQ-lite] int8 PPL={ppl_gptq:.4f}, 存储={sz_gptq['int8_mb']:.3f} MB, 压缩={compression:.2f}x, PPL差={ppl_delta:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "gptq_lite_full_hessian_inverse",
        "ppl_fp32": round(ppl_fp32, 4),
        "ppl_gptq": round(ppl_gptq, 4),
        "ppl_delta": round(ppl_delta, 4),
        "storage_fp32_mb": round(sz_fp32["fp32_mb"], 4),
        "storage_int8_mb": round(sz_gptq["int8_mb"], 4),
        "compression_ratio": round(compression, 4),
        "latency_fp32_tokens_per_sec": round(lat_fp32, 1),
        "latency_gptq_tokens_per_sec": round(lat_gptq, 1),
        "calib_batches": args.calib_batches,
        "total_params": sz_fp32["total_params"],
        "note": "简化版 GPTQ：完整 Hessian 逆 + 列级误差补偿，无 act-order",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[GPTQ-lite] 结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
