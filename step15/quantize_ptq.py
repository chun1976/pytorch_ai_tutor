"""Step 15: Post-Training Quantization (PTQ) — int8 per-channel simulated quantization.

用法：
    CUDA_VISIBLE_DEVICES="" python quantize_ptq.py --device cpu \
        --checkpoint ../step11/checkpoints/latest.pt \
        --eval-samples 20 --seq-len 128 --out results/ptq.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from _step11 import (
    DecoderOnlyLM,
    DecoderOnlyLMConfig,
    InstructionDataset,
    SimpleTokenizer,
    TrainConfig,
)
from quant_utils import (
    QuantLinear,
    model_size_mb,
    quantize_per_channel_int8,
    dequantize_int8,
)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
DEFAULT_CKPT = PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"


def replace_with_quant_linear(model: nn.Module, keep_lm_head: bool = True) -> None:
    """将所有 nn.Linear（除 lm_head 和 embedding）替换为 QuantLinear。"""
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not isinstance(module, QuantLinear):
            if keep_lm_head and ("lm_head" in name or "embed" in name):
                continue
            quant = QuantLinear(module)
            parent = model
            parts = name.rsplit(".", max(1, name.count(".") - 1))
            if len(parts) > 1:
                parent_name = ".".join(parts[:-1])
                attr = parts[-1]
                parent = dict(model.named_modules())[parent_name] if parent_name else model
            setattr(parent, attr, quant)


def compute_ppl(
    model: nn.Module,
    dataset: InstructionDataset,
    tokenizer: SimpleTokenizer,
    device: torch.device,
    num_samples: int = 50,
    seq_len: int = 128,
) -> float:
    """计算 perplexity（基于交叉熵 loss）。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    samples = min(num_samples, len(dataset))

    with torch.no_grad():
        for i in range(samples):
            batch = dataset[i]
            input_ids = batch["input_ids"][None, :seq_len].to(device)  # (1, T)
            result = model(input_ids)
            logits = result["logits"]  # (1, T, V)
            labels = input_ids[:, 1:]  # shift
            logits_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
            loss = torch.nn.functional.cross_entropy(
                logits_flat, labels.reshape(-1), ignore_index=0
            )
            total_loss += loss.item() * labels.size(0)
            total_tokens += labels.size(0)

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def benchmark_forward(
    model: nn.Module,
    device: torch.device,
    iters: int = 50,
) -> float:
    """测量 forward latency（tokens/s）。"""
    model.eval()
    x = torch.randint(0, 100, (1, 32)).to(device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x)
    dt = time.perf_counter() - t0
    return iters * x.size(1) / dt  # tokens/s


import math


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: PTQ int8 量化评估")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-samples", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", type=str, default="results/ptq.json")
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
        model_fp32 = DecoderOnlyLM(config).to(device)
        model_fp32.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"[PTQ] 从检查点加载模型: {ckpt_path}")
    else:
        print(f"[PTQ] 警告: 检查点不存在 ({ckpt_path})，使用随机初始化")
        config = DecoderOnlyLMConfig(
            d_model=128, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=128, apply_lora=False
        )
        model_fp32 = DecoderOnlyLM(config).to(device)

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

    # fp32 baseline
    sz_fp32 = model_size_mb(model_fp32)
    ppl_fp32 = compute_ppl(model_fp32, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_fp32 = benchmark_forward(model_fp32, device)
    print(f"[PTQ] fp32 PPL={ppl_fp32:.4f}, 存储={sz_fp32['fp32_mb']:.3f} MB, 速度={lat_fp32:.0f} tok/s")

    # PTQ int8
    model_int8 = DecoderOnlyLM(config).to(device)
    model_int8.load_state_dict(model_fp32.state_dict(), strict=False)
    replace_with_quant_linear(model_int8)

    sz_int8 = model_size_mb(model_int8)
    ppl_int8 = compute_ppl(model_int8, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_int8 = benchmark_forward(model_int8, device)
    compression = sz_fp32["fp32_mb"] / max(sz_int8["int8_mb"], 1e-9)
    ppl_delta = ppl_int8 - ppl_fp32
    print(f"[PTQ] int8 PPL={ppl_int8:.4f}, 存储={sz_int8['int8_mb']:.3f} MB, 压缩={compression:.2f}x, PPL差={ppl_delta:.4f}")
    print(f"[PTQ] int8 速度={lat_int8:.0f} tok/s (simulated, 无实际加速)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "ptq_int8_per_channel",
        "ppl_fp32": round(ppl_fp32, 4),
        "ppl_int8": round(ppl_int8, 4),
        "ppl_delta": round(ppl_delta, 4),
        "storage_fp32_mb": round(sz_fp32["fp32_mb"], 4),
        "storage_int8_mb": round(sz_int8["int8_mb"], 4),
        "compression_ratio": round(compression, 4),
        "latency_fp32_tokens_per_sec": round(lat_fp32, 1),
        "latency_int8_tokens_per_sec": round(lat_int8, 1),
        "total_params": sz_fp32["total_params"],
        "eval_samples": args.eval_samples,
        "seq_len": args.seq_len,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[PTQ] 结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
