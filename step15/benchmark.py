"""Step 15: Benchmark — compare fp32 / PTQ-int8 / GPTQ-lite / NF4-QLoRA.

用法：
    CUDA_VISIBLE_DEVICES="" python benchmark.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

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
from quant_utils import (
    NF4Linear,
    QuantLinear,
    FakeQuantLinear,
    model_size_mb,
    prepare_model_qlora,
)
from quantize_ptq import replace_with_quant_linear

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
DEFAULT_CKPT = PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"


def compute_ppl(
    model: nn.Module,
    dataset: InstructionDataset | None,
    tokenizer: SimpleTokenizer | None,
    device: torch.device,
    num_samples: int = 20,
    seq_len: int = 128,
) -> float:
    """计算 PPL；若无数据集则返回 NaN。"""
    if dataset is None or tokenizer is None:
        return float("nan")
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


def load_or_init_model(device: torch.device) -> tuple[DecoderOnlyLM, DecoderOnlyLMConfig]:
    ckpt_path = Path(DEFAULT_CKPT)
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
        print(f"[Benchmark] 从检查点加载: {ckpt_path}")
    else:
        print(f"[Benchmark] 警告: 检查点不存在，使用随机初始化")
        config = DecoderOnlyLMConfig(d_model=128, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=128)
        model = DecoderOnlyLM(config).to(device)
    return model, config


def setup_dataset() -> tuple[SimpleTokenizer, InstructionDataset]:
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
    dataset = InstructionDataset(DATA_PATH, tokenizer, max_seq_len=128)
    return tokenizer, dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: 量化方法对比基准测试")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-samples", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", type=str, default="results/benchmark.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    tokenizer, dataset = setup_dataset()
    model_fp32, config = load_or_init_model(device)

    sz_fp32 = model_size_mb(model_fp32)
    lat_fp32 = benchmark_forward(model_fp32, device)
    ppl_fp32 = compute_ppl(model_fp32, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    print(f"[Benchmark] fp32  PPL={ppl_fp32:.4f}  存储={sz_fp32['fp32_mb']:.3f}MB  速度={lat_fp32:.0f}tok/s")

    # ── PTQ int8 ──────────────────────────────────────────────
    model_ptq = DecoderOnlyLM(config).to(device)
    model_ptq.load_state_dict(model_fp32.state_dict(), strict=False)
    replace_with_quant_linear(model_ptq)
    sz_ptq = model_size_mb(model_ptq)
    ppl_ptq = compute_ppl(model_ptq, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_ptq = benchmark_forward(model_ptq, device)
    print(f"[Benchmark] PTQ   PPL={ppl_ptq:.4f}  存储={sz_ptq['int8_mb']:.3f}MB  压缩={sz_fp32['fp32_mb']/max(sz_ptq['int8_mb'],1e-9):.2f}x  速度={lat_ptq:.0f}tok/s")

    # ── GPTQ-lite ─────────────────────────────────────────────
    from gptq_lite import gptq_quantize_model
    model_gptq = DecoderOnlyLM(config).to(device)
    model_gptq.load_state_dict(model_fp32.state_dict(), strict=False)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    gptq_quantize_model(model_gptq, loader, calib_batches=2, qbits=8)
    sz_gptq = model_size_mb(model_gptq)
    ppl_gptq = compute_ppl(model_gptq, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_gptq = benchmark_forward(model_gptq, device)
    print(f"[Benchmark] GPTQ  PPL={ppl_gptq:.4f}  存储={sz_gptq['int8_mb']:.3f}MB  压缩={sz_fp32['fp32_mb']/max(sz_gptq['int8_mb'],1e-9):.2f}x  速度={lat_gptq:.0f}tok/s")

    # ── QLoRA NF4 ─────────────────────────────────────────────
    model_qlora = prepare_model_qlora(model_fp32, r=4, alpha=8.0)
    sz_qlora = model_size_mb(model_qlora)
    ppl_qlora = compute_ppl(model_qlora, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_qlora = benchmark_forward(model_qlora, device)
    print(f"[Benchmark] QLoRA PPL={ppl_qlora:.4f}  存储={sz_qlora['nf4_mb']:.3f}MB  压缩={sz_fp32['fp32_mb']/max(sz_qlora['nf4_mb'],1e-9):.2f}x  速度={lat_qlora:.0f}tok/s")

    # ── 汇总 ──────────────────────────────────────────────────
    results = {
        "fp32": {
            "ppl": round(ppl_fp32, 4),
            "storage_mb": round(sz_fp32["fp32_mb"], 4),
            "latency_tokens_per_sec": round(lat_fp32, 1),
        },
        "ptq_int8": {
            "ppl": round(ppl_ptq, 4),
            "storage_mb": round(sz_ptq["int8_mb"], 4),
            "compression_ratio": round(sz_fp32["fp32_mb"] / max(sz_ptq["int8_mb"], 1e-9), 4),
            "ppl_delta": round(ppl_ptq - ppl_fp32, 4),
            "latency_tokens_per_sec": round(lat_ptq, 1),
        },
        "gptq_lite": {
            "ppl": round(ppl_gptq, 4),
            "storage_mb": round(sz_gptq["int8_mb"], 4),
            "compression_ratio": round(sz_fp32["fp32_mb"] / max(sz_gptq["int8_mb"], 1e-9), 4),
            "ppl_delta": round(ppl_gptq - ppl_fp32, 4),
            "latency_tokens_per_sec": round(lat_gptq, 1),
        },
        "qlora_nf4": {
            "ppl": round(ppl_qlora, 4),
            "storage_mb": round(sz_qlora["nf4_mb"], 4),
            "compression_ratio": round(sz_fp32["fp32_mb"] / max(sz_qlora["nf4_mb"], 1e-9), 4),
            "ppl_delta": round(ppl_qlora - ppl_fp32, 4),
            "latency_tokens_per_sec": round(lat_qlora, 1),
            "trainable_params": sum(p.numel() for p in model_qlora.parameters() if p.requires_grad),
            "total_params": sz_qlora["total_params"],
        },
        "config": {
            "device": str(device),
            "eval_samples": args.eval_samples,
            "seq_len": args.seq_len,
            "total_params": sz_fp32["total_params"],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 打印 Markdown 表格
    print("\n## 量化方法对比基准")
    print("| 方法 | PPL | PPL Δ | 存储(MB) | 压缩比 | 速度(tok/s) |")
    print("|------|-----|-------|----------|--------|-------------|")
    print(f"| fp32 baseline | {ppl_fp32:.4f} | — | {sz_fp32['fp32_mb']:.3f} | 1.00x | {lat_fp32:.0f} |")
    print(f"| PTQ int8 | {ppl_ptq:.4f} | {ppl_ptq-ppl_fp32:.4f} | {sz_ptq['int8_mb']:.3f} | {sz_fp32['fp32_mb']/max(sz_ptq['int8_mb'],1e-9):.2f}x | {lat_ptq:.0f} |")
    print(f"| GPTQ-lite | {ppl_gptq:.4f} | {ppl_gptq-ppl_fp32:.4f} | {sz_gptq['int8_mb']:.3f} | {sz_fp32['fp32_mb']/max(sz_gptq['int8_mb'],1e-9):.2f}x | {lat_gptq:.0f} |")
    print(f"| QLoRA NF4 | {ppl_qlora:.4f} | {ppl_qlora-ppl_fp32:.4f} | {sz_qlora['nf4_mb']:.3f} | {sz_fp32['fp32_mb']/max(sz_qlora['nf4_mb'],1e-9):.2f}x | {lat_qlora:.0f} |")
    print(f"\n结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
