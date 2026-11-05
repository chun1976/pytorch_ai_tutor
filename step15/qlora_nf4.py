"""Step 15: QLoRA with NF4 quantized base + LoRA adaptation.

用法：
    CUDA_VISIBLE_DEVICES="" python qlora_nf4.py --steps 30 --device cpu --out results/qlora.json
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
from torch.optim import AdamW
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
    model_size_mb,
    prepare_model_qlora,
)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
DEFAULT_CKPT = PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"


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


def trainable_ratio(model: nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable / max(total, 1) * 100


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: QLoRA NF4 训练")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=20)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--out", type=str, default="results/qlora.json")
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
        print(f"[QLoRA] 从检查点加载: {ckpt_path}")
    else:
        print(f"[QLoRA] 警告: 检查点不存在，使用随机初始化")
        config = DecoderOnlyLMConfig(d_model=128, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=args.seq_len, apply_lora=False)
        model_fp32 = DecoderOnlyLM(config).to(device)

    # 统计 fp32 存储
    sz_fp32 = model_size_mb(model_fp32)
    print(f"[QLoRA] fp32 存储={sz_fp32['fp32_mb']:.3f} MB, 总参数={sz_fp32['total_params']}")

    # 加载 tokenizer + dataset (before QLoRA conversion)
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

    # 转换为 QLoRA 模式（NF4 base + LoRA）
    model = prepare_model_qlora(model_fp32, r=args.lora_rank, alpha=args.lora_alpha)
    # 将 lm_head/embedding 也转成普通 Linear（因为它们权重共享，保留 fp32）
    # 重新加载权重到 nf4 版本（base 已经冻结为 NF4）
    # 注意：prepare_model_qlora 会复制权重并转 NF4，所以 base 已是 NF4

    sz_nf4 = model_size_mb(model)
    ratio = trainable_ratio(model)
    print(f"[QLoRA] NF4 存储={sz_nf4['nf4_mb']:.3f} MB, 可训练比例={ratio:.2f}%")

    # 初始 PPL（冻结 base，仅 LoRA 可训练）
    ppl_before = compute_ppl(model, dataset, tokenizer, device, args.eval_samples, args.seq_len)

    # 训练 LoRA 参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    model.train()
    losses: list[float] = []
    step = 0
    for epoch in range(10):
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            result = model(input_ids)
            logits = result["logits"][:, :-1, :].reshape(-1, config.vocab_size)
            labels = input_ids[:, 1:].reshape(-1)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step >= args.steps:
                break
        if step >= args.steps:
            break

    # 最终评估
    ppl_after = compute_ppl(model, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    lat_after = benchmark_forward(model, device)
    ratio_final = trainable_ratio(model)
    avg_loss = sum(losses) / max(len(losses), 1)
    print(f"[QLoRA] 最终 PPL={ppl_after:.4f}, 平均 loss={avg_loss:.4f}, steps={step}")
    print(f"[QLoRA] 可训练比例={ratio_final:.2f}%, 速度={lat_after:.0f} tok/s")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "qlora_nf4",
        "ppl_before": round(ppl_before, 4),
        "ppl_after": round(ppl_after, 4),
        "ppl_delta": round(ppl_after - ppl_before, 4),
        "avg_train_loss": round(avg_loss, 4),
        "steps": step,
        "trainable_ratio_pct": round(ratio_final, 2),
        "storage_fp32_mb": round(sz_fp32["fp32_mb"], 4),
        "storage_nf4_mb": round(sz_nf4["nf4_mb"], 4),
        "compression_ratio": round(sz_fp32["fp32_mb"] / max(sz_nf4["nf4_mb"], 1e-9), 4),
        "latency_after_tokens_per_sec": round(lat_after, 1),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "total_params": sz_nf4["total_params"],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[QLoRA] 结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
