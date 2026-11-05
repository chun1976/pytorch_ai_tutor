"""Step 15: Quantization-Aware Training (QAT) with STE.

用法：
    CUDA_VISIBLE_DEVICES="" python quantize_qat.py --steps 30 --device cpu --out results/qat.json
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
from quant_utils import FakeQuantLinear, model_size_mb

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "step11" / "data" / "alpaca_style.jsonl"
DEFAULT_CKPT = PROJECT_ROOT / "step11" / "checkpoints" / "latest.pt"


def replace_with_fake_quant(model: nn.Module) -> None:
    """将所有 nn.Linear（除 lm_head/embedding）替换为 FakeQuantLinear。"""
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not isinstance(module, (FakeQuantLinear,)):
            if "lm_head" in name or "embed" in name:
                continue
            fq = FakeQuantLinear(module)
            parent = model
            parts = name.rsplit(".", max(1, name.count(".") - 1))
            if len(parts) > 1:
                parent_name = ".".join(parts[:-1])
                parent = dict(model.named_modules())[parent_name] if parent_name else model
            setattr(parent, parts[-1], fq)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: QAT 训练")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/qat.json")
    args = parser.parse_args()

    device = torch.device(args.device)

    # 加载检查点或随机初始化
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
        print(f"[QAT] 从检查点加载: {ckpt_path}")
    else:
        print(f"[QAT] 警告: 检查点不存在，使用随机初始化")
        config = DecoderOnlyLMConfig(d_model=128, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=args.seq_len, apply_lora=False)
        model = DecoderOnlyLM(config).to(device)

    # 替换为 FakeQuantLinear
    replace_with_fake_quant(model)

    # 只优化 FakeQuantLinear 的权重（STE 梯度流）
    fq_params = [p for m in model.modules() if isinstance(m, FakeQuantLinear) for p in m.parameters()]
    optimizer = AdamW(fq_params, lr=args.lr)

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

    # 评估初始 PPL
    ppl_before = compute_ppl(model, dataset, tokenizer, device, args.eval_samples, args.seq_len)
    sz = model_size_mb(model)
    print(f"[QAT] 初始 PPL={ppl_before:.4f}, 存储(fp32等效)={sz['fp32_mb']:.3f} MB")

    # 训练
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model.train()
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    losses: list[float] = []

    step = 0
    for epoch in range(10):  # 最多 10 epochs，以 steps 为准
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
    avg_loss = sum(losses) / max(len(losses), 1)
    print(f"[QAT] 最终 PPL={ppl_after:.4f}, 平均 loss={avg_loss:.4f}, steps={step}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "qat_ste_fake_quant",
        "ppl_before": round(ppl_before, 4),
        "ppl_after": round(ppl_after, 4),
        "ppl_delta": round(ppl_after - ppl_before, 4),
        "avg_train_loss": round(avg_loss, 4),
        "steps": step,
        "storage_fp32_mb": round(sz["fp32_mb"], 4),
        "total_params": sz["total_params"],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[QAT] 结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
