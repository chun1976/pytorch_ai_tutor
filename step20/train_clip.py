#!/usr/bin/env python3
"""Step 20: train the tiny CLIP on MNIST captions and measure retrieval.

Metrics:
  - digit accuracy: image → 30-caption gallery, map top-1 to its digit (chance 10%)
  - caption R@1: image → its own template instance (chance 1/30 = 3.3%)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from data import CaptionDataset, caption_bank, load_mnist, load_tokenizer
from model import TinyCLIP

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(model: TinyCLIP, images: torch.Tensor, labels: torch.Tensor,
             bank_tokens: torch.Tensor, bank_labels: torch.Tensor,
             batch_size: int = 256) -> dict:
    model.eval()
    device = next(model.parameters()).device
    images, labels = images.to(device), labels.to(device)
    bank_tokens, bank_labels = bank_tokens.to(device), bank_labels.to(device)
    bank_emb = model.embed_text(bank_tokens)                     # (30, d)
    correct_digit = correct_caption = total = 0
    own_index = labels * 3 + (torch.arange(len(labels), device=device) % 3)
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        chunk_labels = labels[start:start + batch_size]
        chunk_own = own_index[start:start + batch_size]
        image_emb = model.embed_image(chunk)
        logits = image_emb @ bank_emb.t()
        top1 = logits.argmax(dim=-1)
        correct_digit += int((bank_labels[top1] == chunk_labels).sum())
        correct_caption += int((top1 == chunk_own).sum())
        total += chunk.size(0)
    return {
        "n": total,
        "digit_accuracy": round(correct_digit / total, 4),
        "caption_r1": round(correct_caption / total, 4),
        "chance_digit": 0.1,
        "chance_caption": round(1 / bank_tokens.size(0), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="tiny CLIP on MNIST captions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=20000)
    parser.add_argument("--max-val", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=str(HERE / "checkpoints" / "clip.pt"))
    parser.add_argument("--out", default=str(HERE / "results" / "multimodal.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer()
    train_images, train_labels = load_mnist(True, args.max_train)
    val_images, val_labels = load_mnist(False, args.max_val)
    dataset = CaptionDataset(train_images, train_labels, tokenizer)
    bank_tokens, bank_labels, bank_texts = caption_bank(tokenizer)

    model = TinyCLIP(vocab_size=len(tokenizer)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    losses = []
    model.train()

    for step in range(1, args.steps + 1):
        index = torch.randint(0, len(dataset), (args.batch_size,), generator=generator)
        images = dataset.images[index].to(args.device)
        tokens = dataset.tokens[index].to(args.device)
        loss = model.loss(images, tokens)

        scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(f"step {step:>4}/{args.steps} loss={sum(losses[-20:]) / len(losses[-20:]):.4f} "
                  f"scale={model.logit_scale.exp().item():.1f}")

    metrics = evaluate(model, val_images, val_labels, bank_tokens, bank_labels)
    elapsed = time.perf_counter() - started

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab_size": len(tokenizer),
                "max_len": 32, "metrics": metrics}, save_path)

    payload = {
        "task": "clip",
        "config": {k: v for k, v in vars(args).items() if k not in ("json", "out", "save")},
        "data": {"train": len(train_images), "val": len(val_images),
                 "gallery": len(bank_texts), "vocab": len(tokenizer)},
        "loss": {"first_20": round(sum(losses[:20]) / 20, 4),
                 "last_20": round(sum(losses[-20:]) / 20, 4)},
        "metrics": metrics,
        "elapsed_s": round(elapsed, 1),
        "saved": str(save_path),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing["clip"] = payload
    out.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"\ndigit_acc={metrics['digit_accuracy']:.3f} (chance 0.10)  "
              f"caption_r1={metrics['caption_r1']:.3f} (chance 0.033)")
        print(f"wall {elapsed:.0f}s → {save_path}")


if __name__ == "__main__":
    main()
