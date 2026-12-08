#!/usr/bin/env python3
"""Step 20: train an image-conditioned caption decoder on top of frozen CLIP.

The image encoder comes from ``train_clip.py`` and is frozen: the decoder must
learn p(token | image) from the aligned embedding, not re-learn vision.
Metrics: teacher-forced CE (caption loss), exact-match captions, token accuracy.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from data import CaptionDataset, load_mnist, load_tokenizer
from model import CaptionDecoder, TinyCLIP

HERE = Path(__file__).resolve().parent


def decode_ids(ids: list[int], tokenizer) -> str:
    """Cut at the first pad/eos id and decode."""
    cut = []
    for token in ids:
        if token in (0, 2):
            break
        if token == 1:          # <bos> is a prompt marker, not text
            continue
        cut.append(token)
    return tokenizer.decode(cut)


@torch.no_grad()
def evaluate(decoder: CaptionDecoder, clip: TinyCLIP, dataset: CaptionDataset,
             tokenizer, n_samples: int = 200) -> dict:
    clip.eval()
    decoder.eval()
    device = next(decoder.parameters()).device
    images = dataset.images[:n_samples].to(device)
    tokens = dataset.tokens[:n_samples].to(device)
    texts = dataset.texts[:n_samples]
    emb = clip.embed_image(images)
    generated = decoder.generate(emb, max_new_tokens=tokens.size(1) - 1)

    exact = 0
    token_correct = token_total = 0
    samples = []
    for row in range(generated.size(0)):
        # generate() already strips the BOS prompt.
        caption_ids = generated[row].tolist()
        pred_text = decode_ids(caption_ids, tokenizer).strip()
        exact += int(pred_text == texts[row])
        for predicted, target in zip(caption_ids, tokens[row, 1:].tolist()):
            if target == 0:
                continue
            token_total += 1
            token_correct += int(predicted == target)
        if len(samples) < 3:
            samples.append({"image": int(dataset.labels[row]), "reference": texts[row],
                            "generated": pred_text})
    return {
        "n": int(generated.size(0)),
        "exact_match": round(exact / generated.size(0), 4),
        "token_accuracy": round(token_correct / max(1, token_total), 4),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="image-conditioned caption decoder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip", default=str(HERE / "checkpoints" / "clip.pt"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=20000)
    parser.add_argument("--max-val", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=str(HERE / "checkpoints" / "caption.pt"))
    parser.add_argument("--out", default=str(HERE / "results" / "multimodal.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer()
    train_images, train_labels = load_mnist(True, args.max_train)
    val_images, val_labels = load_mnist(False, args.max_val)
    train_ds = CaptionDataset(train_images, train_labels, tokenizer, fixed_template=True)
    val_ds = CaptionDataset(val_images, val_labels, tokenizer, fixed_template=True)

    clip = TinyCLIP(vocab_size=len(tokenizer))
    state = torch.load(args.clip, map_location="cpu", weights_only=False)
    clip.load_state_dict(state["model"], strict=True)
    clip.eval()
    for param in clip.image_encoder.parameters():
        param.requires_grad_(False)

    decoder = CaptionDecoder(vocab_size=len(tokenizer))
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    losses = []
    decoder.train()

    for step in range(1, args.steps + 1):
        index = torch.randint(0, len(train_ds), (args.batch_size,), generator=generator)
        device = next(decoder.parameters()).device
        with torch.no_grad():
            emb = clip.embed_image(train_ds.images[index].to(device))
        loss = decoder.loss(emb, train_ds.tokens[index].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(f"step {step:>4}/{args.steps} loss={sum(losses[-20:]) / len(losses[-20:]):.4f}")

    metrics = evaluate(decoder, clip, val_ds, tokenizer)
    elapsed = time.perf_counter() - started

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": decoder.state_dict(), "vocab_size": len(tokenizer),
                "max_len": decoder.max_len, "metrics": metrics}, save_path)

    payload = {
        "task": "caption",
        "config": {k: v for k, v in vars(args).items() if k not in ("json", "out", "save")},
        "data": {"train": len(train_ds), "val": len(val_ds)},
        "loss": {"first_20": round(sum(losses[:20]) / 20, 4),
                 "last_20": round(sum(losses[-20:]) / 20, 4)},
        "metrics": metrics,
        "elapsed_s": round(elapsed, 1),
        "saved": str(save_path),
        "frozen_image_encoder": True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing["caption"] = payload
    out.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"\ncaption loss {payload['loss']['first_20']} → {payload['loss']['last_20']}")
        print(f"exact_match={metrics['exact_match']:.3f} token_acc={metrics['token_accuracy']:.3f}")
        for sample in metrics["samples"]:
            print(f"  digit {sample['image']}: {sample['generated']!r} "
                  f"(ref {sample['reference']!r})")
        print(f"wall {elapsed:.0f}s → {save_path}")


if __name__ == "__main__":
    main()
