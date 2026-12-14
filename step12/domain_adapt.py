#!/usr/bin/env python3
"""E1: domain-adaptive continued pretraining on top of step12's checkpoint.

The "domain" is defined by keywords so the shift is real and reproducible:
sentences mentioning model/data/training vs everything else.

    python domain_adapt.py --steps 200 --out results/domain_adapt.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import GPT, GPTConfig  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402

KEYWORDS = ("模型", "数据", "训练", "学习", "AI", "神经网络", "推理", "算法")


def split_corpus(path: Path) -> tuple[list[str], list[str]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    domain = [line for line in lines if any(word in line for word in KEYWORDS)]
    general = [line for line in lines if not any(word in line for word in KEYWORDS)]
    return domain, general


def encode_lines(tokenizer, lines):
    ids = []
    for line in lines:
        ids.extend(tokenizer.encode(line))
    return torch.tensor(ids, dtype=torch.long)


def ppl(model, data: torch.Tensor, seq: int = 128, batches: int = 8) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            start = random.randrange(0, max(1, len(data) - seq - 1))
            chunk = data[start:start + seq + 1].unsqueeze(0)
            out = model(chunk[:, :-1], labels=chunk[:, 1:])
            total += float(out["loss"]) * (seq)
            count += seq
    return math.exp(total / count)


def train_arm(base_payload, train_ids, args, tokenizer):
    model = GPT(GPTConfig(**base_payload["config"]))
    model.load_state_dict(base_payload["model"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    seq = args.seq_len
    for _ in range(args.steps):
        starts = [random.randrange(0, max(1, len(train_ids) - seq - 1)) for _ in range(args.batch_size)]
        batch = torch.stack([train_ids[s:s + seq + 1] for s in starts])
        out = model(batch[:, :-1], labels=batch[:, 1:])
        optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(HERE / "checkpoints" / "latest.pt"))
    parser.add_argument("--tokenizer", default=str(HERE / "data" / "tokenizer.json"))
    parser.add_argument("--corpus", default=str(HERE / "data_sample" / "sample_corpus.txt"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(HERE / "results" / "domain_adapt.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer = BPETokenizer.load(args.tokenizer)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**payload["config"]))
    model.load_state_dict(payload["model"])
    model.train()

    domain, general = split_corpus(Path(args.corpus))
    if len(domain) < 10 or len(general) < 5:
        raise SystemExit(f"[fail] not enough domain/general lines: {len(domain)}/{len(general)}")
    random.shuffle(domain)
    cut = int(len(domain) * 0.8)
    domain_train, domain_hold = domain[:cut], domain[cut:]
    domain_train_ids = encode_lines(tokenizer, domain_train)
    domain_hold_ids = encode_lines(tokenizer, domain_hold)
    general_ids = encode_lines(tokenizer, general)

    before_domain = ppl(model, domain_hold_ids)
    before_general = ppl(model, general_ids)

    general_train = general[:max(10, int(len(general) * 0.5))]
    general_train_ids = encode_lines(tokenizer, general_train)
    started = time.perf_counter()
    arm_domain = train_arm(payload, domain_train_ids, args, tokenizer)
    arm_general = train_arm(payload, general_train_ids, args, tokenizer)
    seconds = round(time.perf_counter() - started, 1)

    def eval_both(model):
        return (ppl(model, domain_hold_ids), ppl(model, general_ids))

    d_after_dom, g_after_dom = eval_both(arm_domain)
    d_after_gen, g_after_gen = eval_both(arm_general)

    domain_gain_dom = (before_domain - d_after_dom) / before_domain
    domain_gain_gen = (before_domain - d_after_gen) / before_domain
    general_drift_dom = (g_after_dom - before_general) / before_general
    differential = domain_gain_dom - domain_gain_gen

    result = {
        "domain_lines": {"train": len(domain_train), "holdout": len(domain_hold)},
        "general_lines": len(general),
        "steps": args.steps, "seconds": seconds, "lr": args.lr,
        "ppl": {
            "domain_before": round(before_domain, 3), "general_before": round(before_general, 3),
            "domain_after_domain_arm": round(d_after_dom, 3),
            "domain_after_general_arm": round(d_after_gen, 3),
            "general_after_domain_arm": round(g_after_dom, 3),
            "general_after_general_arm": round(g_after_gen, 3),
        },
        "domain_gain_domain_arm": round(domain_gain_dom, 3),
        "domain_gain_general_arm": round(domain_gain_gen, 3),
        "differential_gain": round(differential, 3),
        "general_drift_domain_arm": round(general_drift_dom, 3),
        "accept": differential > 0 and general_drift_dom <= 0.05,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
