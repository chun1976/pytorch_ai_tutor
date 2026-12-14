#!/usr/bin/env python3
"""E2: distillation vs from-scratch, same student size and budget.

teacher = step12 tiny (3.4M); student = 0.9M (d128/2 layers).
Arms: alpha=0.5, T=2 (distilled) and alpha=1.0 (CE only, control).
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "step12"))

from model import GPT, GPTConfig  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402


def load_ids(tokenizer, path: Path) -> torch.Tensor:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.extend(tokenizer.encode(line))
    return torch.tensor(ids, dtype=torch.long)


def build_student(vocab: int, seed: int) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(d_model=128, n_heads=4, n_layers=2, n_kv_heads=2,
                    vocab_size=vocab, max_seq_len=256, ffn_hidden=352)
    return GPT(cfg)


def batches(data: torch.Tensor, steps: int, batch: int, seq: int, rng: random.Random):
    for _ in range(steps):
        starts = [rng.randrange(0, max(1, len(data) - seq - 1)) for _ in range(batch)]
        yield torch.stack([data[s:s + seq + 1] for s in starts])


def train_arm(student, teacher, data, steps, batch, seq, lr, alpha, T, seed):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr)
    student.train()
    for chunk in batches(data, steps, batch, seq, rng):
        inputs, labels = chunk[:, :-1], chunk[:, 1:]
        out = student(inputs, labels=labels)
        ce = out["loss"]
        if alpha < 1.0:
            with torch.no_grad():
                t_logits = teacher(inputs)["logits"]
            s_logits = out["logits"]
            kl = F.kl_div(F.log_softmax(s_logits / T, dim=-1),
                          F.softmax(t_logits / T, dim=-1),
                          reduction="batchmean") * (T * T)
            loss = alpha * ce + (1 - alpha) * kl
        else:
            loss = ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
    return student


def chunk_ce(model, data, seq=128, chunks=24):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(chunks):
            start = i * seq
            chunk = data[start:start + seq + 1]
            if len(chunk) < seq + 1:
                break
            result = model(chunk.unsqueeze(0)[:, :-1], labels=chunk.unsqueeze(0)[:, 1:])
            out.append(float(result["loss"]))
    return out


def bootstrap(a, b, rounds=2000):
    rng = random.Random(42)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n
                   for _ in range(rounds))
    mean = sum(b[i] - a[i] for i in range(n)) / n
    return round(mean, 4), round(diffs[int(0.025 * rounds)], 4), round(diffs[int(0.975 * rounds)], 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default=str(ROOT / "step12" / "checkpoints" / "latest.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "step12" / "data" / "tokenizer.json"))
    parser.add_argument("--train", default=str(ROOT / "step12" / "data" / "train.txt"))
    parser.add_argument("--val", default=str(ROOT / "step12" / "data" / "val.txt"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "distill.json"))
    args = parser.parse_args()

    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    payload = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = GPT(GPTConfig(**payload["config"]))
    teacher.load_state_dict(payload["model"])
    teacher.eval()

    train_ids = load_ids(tokenizer, Path(args.train))
    val_ids = load_ids(tokenizer, Path(args.val))

    started = time.perf_counter()
    student_distill = build_student(vocab, args.seed)
    train_arm(student_distill, teacher, train_ids, args.steps, args.batch_size,
              args.seq_len, args.lr, alpha=0.5, T=2.0, seed=args.seed)

    student_base = build_student(vocab, args.seed)
    train_arm(student_base, teacher, train_ids, args.steps, args.batch_size,
              args.seq_len, args.lr, alpha=1.0, T=2.0, seed=args.seed)
    seconds = round(time.perf_counter() - started, 1)

    ce_distill = chunk_ce(student_distill, val_ids)
    ce_base = chunk_ce(student_base, val_ids)
    delta, low, high = bootstrap(ce_distill, ce_base)      # positive = baseline worse = distill better
    ppl = lambda ce: round(math.exp(sum(ce) / len(ce)), 3)

    result = {
        "teacher_params": sum(p.numel() for p in teacher.parameters()),
        "student_params": sum(p.numel() for p in student_distill.parameters()),
        "steps": args.steps, "seconds": seconds,
        "val_chunks": len(ce_distill),
        "ppl": {"distilled": ppl(ce_distill), "baseline": ppl(ce_base)},
        "ce_delta_distill_minus_base": {"mean": delta, "ci95": [low, high]},
        "accept": delta > 0 and low > 0,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
