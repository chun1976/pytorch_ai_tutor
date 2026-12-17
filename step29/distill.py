#!/usr/bin/env python3
"""E2: distillation vs from-scratch, same student size and budget.

Two arms: alpha=0.5, T=2 (distilled, token-mean KL) and alpha=1.0 (CE only).
The teacher checkpoint is passed via --teacher (original E2 used step12 tiny).
E2 retest protocol: docs/research/E2-retest.md.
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

# Load step12 modules by explicit path: a bare ``import model`` can resolve to
# another step's model.py when the whole test suite has already imported it.
import importlib.util  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module          # dataclasses needs the module registered
    spec.loader.exec_module(module)
    return module


_step12_model = _load_module("step29_step12_model", ROOT / "step12" / "model.py")
GPT, GPTConfig = _step12_model.GPT, _step12_model.GPTConfig
_step12_tokenizer = _load_module("step29_step12_tokenizer", ROOT / "step12" / "tokenizer.py")
BPETokenizer = _step12_tokenizer.BPETokenizer


def load_ids(tokenizer, path: Path) -> torch.Tensor:
    ids = []
    bos = tokenizer._vocab.get("<bos>", 1)
    eos = tokenizer._vocab.get("<eos>", 2)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.extend([bos] + tokenizer.encode(line) + [eos])
    return torch.tensor(ids, dtype=torch.long)


def build_student(vocab: int, seed: int) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(d_model=128, n_heads=4, n_layers=2, n_kv_heads=2,
                    vocab_size=vocab, max_seq_len=256, ffn_hidden=352)
    return GPT(cfg)


def kd_loss(student_logits, teacher_logits, temperature: float):
    """Token-mean KL(student/T || teacher/T) * T^2.

    Note: ``F.kl_div(..., reduction="batchmean")`` divides only by the batch
    dimension, so on (B, T, V) it is T times too large; we reduce over vocab
    then average over all B*T tokens instead.
    """
    log_teacher = F.log_softmax(teacher_logits / temperature, dim=-1)
    log_student = F.log_softmax(student_logits / temperature, dim=-1)
    per_token = (log_teacher.exp() * (log_teacher - log_student)).sum(dim=-1)
    return per_token.mean() * (temperature * temperature)


def batches(data: torch.Tensor, steps: int, batch: int, seq: int, rng: random.Random):
    for _ in range(steps):
        starts = [rng.randrange(0, max(1, len(data) - seq - 1)) for _ in range(batch)]
        yield torch.stack([data[s:s + seq + 1] for s in starts])


def train_arm(student, teacher, data, steps, batch, seq, lr, alpha, T, seed, device):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr)
    student.train()
    for chunk in batches(data, steps, batch, seq, rng):
        # GPT.forward shifts internally (logits[:, :-1] vs labels[:, 1:]);
        # pass the full (seq+1) chunk as both inputs and labels.
        inputs = chunk.to(device)
        out = student(inputs, labels=inputs)
        ce = out["loss"]
        if alpha < 1.0:
            with torch.no_grad():
                t_logits = teacher(inputs)["logits"]
            s_logits = out["logits"]
            kl = kd_loss(s_logits[:, :-1], t_logits[:, :-1], T)
            loss = alpha * ce + (1 - alpha) * kl
        else:
            loss = ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
    return student


def chunk_ce(model, data, seq=128, chunks=24, device=None):
    model.eval()
    device = device or next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(chunks):
            start = i * seq
            chunk = data[start:start + seq + 1].to(device)
            if len(chunk) < seq + 1:
                break
            ids = chunk.unsqueeze(0)
            result = model(ids, labels=ids)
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
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--val-chunks", type=int, default=24)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "distill.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    payload = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = GPT(GPTConfig(**payload["config"]))
    teacher.load_state_dict(payload["model"])
    teacher.to(device).eval()

    train_ids = load_ids(tokenizer, Path(args.train))
    val_ids = load_ids(tokenizer, Path(args.val))

    started = time.perf_counter()
    student_distill = build_student(vocab, args.seed).to(device)
    train_arm(student_distill, teacher, train_ids, args.steps, args.batch_size,
              args.seq_len, args.lr, alpha=args.alpha, T=args.temperature,
              seed=args.seed, device=device)

    student_base = build_student(vocab, args.seed).to(device)
    train_arm(student_base, teacher, train_ids, args.steps, args.batch_size,
              args.seq_len, args.lr, alpha=1.0, T=args.temperature,
              seed=args.seed, device=device)
    seconds = round(time.perf_counter() - started, 1)

    ce_distill = chunk_ce(student_distill, val_ids, chunks=args.val_chunks, device=device)
    ce_base = chunk_ce(student_base, val_ids, chunks=args.val_chunks, device=device)
    ce_teacher = chunk_ce(teacher, val_ids, chunks=args.val_chunks, device=device)
    # bootstrap(a, b) returns mean(b - a); pass baseline first to get distill - base
    delta, low, high = bootstrap(ce_base, ce_distill)      # negative = distilled better
    ppl = lambda ce: round(math.exp(sum(ce) / len(ce)), 3)

    result = {
        "teacher_params": sum(p.numel() for p in teacher.parameters()),
        "student_params": sum(p.numel() for p in student_distill.parameters()),
        "steps": args.steps, "seconds": seconds, "device": str(device),
        "batch_size": args.batch_size, "seq_len": args.seq_len, "lr": args.lr,
        "alpha": args.alpha, "temperature": args.temperature, "seed": args.seed,
        "val_chunks": len(ce_distill),
        "ppl": {"teacher": ppl(ce_teacher), "distilled": ppl(ce_distill),
                "baseline": ppl(ce_base)},
        "ce_delta_distill_minus_base": {"mean": delta, "ci95": [low, high]},
        "accept": delta < 0 and high < 0,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
