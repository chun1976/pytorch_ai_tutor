#!/usr/bin/env python3
"""Step 18: train a matched dense FFN and a 4-expert MoE on the same data.

Fairness protocol:
  - identical d_model / heads / layers / vocab / seq_len / tokenizer / data
  - dense FFN hidden = top_k × expert_hidden, so per-token FFN FLOPs match
  - identical batch order (one generator, consumed by both runs)
  - same step budget and LR schedule

Reported: val loss / PPL / BPC, total vs activated params, expert balance
(max/min of dispatch counts), drop rate, aux loss.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

from model_moe import MoEGPT, build_pair, param_report

HERE = Path(__file__).resolve().parent
STEP12 = HERE.parent / "step12"


# ---------------------------------------------------------------------------
# Tokenizer / data (reuse Step 12 artefacts, no new corpus)
# ---------------------------------------------------------------------------
def load_tokenizer(path: Optional[Path] = None):
    path = path or STEP12 / "data" / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run step12/prepare_corpus.py first")
    if "step12_tokenizer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("step12_tokenizer", STEP12 / "tokenizer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_tokenizer"] = module
        spec.loader.exec_module(module)
    return sys.modules["step12_tokenizer"].BPETokenizer.load(path)


class PackedDataset:
    """Concatenate the corpus and cut it into fixed-length chunks (Step 12 style)."""

    def __init__(self, text: str, tokenizer, seq_len: int) -> None:
        ids = tokenizer.encode(text)
        n_chunks = len(ids) // seq_len
        if n_chunks == 0:
            raise ValueError(f"corpus too short for seq_len={seq_len}")
        self.chunks = torch.tensor(
            [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_chunks)], dtype=torch.long
        )
        self.seq_len = seq_len
        self.n_tokens = n_chunks * seq_len
        self.n_chars = len(text)

    def __len__(self) -> int:
        return self.chunks.size(0)

    def batch(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        index = torch.randint(0, len(self), (batch_size,), generator=generator)
        return self.chunks[index]

    @property
    def chars_per_token(self) -> float:
        return self.n_chars / self.n_tokens if self.n_tokens else 1.0


def batch_stream(dataset: PackedDataset, batch_size: int, seed: int) -> Iterator[torch.Tensor]:
    """Deterministic, reusable batch order shared by both runs."""
    generator = torch.Generator().manual_seed(seed)
    while True:
        yield dataset.batch(batch_size, generator)


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def forward_loss(model, input_ids: torch.Tensor) -> dict:
    return model(input_ids, input_ids)


def metric_loss(out: dict) -> torch.Tensor:
    """Loss used for *reporting*: CE only.

    MoE's ``loss`` also contains ``aux_weight · aux``, which is an optimisation
    signal, not model quality. Comparing it against a dense model that has no
    aux term silently penalises the MoE by ~0.06 nats.
    """
    ce = out.get("ce_loss")
    return ce if ce is not None else out["loss"]


def evaluate_loss(model, dataset: PackedDataset, batches: int, batch_size: int, seed: int) -> float:
    """Cheap loss-only eval used for the train/val gap trace."""
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for _ in range(batches):
            input_ids = dataset.batch(batch_size, generator)
            total += float(metric_loss(forward_loss(model, input_ids)).detach())
    model.train(was_training)
    return total / max(1, batches)


def train(model, dataset: PackedDataset, steps: int, batch_size: int, lr: float,
          seed: int, balance_bias: float = 0.0, log_every: int = 50,
          val_dataset: Optional[PackedDataset] = None, trace_every: int = 0,
          trace_batches: int = 4) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(1, min(30, steps // 10))
    stream = batch_stream(dataset, batch_size, seed)
    model.train()
    history = []
    history_ce = []
    trace = []
    module = torch.nn.utils.clip_grad_norm_

    for step in range(1, steps + 1):
        if step <= warmup:
            scale = step / warmup
        else:
            progress = (step - warmup) / max(1, steps - warmup)
            scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr * scale

        input_ids = next(stream)
        out = forward_loss(model, input_ids)
        loss = out["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        module(model.parameters(), 1.0)
        optimizer.step()
        if balance_bias > 0 and isinstance(model, MoEGPT):
            model.update_balance(balance_bias)

        history.append(float(loss.detach()))
        history_ce.append(float(metric_loss(out).detach()))
        if val_dataset is not None and trace_every and step % trace_every == 0:
            val_loss = evaluate_loss(model, val_dataset, trace_batches, batch_size, seed + 1)
            recent = history[-20:]
            recent_ce = history_ce[-20:]
            trace.append({"step": step,
                          "train_loss": round(sum(recent) / len(recent), 4),
                          "train_ce": round(sum(recent_ce) / len(recent_ce), 4),
                          "val_loss": round(val_loss, 4)})
        if log_every and step % log_every == 0:
            recent = sum(history[-log_every:]) / log_every
            print(f"  step {step:>4}/{steps}  loss={recent:.4f}  lr={lr * scale:.2e}")
    model.eval()
    return {
        "steps": steps,
        "first_loss": history[0] if history else None,
        "last_loss": history[-1] if history else None,
        "mean_last_20": sum(history[-20:]) / len(history[-20:]) if history else None,
        "trace": trace,
    }


@torch.no_grad()
def evaluate(model, dataset: PackedDataset, batches: int, batch_size: int, seed: int) -> dict:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    losses, aux = [], []
    for _ in range(batches):
        input_ids = dataset.batch(batch_size, generator)
        out = forward_loss(model, input_ids)
        losses.append(float(metric_loss(out).detach()))
        if "aux_loss" in out:
            aux.append(float(out["aux_loss"].detach()))
    mean_loss = sum(losses) / len(losses)
    bpc = mean_loss / math.log(2) * dataset.chars_per_token

    stats = model.routing_stats() if isinstance(model, MoEGPT) else []
    counts = [sum(layer["expert_counts"][i] for layer in stats) for i in range(len(stats[0]["expert_counts"]))] if stats else []
    ratio = (max(counts) / min(counts)) if counts and min(counts) > 0 else (float("inf") if counts else float("nan"))
    dropped = sum(layer["dropped"] for layer in stats)
    slots = sum(layer["n_slots"] for layer in stats)

    return {
        "val_loss": mean_loss,          # CE only — comparable across dense/MoE
        "aux_loss_weighted": (sum(aux) / len(aux) * model.aux_weight) if aux else None,
        "ppl": math.exp(min(mean_loss, 50)),
        "bpc": bpc,
        "aux_loss": (sum(aux) / len(aux)) if aux else None,
        "expert_counts": counts,
        "balance_ratio": ratio if math.isfinite(ratio) else ratio,
        "drop_rate": (dropped / slots) if slots else 0.0,
        "routing": stats,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="dense vs 4-expert MoE, matched activated params")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", default=str(STEP12 / "data"),
                        help="directory with train.txt / val.txt / tokenizer.json")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer path (default: <data-dir>/tokenizer.json)")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-hidden", type=int, default=128)
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--balance-bias", type=float, default=0.01,
                        help="auxiliary-loss-free expert bias step (0 disables)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "moe.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device(args.device)

    data_dir = Path(args.data_dir)
    tokenizer = load_tokenizer(Path(args.tokenizer) if args.tokenizer
                               else data_dir / "tokenizer.json")
    train_text = (data_dir / "train.txt").read_text(encoding="utf-8", errors="ignore")
    val_text = (data_dir / "val.txt").read_text(encoding="utf-8", errors="ignore")
    train_ds = PackedDataset(train_text, tokenizer, args.seq_len)
    val_ds = PackedDataset(val_text, tokenizer, args.seq_len)
    print(f"data: {data_dir} → {len(train_ds)} train chunks, {len(val_ds)} val chunks, "
          f"vocab={len(tokenizer)}")

    dense, moe = build_pair(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        vocab_size=len(tokenizer), seq_len=args.seq_len,
        n_experts=args.n_experts, top_k=args.top_k, expert_hidden=args.expert_hidden,
        capacity_factor=args.capacity_factor, aux_weight=args.aux_weight, seed=args.seed,
    )
    dense.to(device)
    moe.to(device)

    started = time.perf_counter()
    results = {}
    for name, model in (("dense", dense), ("moe", moe)):
        print(f"\n[{name}] params={param_report(model)}")
        history = train(model, train_ds, args.steps, args.batch_size, args.lr, args.seed,
                        balance_bias=args.balance_bias if name == "moe" else 0.0)
        metrics = evaluate(model, val_ds, args.eval_batches, args.batch_size, args.seed + 1)
        results[name] = {"params": param_report(model), "train": history, **metrics}
        print(f"[{name}] val_loss={metrics['val_loss']:.4f} ppl={metrics['ppl']:.2f} "
              f"bpc={metrics['bpc']:.3f}"
              + (f" balance={metrics['balance_ratio']:.2f} drop={metrics['drop_rate']:.2%}"
                 if name == "moe" else ""))
    elapsed = time.perf_counter() - started

    acceptance = {
        "matched_activated_ffn_params": (
            results["dense"]["params"]["activated_ffn_per_token"]
            == results["moe"]["params"]["activated_ffn_per_token"]
        ),
        "activated_param_gap": results["moe"]["params"]["activated"] - results["dense"]["params"]["activated"],
        "balance_target": 1.5,
        "balance_ok": results["moe"]["balance_ratio"] < 1.5,
        "moE_better_or_equal": results["moe"]["val_loss"] <= results["dense"]["val_loss"],
    }
    payload = {
        "config": {k: v for k, v in vars(args).items() if k not in ("json", "out")},
        "data": {"train_chunks": len(train_ds), "val_chunks": len(val_ds),
                 "chars_per_token": train_ds.chars_per_token},
        "results": results,
        "acceptance": acceptance,
        "elapsed_s": elapsed,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\n{'model':<6} {'total':>10} {'active':>10} {'val_loss':>9} {'ppl':>8} {'bpc':>6}")
    for name in ("dense", "moe"):
        row = results[name]
        print(f"{name:<6} {row['params']['total']:>10,} {row['params']['activated']:>10,} "
              f"{row['val_loss']:>9.4f} {row['ppl']:>8.2f} {row['bpc']:>6.3f}")
    print(f"\nMoE balance: {results['moe']['balance_ratio']:.2f} "
          f"(target < {acceptance['balance_target']}) → {'PASS' if acceptance['balance_ok'] else 'FAIL'}")
    print(f"wall: {elapsed:.1f}s → {out}")


if __name__ == "__main__":
    main()
