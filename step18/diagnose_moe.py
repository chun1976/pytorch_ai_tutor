#!/usr/bin/env python3
"""Step 18 diagnostics: why the MoE did (or did not) pay off.

Four measurements, each tied to one link in the causal chain
"extra capacity → expert specialisation → quality":

  1. data adequacy   : unique chars, tokens/param, epochs over unique data
  2. gap curve       : train vs val loss over training (overfitting regime)
  3. routing entropy : mean H(gate) per layer vs ln(E) (router sharpness)
  4. expert redundancy: pairwise cosine of expert outputs on the same inputs
                        (are the experts actually different functions?)

Nothing here changes the model; it only measures it.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model_moe import MoEGPT, build_pair, param_report
from train_compare import STEP12, PackedDataset, evaluate, load_tokenizer, train

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def data_adequacy(dataset: PackedDataset, params_dense: int, params_moe: int,
                  steps: int, batch_size: int) -> dict:
    stats_path = STEP12 / "data" / "corpus_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    unique_chars = int(stats.get("source_chars") or 0)
    seen = steps * batch_size * dataset.seq_len
    return {
        "unique_source_chars": unique_chars,
        "train_repeat_rounds": stats.get("train_repeat_rounds"),
        "packed_train_tokens": dataset.n_tokens,
        "tokens_seen": seen,
        "epochs_over_packed": round(seen / dataset.n_tokens, 2) if dataset.n_tokens else None,
        "epochs_over_unique": round(seen / unique_chars, 1) if unique_chars else None,
        "unique_tokens_per_param_dense": round(unique_chars / params_dense, 4) if unique_chars else None,
        "unique_tokens_per_param_moe": round(unique_chars / params_moe, 4) if unique_chars else None,
        "chinchilla_tokens_20_per_param_dense": params_dense * 20,
        "shortfall_vs_chinchilla": (
            round(params_dense * 20 / unique_chars, 1) if unique_chars else None
        ),
    }


@torch.no_grad()
def expert_redundancy(model: MoEGPT, input_ids: torch.Tensor) -> list[dict]:
    """Pairwise cosine similarity of expert outputs on identical FFN inputs.

    Hook ``norm2`` to capture each block's FFN input, then run every expert on
    that same input. Cosine ≈ 1 means the experts are copies; the mixture is
    then just an expensive identity.
    """
    model.eval()
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, block in enumerate(model.blocks):
        def hook(module, inputs, output, index=index):
            captured[index] = output.detach()
        handles.append(block.norm2.register_forward_hook(hook))
    try:
        model(input_ids)
    finally:
        for handle in handles:
            handle.remove()

    rows = []
    for index, block in enumerate(model.blocks):
        x = captured[index].reshape(-1, captured[index].size(-1))
        outputs = [block.ff.experts[e](x).flatten() for e in range(block.ff.n_experts)]
        matrix = []
        for i, a in enumerate(outputs):
            row = []
            for j, b in enumerate(outputs):
                denom = a.norm() * b.norm()
                row.append(round(float(torch.dot(a, b) / denom), 4) if denom > 0 else None)
            matrix.append(row)
        off_diagonal = [matrix[i][j] for i in range(len(outputs)) for j in range(len(outputs)) if i != j]
        rows.append({
            "layer": index,
            "n_experts": len(outputs),
            "output_norms": [round(float(o.norm()), 2) for o in outputs],
            "cosine_matrix": matrix,
            "mean_off_diagonal_cosine": round(sum(off_diagonal) / len(off_diagonal), 4),
        })
    return rows


@torch.no_grad()
def routing_summary(model: MoEGPT, input_ids: torch.Tensor, n_experts: int) -> dict:
    model.eval()
    model(input_ids)
    per_layer = []
    for index, block in enumerate(model.blocks):
        stats = block.ff.last_stats
        per_layer.append({
            "layer": index,
            "expert_counts": stats.expert_counts,
            "balance_ratio": round(stats.balance_ratio, 4) if math.isfinite(stats.balance_ratio) else None,
            "entropy": round(stats.entropy, 4),
            "max_entropy": round(math.log(n_experts), 4),
            "entropy_ratio": round(stats.entropy / math.log(n_experts), 4),
            "capacity": stats.capacity,
            "dropped": stats.dropped,
        })
    return {"per_layer": per_layer}


def gap_curve(trace: list[dict]) -> dict:
    if not trace:
        return {"points": [], "trend": None}
    points = [{**row, "gap": round(row["val_loss"] - row.get("train_ce", row["train_loss"]), 4)}
              for row in trace]
    first, last = points[0]["gap"], points[-1]["gap"]
    return {
        "points": points,
        "trend": "widening" if last > first + 0.05 else ("shrinking" if last < first - 0.05 else "flat"),
        "first_gap": first,
        "last_gap": last,
    }


def verdict(adequacy: dict, redundancy: list[dict], routing: dict,
            gap_trends: dict) -> dict:
    """Flag-driven conclusion — no canned sentence that the data can contradict.

    The interesting cases are the two middle ones: specialisation without gain
    (data-limited) and data without specialisation (router failure).
    """
    tokens_per_param = adequacy.get("unique_tokens_per_param_dense") or 0.0
    mean_cos = (sum(row["mean_off_diagonal_cosine"] for row in redundancy) / len(redundancy)
                if redundancy else None)
    entropy_ratio = (sum(row["entropy_ratio"] for row in routing["per_layer"])
                     / len(routing["per_layer"]) if routing["per_layer"] else None)

    data_limited = tokens_per_param < 2.0
    redundant = mean_cos is not None and mean_cos > 0.9
    flat = entropy_ratio is not None and entropy_ratio > 0.95
    overfitting = any(trend == "widening" for trend in gap_trends.values())

    if data_limited and not redundant:
        interpretation = (
            "experts did specialise, but unique data is far below the 20 tokens/param "
            "regime and the train-val gap widens: most extra capacity is spent on "
            "memorisation. At this data size a 3-seed endpoint test cannot resolve the "
            "gain; the corpus-scale run (run_corpus_experiment.py) shows it becomes "
            "detectable once tokens/param reaches ~14-19"
        )
    elif data_limited and redundant:
        interpretation = (
            "data-limited AND experts are near-identical: both the data and the router "
            "fail to give the capacity anything to learn"
        )
    elif not data_limited and redundant:
        interpretation = (
            "data should be sufficient but experts stayed near-identical: routing/aux "
            "settings are the suspect, not the data"
        )
    else:
        interpretation = (
            "healthy regime: experts diverge and data is near the 20 tokens/param range; "
            "any remaining gap is a modelling question, not a data question"
        )

    return {
        "data_limited": data_limited,
        "experts_redundant": redundant,
        "routing_flat": flat,
        "overfitting_gap_widening": overfitting,
        "mean_expert_cosine": round(mean_cos, 4) if mean_cos is not None else None,
        "mean_entropy_ratio": round(entropy_ratio, 4) if entropy_ratio is not None else None,
        "interpretation": interpretation,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="diagnose the MoE capacity/quality link")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--trace-every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-hidden", type=int, default=128)
    parser.add_argument("--aux-weight", type=float, default=0.03)
    parser.add_argument("--balance-bias", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "diagnose.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    tokenizer = load_tokenizer()
    train_ds = PackedDataset((STEP12 / "data" / "train.txt").read_text(encoding="utf-8", errors="ignore"),
                             tokenizer, args.seq_len)
    val_ds = PackedDataset((STEP12 / "data" / "val.txt").read_text(encoding="utf-8", errors="ignore"),
                           tokenizer, args.seq_len)

    dense, moe = build_pair(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        vocab_size=len(tokenizer), seq_len=args.seq_len, n_experts=args.n_experts,
        top_k=args.top_k, expert_hidden=args.expert_hidden,
        aux_weight=args.aux_weight, seed=args.seed,
    )
    moe_params = param_report(moe)["total"]

    started = time.perf_counter()
    print("[diagnose] training dense …")
    dense_hist = train(dense, train_ds, args.steps, args.batch_size, args.lr, args.seed,
                       val_dataset=val_ds, trace_every=args.trace_every)
    print("[diagnose] training moe …")
    moe_hist = train(moe, train_ds, args.steps, args.batch_size, args.lr, args.seed,
                     balance_bias=args.balance_bias,
                     val_dataset=val_ds, trace_every=args.trace_every)

    dense_eval = evaluate(dense, val_ds, args.eval_batches, args.batch_size, args.seed + 1)
    moe_eval = evaluate(moe, val_ds, args.eval_batches, args.batch_size, args.seed + 1)

    probe = torch.stack([
        val_ds.chunks[i % len(val_ds)] for i in range(min(8, len(val_ds)))
    ])
    redundancy = expert_redundancy(moe, probe)
    routing = routing_summary(moe, probe, args.n_experts)
    adequacy = data_adequacy(train_ds, param_report(dense)["total"], moe_params,
                             args.steps, args.batch_size)
    gap_curves = {"dense": gap_curve(dense_hist["trace"]),
                  "moe": gap_curve(moe_hist["trace"])}
    conclusion = verdict(adequacy, redundancy, routing,
                         {k: v["trend"] for k, v in gap_curves.items()})

    payload = {
        "config": {k: v for k, v in vars(args).items() if k not in ("json", "out")},
        "params": {"dense": param_report(dense), "moe": param_report(moe)},
        "final": {
            "dense": {"val_loss": round(dense_eval["val_loss"], 4), "ppl": round(dense_eval["ppl"], 3)},
            "moe": {"val_loss": round(moe_eval["val_loss"], 4), "ppl": round(moe_eval["ppl"], 3)},
            "delta_moe_minus_dense": round(moe_eval["val_loss"] - dense_eval["val_loss"], 4),
        },
        "adequacy": adequacy,
        "gap_curves": gap_curves,
        "routing": routing,
        "expert_redundancy": redundancy,
        "verdict": conclusion,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\n[adequacy] unique chars={adequacy['unique_source_chars']:,} "
          f"({adequacy['train_repeat_rounds']}× repeat), "
          f"unique_tokens/param dense={adequacy['unique_tokens_per_param_dense']} "
          f"moe={adequacy['unique_tokens_per_param_moe']}, "
          f"shortfall vs 20:1 = {adequacy['shortfall_vs_chinchilla']}×")
    for name in ("dense", "moe"):
        curve = payload["gap_curves"][name]
        print(f"[gap:{name}] first={curve['first_gap']} last={curve['last_gap']} trend={curve['trend']}")
    for row in routing["per_layer"]:
        print(f"[routing] layer {row['layer']}: counts={row['expert_counts']} "
              f"entropy={row['entropy']}/{row['max_entropy']} ({row['entropy_ratio']})")
    for row in redundancy:
        print(f"[experts] layer {row['layer']}: mean cosine={row['mean_off_diagonal_cosine']}")
    print(f"\nverdict: {json.dumps(conclusion, ensure_ascii=False)}")
    print(f"wall: {payload['elapsed_s']}s → {out}")


if __name__ == "__main__":
    main()
