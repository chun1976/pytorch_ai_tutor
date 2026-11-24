#!/usr/bin/env python3
"""Step 17: speculative decoding (draft + target, greedy verification).

A small draft model proposes ``k`` tokens; the target model verifies them in a
*single* forward pass and accepts the longest matching prefix. Every accepted
token is one target forward avoided — the bonus token is the free extra token
the target produces at the first mismatch position.

Greedy only: sampling needs rejection-sampling bookkeeping that would double
the code for no extra lesson at this model scale.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from kv_cache import (
    KVCache,
    cached_forward,
    cached_generate,
    load_step12_model,
    load_tokenizer,
    merge_json,
    step12_model_module,
)

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Draft model
# ---------------------------------------------------------------------------
def build_draft(target, n_layers: int = 2, seed: int = 0):
    """Same shape as the target, fewer layers — cheap enough to run k times."""
    model_mod = step12_model_module()
    cfg = target.config
    torch.manual_seed(seed)
    config = model_mod.GPTConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        n_layers=n_layers,
        vocab_size=cfg.vocab_size,
        max_seq_len=cfg.max_seq_len,
        ffn_hidden=cfg.ffn_hidden,
        dropout=0.0,
    )
    return model_mod.GPT(config).eval()


def distill_draft(
    target,
    draft,
    steps: int = 800,
    batch_size: int = 8,
    seq_len: int = 64,
    lr: float = 1e-3,
    token_windows: Optional[torch.Tensor] = None,
    seed: int = 0,
    log_every: int = 200,
) -> dict:
    """Train the draft to reproduce the target's argmax next-token predictions.

    Hard distillation (cross-entropy against the teacher's argmax) is enough
    here: acceptance only cares whether the draft's top-1 matches.
    """
    generator = torch.Generator().manual_seed(seed)
    device = next(target.parameters()).device
    if token_windows is None:
        token_windows = torch.randint(0, target.config.vocab_size,
                                      (max(batch_size * 8, 32), seq_len), generator=generator)

    optimizer = torch.optim.AdamW(draft.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    losses = []
    for step in range(1, steps + 1):
        index = torch.randint(0, token_windows.size(0), (batch_size,), generator=generator)
        inputs = token_windows[index].to(device)
        with torch.no_grad():
            teacher = torch.argmax(target.forward(inputs)["logits"], dim=-1)

        logits = draft.forward(inputs)["logits"]
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            teacher[:, :-1].reshape(-1),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            print(f"[distill] step {step}/{steps} loss={losses[-1]:.4f}")

    # Held-out top-1 agreement: the metric that actually predicts acceptance.
    agreement = None
    with torch.no_grad():
        holdout = token_windows[-min(32, token_windows.size(0)):].to(device)
        teacher = torch.argmax(target.forward(holdout)["logits"], dim=-1)
        draft_top1 = torch.argmax(draft.forward(holdout)["logits"], dim=-1)
        agreement = float((draft_top1[:, :-1] == teacher[:, :-1]).float().mean())

    return {
        "steps": steps,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "top1_agreement": agreement,
        "params": sum(p.numel() for p in draft.parameters()),
    }


# ---------------------------------------------------------------------------
# Speculative decoding
# ---------------------------------------------------------------------------
@torch.no_grad()
def speculative_generate(
    target,
    draft,
    prompt_ids: list[int],
    max_new_tokens: int = 32,
    k: int = 4,
) -> dict:
    """Greedy speculative decoding. Returns tokens and acceptance statistics."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if k <= 0:
        raise ValueError("k must be positive")

    device = next(target.parameters()).device
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = list(prompt_ids)

    # Invariant: both caches hold output[:-1]; the next token is undecided.
    target_cache = KVCache.for_model(target, 1)
    draft_cache = KVCache.for_model(draft, 1)
    if len(output) > 1:
        prefix = prompt[:, :-1]
        cached_forward(target, prefix, target_cache)
        cached_forward(draft, prefix, draft_cache)

    next_input = int(prompt[0, -1])  # token whose successor we need first
    start = time.perf_counter()
    proposed_total = accepted_total = iterations = 0

    while len(output) - len(prompt_ids) < max_new_tokens:
        # --- draft proposes k tokens -------------------------------------
        proposals: list[int] = []
        token = next_input
        for _ in range(k):
            logits = cached_forward(draft, torch.tensor([[token]], device=device), draft_cache)
            token = int(torch.argmax(logits[0, -1]).item())
            proposals.append(token)
        proposed_total += k

        # --- target verifies [next_input, p1..pk] in one forward ----------
        verify = torch.tensor([[next_input] + proposals], dtype=torch.long, device=device)
        logits = cached_forward(target, verify, target_cache)
        predictions = [int(t) for t in torch.argmax(logits[0], dim=-1)]

        matched = 0
        for index, proposal in enumerate(proposals):
            if predictions[index] == proposal:
                matched += 1
            else:
                break
        accepted_total += matched
        bonus = predictions[matched]

        # --- roll caches back to the accepted prefix ----------------------
        accepted_tokens = [next_input] + proposals[:matched]
        new_output = proposals[:matched] + [bonus]

        keep = len(output) - 1
        target_cache.truncate(keep)
        draft_cache.truncate(keep)
        replay = torch.tensor([accepted_tokens], dtype=torch.long, device=device)
        cached_forward(target, replay, target_cache)
        cached_forward(draft, replay, draft_cache)

        output.extend(new_output)
        next_input = bonus
        iterations += 1

        if len(output) - len(prompt_ids) >= max_new_tokens:
            break

    elapsed = time.perf_counter() - start
    # A speculative iteration can overshoot by up to k tokens; clip to the ask.
    output = output[:len(prompt_ids) + max_new_tokens]
    generated = output[len(prompt_ids):]
    return {
        "tokens": output,
        "generated": generated,
        "new_tokens": len(generated),
        "k": k,
        "iterations": iterations,
        "proposed": proposed_total,
        "accepted": accepted_total,
        "acceptance_rate": accepted_total / proposed_total if proposed_total else 0.0,
        "tokens_per_iteration": len(generated) / iterations if iterations else 0.0,
        "elapsed_s": elapsed,
        "tokens_per_s": len(generated) / elapsed if elapsed else float("inf"),
    }


# ---------------------------------------------------------------------------
# Paper trail helpers
# ---------------------------------------------------------------------------
def load_corpus_windows(tokenizer, path: Path, seq_len: int, count: int, seed: int = 0) -> Optional[torch.Tensor]:
    """Real text windows for distillation; ``None`` falls back to random tokens."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    ids = tokenizer.encode(text)
    if len(ids) < seq_len + 1:
        return None
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len, (count,), generator=generator)
    return torch.tensor([ids[s:s + seq_len] for s in starts.tolist()], dtype=torch.long)


def build_rollout_windows(
    target,
    source_windows: torch.Tensor,
    count: int = 48,
    prompt_len: int = 16,
    gen_len: int = 32,
) -> torch.Tensor:
    """Distillation data drawn from the target's *own* greedy continuations.

    Corpus text alone is not enough: the draft is asked to predict after tokens
    the target would never emit, and exposure bias collapses acceptance to ~0.
    """
    rows = []
    for index in range(count):
        prompt = source_windows[index % source_windows.size(0), :prompt_len].unsqueeze(0)
        out = cached_generate(target, prompt, max_new_tokens=gen_len)["tokens"][0]
        rows.append(out)
    return torch.stack(rows)


def _run_suite(target, draft, prompt_ids: list[int], ks: list[int], max_new_tokens: int,
               repeats: int = 3) -> list[dict]:
    baseline_times = []
    baseline_tokens = None
    for _ in range(repeats):
        out = cached_generate(target, torch.tensor([prompt_ids]), max_new_tokens)
        baseline_times.append(out["elapsed_s"])
        baseline_tokens = out["tokens"][0, len(prompt_ids):].tolist()
    baseline_s = sorted(baseline_times)[len(baseline_times) // 2]

    rows = []
    for k in ks:
        times = []
        result = None
        for _ in range(repeats):
            result = speculative_generate(target, draft, prompt_ids, max_new_tokens, k)
            times.append(result["elapsed_s"])
        median_s = sorted(times)[len(times) // 2]
        rows.append({
            "k": k,
            "acceptance_rate": result["acceptance_rate"],
            "tokens_per_iteration": result["tokens_per_iteration"],
            "elapsed_s": median_s,
            "tokens_per_s": max_new_tokens / median_s,
            "speedup_vs_target_only": baseline_s / median_s,
            "matches_target": result["generated"][:len(baseline_tokens)] == baseline_tokens,
        })
    return {"rows": rows, "baseline_s": baseline_s,
            "baseline_tokens_per_s": max_new_tokens / baseline_s}


def main() -> None:
    parser = argparse.ArgumentParser(description="speculative decoding with a distilled draft")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--draft-layers", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=800)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--k", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(HERE / "results" / "infer.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    target, meta = load_step12_model(args.checkpoint, device=args.device)
    draft = build_draft(target, n_layers=args.draft_layers, seed=args.seed)

    windows = None
    corpus_note = "random tokens (no tokenizer/corpus)"
    try:
        tokenizer = load_tokenizer()
        windows = load_corpus_windows(tokenizer, HERE.parent / "step12" / "data" / "train.txt",
                                      args.seq_len, count=256, seed=args.seed)
        if windows is not None:
            corpus_note = "step12/data/train.txt"
    except FileNotFoundError:
        tokenizer = None

    distill = distill_draft(target, draft, steps=args.train_steps, seq_len=args.seq_len,
                            token_windows=windows, seed=args.seed)

    prompt_ids = windows[0, :16].tolist() if windows is not None else [1, 2, 3, 4, 5, 6, 7, 8]

    # Two drafts, two data regimes: corpus text (exposure bias bites) and the
    # target's own rollouts (what the draft actually faces at inference).
    rollout_windows = build_rollout_windows(target, windows) if windows is not None else None
    rollout_draft = build_draft(target, n_layers=args.draft_layers, seed=args.seed + 1)
    rollout_distill = distill_draft(target, rollout_draft, steps=args.train_steps, seq_len=64,
                                    token_windows=rollout_windows, seed=args.seed + 1)

    corpus_suite = _run_suite(target, draft, prompt_ids, args.k, args.max_new_tokens)
    rollout_suite = _run_suite(target, rollout_draft, prompt_ids, args.k, args.max_new_tokens)

    payload = {
        "model": meta,
        "draft_layers": args.draft_layers,
        "corpus": corpus_note,
        "corpus_only": {"distill": distill, **corpus_suite},
        "target_rollouts": {
            "distill": rollout_distill,
            "windows": None if rollout_windows is None else int(rollout_windows.size(0)),
            **rollout_suite,
        },
        "note": "greedy only; speculative decoding does not guarantee a speedup on CPU",
    }
    merge_json(args.out, "speculative", payload)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"target: {meta['source']}  draft: {args.draft_layers} layers "
          f"({rollout_distill['params']:,} params)")
    print(f"baseline (target only): {rollout_suite['baseline_tokens_per_s']:.1f} tok/s")
    for label, suite, distill_info in (("corpus text", corpus_suite, distill),
                                       ("target rollouts", rollout_suite, rollout_distill)):
        print(f"\n{label}  top1={distill_info['top1_agreement']:.1%}  "
              f"loss {distill_info['final_loss']:.3f}")
        print(f"{'k':>3} {'accept':>8} {'tok/iter':>9} {'tok/s':>9} {'speedup':>8} {'same':>6}")
        for row in suite["rows"]:
            print(f"{row['k']:>3} {row['acceptance_rate']:>7.1%} {row['tokens_per_iteration']:>9.2f} "
                  f"{row['tokens_per_s']:>9.1f} {row['speedup_vs_target_only']:>8.2f} "
                  f"{str(row['matches_target']):>6}")
    print(f"\nresults → {args.out}")


if __name__ == "__main__":
    main()
