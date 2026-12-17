#!/usr/bin/env python3
"""E2 retest v2: effective-teacher gate on dev, then 3-seed distillation test.

Pre-registered in docs/research/E2-retest-2.md (do not tune after reading test).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill  # noqa: E402
from distill import (  # noqa: E402
    BPETokenizer,
    GPT,
    GPTConfig,
    batches,
    build_student,
    kd_loss,
    load_ids,
)

ROOT = HERE.parent


# ---------------------------------------------------------------------------
# Statistics (pure functions, tested without GPU)
# ---------------------------------------------------------------------------
def paired_bootstrap(deltas: list[float], rounds: int = 2000,
                     seed: int = 42) -> tuple[float, float, float]:
    """Mean and 95% percentile CI of paired block deltas."""
    n = len(deltas)
    if n == 0:
        raise ValueError("no deltas to bootstrap")
    mean = sum(deltas) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(rounds)
    )
    return (round(mean, 6),
            round(boots[int(0.025 * rounds)], 6),
            round(boots[int(0.975 * rounds)], 6))


def gate_metrics(teacher_ce: list[float],
                 baseline_ce: dict[int, list[float]],
                 rounds: int = 2000) -> dict:
    """Effective-teacher check on dev: teacher vs mean of baseline seeds."""
    n = len(teacher_ce)
    if not baseline_ce or any(len(v) != n for v in baseline_ce.values()):
        raise ValueError("gate arms must have equal block counts")
    baseline_mean = [
        sum(baseline_ce[s][i] for s in baseline_ce) / len(baseline_ce)
        for i in range(n)
    ]
    deltas = [teacher_ce[i] - baseline_mean[i] for i in range(n)]
    mean, low, high = paired_bootstrap(deltas, rounds=rounds)
    per_seed = {}
    for seed, ce in baseline_ce.items():
        d = [teacher_ce[i] - ce[i] for i in range(n)]
        m, lo, hi = paired_bootstrap(d, rounds=rounds)
        per_seed[str(seed)] = {"mean": m, "ci95": [lo, hi]}
    return {
        "blocks": n,
        "teacher_minus_baseline_mean": {"mean": mean, "ci95": [low, high]},
        "per_seed_teacher_minus_baseline": per_seed,
        "passed": bool(mean < 0 and high < 0),
        "criterion": "mean < 0 and ci_high < 0",
    }


def final_metrics(baseline_ce: dict[int, list[float]],
                  distill_ce: dict[int, list[float]],
                  rounds: int = 2000) -> dict:
    """Primary test analysis: paired block delta per seed + pooled across seeds."""
    seeds = sorted(baseline_ce)
    if not seeds or seeds != sorted(distill_ce):
        raise ValueError("baseline and distill seeds must match")
    n = len(baseline_ce[seeds[0]])
    if any(len(v) != n for v in baseline_ce.values()) or \
       any(len(v) != n for v in distill_ce.values()):
        raise ValueError("all test arms must have equal block counts")

    per_seed = {}
    per_block_deltas_by_seed: dict[int, list[float]] = {}
    for seed in seeds:
        d = [distill_ce[seed][i] - baseline_ce[seed][i] for i in range(n)]
        per_block_deltas_by_seed[seed] = d
        m, lo, hi = paired_bootstrap(d, rounds=rounds)
        per_seed[str(seed)] = {
            "delta_ce_distill_minus_base": {"mean": m, "ci95": [lo, hi]},
            "ppl": {
                "distill": round(math.exp(sum(distill_ce[seed]) / n), 3),
                "baseline": round(math.exp(sum(baseline_ce[seed]) / n), 3),
            },
        }

    pooled_deltas = [
        sum(per_block_deltas_by_seed[s][i] for s in seeds) / len(seeds)
        for i in range(n)
    ]
    mean, low, high = paired_bootstrap(pooled_deltas, rounds=rounds)
    all_seeds_better = all(per_seed[str(s)]["delta_ce_distill_minus_base"]["mean"] < 0
                           for s in seeds)
    confirmed = bool(high < 0 and all_seeds_better)
    refuted = bool(low > 0)
    verdict = "confirmed" if confirmed else ("refuted" if refuted else "inconclusive")
    return {
        "blocks": n,
        "seeds": seeds,
        "mean_seed_delta_ce_minus_base": {"mean": mean, "ci95": [low, high]},
        "all_seeds_better": all_seeds_better,
        "confirmed_rule": "ci_high < 0 and all seed means < 0",
        "verdict": verdict,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# Evaluation / training
# ---------------------------------------------------------------------------
def eval_blocks(model, ids: torch.Tensor, seq_len: int = 128,
                batch_size: int = 32, device: torch.device | None = None) -> list[float]:
    """Mean CE for every complete 129-token window (stride = seq_len)."""
    device = device or next(model.parameters()).device
    model.eval()
    n_blocks = (len(ids) - 1) // seq_len
    out: list[float] = []
    with torch.no_grad():
        for start in range(0, n_blocks, batch_size):
            stop = min(start + batch_size, n_blocks)
            chunks = torch.stack([
                ids[i * seq_len:i * seq_len + seq_len + 1] for i in range(start, stop)
            ]).to(device)
            logits = model(chunks)["logits"][:, :-1, :]
            targets = chunks[:, 1:]
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1), reduction="none",
            ).reshape(stop - start, seq_len).mean(dim=1)
            out.extend(float(x) for x in losses.cpu())
    return out


def train_student(model, teacher, train_ids: torch.Tensor, *,
                  steps: int, batch_size: int, seq_len: int, lr: float,
                  alpha: float, temperature: float, seed: int,
                  device: torch.device, dev_ids: torch.Tensor | None = None,
                  dev_every: int = 200, eval_batch_size: int = 32) -> list[dict]:
    """Train one student arm for fixed steps; return dev CE curve."""
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    curve: list[dict] = []
    if alpha < 1.0:
        if teacher is None:
            raise ValueError("teacher is required when alpha < 1.0")
        teacher.eval()
    model.train()
    gen = batches(train_ids, steps, batch_size, seq_len, rng)
    for step, chunk in enumerate(gen, start=1):
        inputs = chunk.to(device)
        out = model(inputs, labels=inputs)
        ce = out["loss"]
        if alpha < 1.0:
            with torch.no_grad():
                t_logits = teacher(inputs)["logits"]
            kl = kd_loss(out["logits"][:, :-1], t_logits[:, :-1], temperature)
            loss = alpha * ce + (1.0 - alpha) * kl
        else:
            loss = ce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if dev_ids is not None and (step % dev_every == 0 or step == steps):
            dev_ce = eval_blocks(model, dev_ids, seq_len=seq_len,
                                 batch_size=eval_batch_size, device=device)
            mean_ce = sum(dev_ce) / len(dev_ce)
            curve.append({"step": step, "blocks": len(dev_ce),
                          "dev_ce": round(mean_ce, 6),
                          "dev_ppl": round(math.exp(mean_ce), 3)})
            model.train()
    return curve


def _load_teacher(checkpoint: Path, device: torch.device) -> tuple[GPT, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    teacher = GPT(GPTConfig(**payload["config"]))
    teacher.load_state_dict(payload["model"])
    teacher.to(device).eval()
    meta = {
        "params": sum(p.numel() for p in teacher.parameters()),
        "config": payload.get("config", {}),
        "checkpoint": checkpoint.name,
    }
    return teacher, meta


def _train_teacher(args, device_name: str, out_dir: Path) -> tuple[Path, dict]:
    teacher_dir = out_dir / "teacher"
    results_dir = out_dir / "teacher_results"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    step12 = Path(args.step12_dir)
    cmd = [
        sys.executable, str(step12 / "train_pretrain.py"),
        "--preset", "small",
        "--max-steps", str(args.teacher_steps),
        "--batch-size", str(args.teacher_batch_size),
        "--grad-accum", "1",
        "--seq-len", str(args.teacher_seq_len),
        "--lr", str(args.teacher_lr),
        "--device", device_name,
        "--seed", str(args.teacher_seed),
        "--checkpoint-dir", str(teacher_dir),
        "--results-dir", str(results_dir),
        "--val-every", str(args.teacher_val_every),
        "--sample-every", "600",
    ]
    print("[teacher]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(step12), check=True)
    ckpt = teacher_dir / "best.pt"
    if not ckpt.exists():
        ckpt = teacher_dir / "latest.pt"
    meta = {}
    pretrain_json = results_dir / "pretrain.json"
    if pretrain_json.exists():
        raw = json.loads(pretrain_json.read_text(encoding="utf-8"))
        meta = {k: raw.get(k) for k in ("total_steps", "best_val_loss", "config") if k in raw}
    return ckpt, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 distillation retest v2")
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--teacher", default=None,
                        help="existing teacher checkpoint (debug only; skips training)")
    parser.add_argument("--teacher-dir", default=None,
                        help="output dir for teacher checkpoint/results")
    parser.add_argument("--step12-dir", default=str(ROOT / "step12"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--dev-every", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--teacher-steps", type=int, default=1200)
    parser.add_argument("--teacher-batch-size", type=int, default=16)
    parser.add_argument("--teacher-seq-len", type=int, default=256)
    parser.add_argument("--teacher-lr", type=float, default=3e-4)
    parser.add_argument("--teacher-seed", type=int, default=42)
    parser.add_argument("--teacher-val-every", type=int, default=300)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        device_name = "cuda"
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    teacher_out = Path(args.teacher_dir) if args.teacher_dir else out_path.parent / "teacher"
    teacher_out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    train_ids = load_ids(tokenizer, Path(args.train))
    dev_ids = load_ids(tokenizer, Path(args.dev))
    print(f"[data] vocab={vocab} train_tokens={len(train_ids)} dev_tokens={len(dev_ids)}",
          flush=True)

    # Phase 1: baseline students (3 seeds), before training the teacher.
    baseline: dict[int, GPT] = {}
    baseline_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, None, train_ids, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=1.0, temperature=args.temperature, seed=seed,
            device=device, dev_ids=dev_ids, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        baseline[seed] = model
        baseline_curves[str(seed)] = curve
        print(f"[baseline seed={seed}] dev={curve[-1]['dev_ce']:.4f}", flush=True)

    # Phase 2: teacher training / loading.
    teacher_source = args.teacher or "trained"
    teacher_meta_extra = {}
    if args.teacher:
        teacher_ckpt = Path(args.teacher)
    else:
        teacher_ckpt, teacher_meta_extra = _train_teacher(args, device_name, teacher_out)
    teacher, teacher_meta = _load_teacher(teacher_ckpt, device)
    teacher_meta.update(teacher_meta_extra)
    teacher_meta["source"] = teacher_source

    # Phase 3: effective-teacher gate on dev (test is not read yet).
    baseline_dev_ce = {
        seed: eval_blocks(model, dev_ids, seq_len=args.seq_len,
                          batch_size=args.eval_batch_size, device=device)
        for seed, model in baseline.items()
    }
    teacher_dev_ce = eval_blocks(teacher, dev_ids, seq_len=args.seq_len,
                                 batch_size=args.eval_batch_size, device=device)
    gate = gate_metrics(teacher_dev_ce, baseline_dev_ce)
    print("[gate]", json.dumps(gate, ensure_ascii=False), flush=True)

    if not gate["passed"]:
        result = {
            "experiment": "E2-retest-v2",
            "verdict": "manipulation_failed",
            "gate": gate,
            "gate_passed": False,
            "reason": "teacher dev CE is not significantly below mean baseline dev CE",
            "seeds": args.seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "alpha": args.alpha,
            "temperature": args.temperature,
            "student_params": sum(p.numel() for p in baseline[args.seeds[0]].parameters()),
            "teacher": teacher_meta,
            "blocks": {"dev": len(teacher_dev_ce)},
            "dev_curves": baseline_curves,
            "ppl": {
                "teacher_dev": round(math.exp(sum(teacher_dev_ce) / len(teacher_dev_ce)), 3),
                "baseline_dev_mean": round(math.exp(
                    sum(sum(v) for v in baseline_dev_ce.values())
                    / sum(len(v) for v in baseline_dev_ce.values())), 3),
            },
            "seconds": round(time.perf_counter() - started, 1),
            "device": device_name,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        print(json.dumps({"verdict": result["verdict"], "gate": gate}, indent=2), flush=True)
        return

    # Gate passed: only now read test, train distilled students, and evaluate final H1.
    test_ids = load_ids(tokenizer, Path(args.test))
    print(f"[test] tokens={len(test_ids)} (unlocked after dev gate)", flush=True)
    distilled: dict[int, GPT] = {}
    distill_curves: dict[str, list[dict]] = {}
    for seed in args.seeds:
        model = build_student(vocab, seed).to(device)
        curve = train_student(
            model, teacher, train_ids, steps=args.steps,
            batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
            alpha=args.alpha, temperature=args.temperature, seed=seed,
            device=device, dev_ids=dev_ids, dev_every=args.dev_every,
            eval_batch_size=args.eval_batch_size,
        )
        distilled[seed] = model
        distill_curves[str(seed)] = curve
        print(f"[distill seed={seed}] dev={curve[-1]['dev_ce']:.4f}", flush=True)

    test_base_ce = {
        seed: eval_blocks(model, test_ids, seq_len=args.seq_len,
                          batch_size=args.eval_batch_size, device=device)
        for seed, model in baseline.items()
    }
    test_distill_ce = {
        seed: eval_blocks(model, test_ids, seq_len=args.seq_len,
                          batch_size=args.eval_batch_size, device=device)
        for seed, model in distilled.items()
    }
    teacher_test_ce = eval_blocks(
        teacher, test_ids, seq_len=args.seq_len,
        batch_size=args.eval_batch_size, device=device,
    )
    final = final_metrics(test_base_ce, test_distill_ce)

    result = {
        "experiment": "E2-retest-v2",
        "verdict": final["verdict"],
        "gate": gate,
        "gate_passed": True,
        "seeds": args.seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "student_params": sum(p.numel() for p in baseline[args.seeds[0]].parameters()),
        "teacher": teacher_meta,
        "blocks": {"dev": len(teacher_dev_ce), "test": final["blocks"]},
        "test": final,
        "ppl": {
            "teacher_dev": round(math.exp(sum(teacher_dev_ce) / len(teacher_dev_ce)), 3),
            "teacher_test": round(math.exp(sum(teacher_test_ce) / len(teacher_test_ce)), 3),
            "baseline_test_mean": round(math.exp(
                sum(sum(v) for v in test_base_ce.values())
                / sum(len(v) for v in test_base_ce.values())), 3),
            "distill_test_mean": round(math.exp(
                sum(sum(v) for v in test_distill_ce.values())
                / sum(len(v) for v in test_distill_ce.values())), 3),
        },
        "dev_curves": {"baseline": baseline_curves, "distill": distill_curves},
        "seconds": round(time.perf_counter() - started, 1),
        "device": device_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "verdict", "gate_passed", "blocks", "ppl", "test")}, indent=2,
        ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
