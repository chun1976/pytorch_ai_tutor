#!/usr/bin/env python3
"""P0-followup: Replay intermediate-checkpoint Test Pareto audit.

Protocol: docs/research/p0-intermediate-checkpoint-preregistration.md (FROZEN 2026-12-25).
Retrains only the replay_kd arm for #21b/#21c/#21d configs, saves intermediate
checkpoints (200/400/600/800/1000), evaluates test per-block CE for every
checkpoint, and computes H_P0a (strict dominance) / H_P0b (dual threshold).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill  # noqa: E402
from distill import BPETokenizer, build_student, kd_loss, load_ids  # noqa: E402
from domain_distill import _load_teacher  # noqa: E402
from e2_retest_v2 import eval_blocks, final_metrics, gate_metrics  # noqa: E402

ROOT = HERE.parent
DEFAULT_STEPS = (200, 400, 600, 800, 1000)
CONFIGS = {
    "uniform20": {
        "experiment": "#21b",
        "replay_every": 5,
        "replay_start": 0,
        "teacher_sha": "d9cd371cabe7776b7817c56253f1f5474db255f18d59b69e0a41e3cdab5bea98",
        "baseline_file": "domain_replay_blocks.npz",
        "baseline_sha": "a17e4299b485018d37dc1160a9ac85dfb1c544fba651a7fee40cf05eaa98e855",
    },
    "uniform10": {
        "experiment": "#21c",
        "replay_every": 10,
        "replay_start": 0,
        "teacher_sha": "6e2d64e65aa8a102b0d1b66166876d7e575713fb722cbf8f285376d60defa9b7",
        "baseline_file": "domain_replay_10_blocks.npz",
        "baseline_sha": "395351c2d947e9b00fee0880a6ff37822e1f71efe94aa9c6523f48f68f27356d",
    },
    "late10": {
        "experiment": "#21d",
        "replay_every": 5,
        "replay_start": 500,
        "teacher_sha": "d4c72a27b36c30370df3e419692c29b098d09dcea7c34f6d2a21f1811041aee1",
        "baseline_file": "domain_replay_late_blocks.npz",
        "baseline_sha": "d78f7b560a4a61dbd83d1e2013be70934d446c2ba4488c6c56e5bb971c2097b7",
    },
}
CONFIG_KEYS = tuple(CONFIGS)
EXPECTED_DATA_SHA = {
    "domain/train.txt": "98d1bdce460bd645f4b548156e3cf648cf095caa80c0d09edfdebf289b8eb16c",
    "domain/dev.txt": "fde7a5022187a083b2955765d3ad8d1b8f3677072aa72fd6ef173580cb23c070",
    "domain/test.txt": "2b6ddc44d632366e20bf867f99aea2be3735a1922c8d1b76786fd42b567489df",
    "general/train.txt": "25bc9abcb8c765e599efd0e82bc77d5296fc2d0ad2f7fdbe7a18adc99002b71f",
    "general/dev.txt": "96bdc533065bd5fc653f0beaf89d827599babbc47df2b08bd261ef8efd9e5f2a",
    "general/test.txt": "4e9abad4f4879eec5dcc87eb9c776672305a470e103fc903c5f6c60cc3af9320",
    "tokenizer.json": "9d58f0e00a308e61769a216ff572baae17f4c6fe45e058d539ba2e92e36193d5",
    "shared_train.txt": "81ef9f63cae8cf4b2509bbdf84b14cc22e9576adbcec38afb68dee3f5eb2d1ab",
}
REPRO_TOL = 1e-3


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_data_sha256(paths: dict[str, Path | None]) -> dict[str, str | None]:
    keys = (
        "domain/train.txt", "domain/dev.txt", "domain/test.txt",
        "general/train.txt", "general/dev.txt", "general/test.txt",
        "tokenizer.json", "shared_train.txt",
    )
    return {k: (file_sha256(paths[k]) if paths.get(k) is not None else None) for k in keys}


def is_replay_step(step: int, config: str) -> bool:
    cfg = CONFIGS[config]
    if step <= cfg["replay_start"]:
        return False
    return step % cfg["replay_every"] == 0


def schedule_counts(steps: int, config: str) -> dict:
    general = sum(1 for s in range(1, steps + 1) if is_replay_step(s, config))
    cfg = CONFIGS[config]
    return {
        "domain_batches": steps - general,
        "general_batches": general,
        "replay_every": cfg["replay_every"],
        "replay_start_step": cfg["replay_start"],
    }


def mean_ce(ce_by_seed: dict[int, list[float]]) -> float:
    vals = [x for seed in sorted(ce_by_seed) for x in ce_by_seed[seed]]
    if not vals:
        raise ValueError("empty CE blocks")
    return sum(vals) / len(vals)


def _sample_batch(data: torch.Tensor, rng: random.Random, batch: int, seq: int):
    starts = [rng.randrange(0, max(1, len(data) - seq - 1)) for _ in range(batch)]
    return torch.stack([data[s:s + seq + 1] for s in starts])


def _save_student_checkpoint(model, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    return {"file": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size}


def _load_student_checkpoint(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = distill.GPT(distill.GPTConfig(**payload["config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def train_replay_p0(model, teacher, domain_train_ids: torch.Tensor,
                    general_train_ids: torch.Tensor, *, config: str,
                    steps: int, checkpoint_steps: list[int],
                    batch_size: int, seq_len: int, lr: float,
                    alpha: float, temperature: float, seed: int,
                    device: torch.device,
                    domain_dev_ids: torch.Tensor,
                    general_dev_ids: torch.Tensor,
                    eval_batch_size: int = 32,
                    checkpoint_root: Path | None = None) -> tuple[list[dict], dict[int, dict]]:
    """Train one replay_kd student with frozen schedule, saving checkpoints/dev curves."""
    ckpt_steps = sorted(set(int(x) for x in checkpoint_steps))
    if not ckpt_steps or ckpt_steps[-1] != steps:
        raise ValueError("checkpoint_steps must end at steps")
    domain_rng = random.Random(seed)
    general_rng = random.Random(seed + 10000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    teacher.eval()
    model.train()
    curve: list[dict] = []
    saved: dict[int, dict] = {}
    ckpt_set = set(ckpt_steps)
    for step in range(1, steps + 1):
        if is_replay_step(step, config):
            chunk = _sample_batch(general_train_ids, general_rng, batch_size, seq_len)
            inputs = chunk.to(device)
            out = model(inputs, labels=inputs)
            loss = out["loss"]
        else:
            chunk = _sample_batch(domain_train_ids, domain_rng, batch_size, seq_len)
            inputs = chunk.to(device)
            out = model(inputs, labels=inputs)
            with torch.no_grad():
                t_logits = teacher(inputs)["logits"]
            kl = kd_loss(out["logits"][:, :-1], t_logits[:, :-1], temperature)
            loss = alpha * out["loss"] + (1.0 - alpha) * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in ckpt_set:
            model.eval()
            d_ce = eval_blocks(model, domain_dev_ids, seq_len=seq_len,
                               batch_size=eval_batch_size, device=device)
            g_ce = eval_blocks(model, general_dev_ids, seq_len=seq_len,
                               batch_size=eval_batch_size, device=device)
            d_mean = sum(d_ce) / len(d_ce)
            g_mean = sum(g_ce) / len(g_ce)
            curve.append({
                "step": step,
                "domain_dev": {"blocks": len(d_ce), "ce": round(d_mean, 6),
                               "ppl": round(math.exp(d_mean), 3)},
                "general_dev": {"blocks": len(g_ce), "ce": round(g_mean, 6),
                                "ppl": round(math.exp(g_mean), 3)},
            })
            if checkpoint_root is not None:
                path = checkpoint_root / config / f"seed{seed}" / f"step{step}.pt"
                info = _save_student_checkpoint(model, path)
                info["path"] = str(path.relative_to(checkpoint_root))
                saved[step] = info
            model.train()
    return curve, saved


def _load_baseline_file(path: Path, seeds: list[int]):
    z = np.load(path, allow_pickle=False)
    def arr(key: str) -> dict[int, list[float]]:
        return {s: [float(x) for x in z[key.format(seed=s)]] for s in seeds}
    baselines = {
        "domain_base": {
            "domain_test": arr("test/domain_base/seed{seed}/domain_test"),
            "general_test": arr("test/domain_base/seed{seed}/general_test"),
        },
        "domain_kd": {
            "domain_test": arr("test/domain_kd/seed{seed}/domain_test"),
            "general_test": arr("test/domain_kd/seed{seed}/general_test"),
        },
        "general_base": {
            "domain_test": arr("test/general_base/seed{seed}/domain_test"),
            "general_test": arr("test/general_base/seed{seed}/general_test"),
        },
    }
    archived_replay = {
        "domain_test": arr("test/replay_kd/seed{seed}/domain_test"),
        "general_test": arr("test/replay_kd/seed{seed}/general_test"),
    }
    teacher_dev = [float(x) for x in z["gate/teacher/domain_dev"]]
    base_dev = arr("gate/domain_base/seed{seed}/domain_dev")
    gate = gate_metrics(teacher_dev, base_dev)
    return baselines, archived_replay, gate


def summarize_p0(p0_blocks, baselines, archived_final, gates, reproduction,
                 *, steps: list[int], rounds: int = 2000) -> dict:
    """Pure P0-followup analysis for all configs/checkpoints."""
    step_keys = sorted(int(s) for s in steps)
    if 1000 not in step_keys:
        raise ValueError("steps must include final 1000")
    final_step = 1000
    configs_out = {}
    any_dominance = []
    any_dual = []
    any_one_axis = []
    for config in CONFIG_KEYS:
        base = baselines[config]
        base_d = base["domain_base"]["domain_test"]
        kd_d = base["domain_kd"]["domain_test"]
        kd_g = base["domain_kd"]["general_test"]
        gen_g = base["general_base"]["general_test"]
        means_base = {
            "domain_base_domain_test": mean_ce(base_d),
            "domain_kd_domain_test": mean_ce(kd_d),
            "domain_kd_general_test": mean_ce(kd_g),
            "general_base_general_test": mean_ce(gen_g),
        }
        gap_domain = mean_ce(kd_g) - mean_ce(gen_g)
        delta_h1 = mean_ce(kd_d) - mean_ce(base_d)

        def step_metrics(step: int) -> dict:
            d = p0_blocks[config][step]["domain_test"]
            g = p0_blocks[config][step]["general_test"]
            gap_replay = mean_ce(g) - mean_ce(gen_g)
            gap_reduction = round(1.0 - gap_replay / gap_domain, 6) if gap_domain > 0 else None
            benefit_delta = final_metrics(kd_g, g, rounds=rounds)
            b_ci = benefit_delta["mean_seed_delta_ce_minus_base"]["ci95"]
            benefit_passed = bool(
                b_ci[1] < 0 and benefit_delta["all_seeds_better"]
                and gap_domain > 0 and gap_replay <= 0.5 * gap_domain
            )
            retention_delta = final_metrics(base_d, d, rounds=rounds)
            r_ci = retention_delta["mean_seed_delta_ce_minus_base"]["ci95"]
            delta_replay_vs_base = mean_ce(d) - mean_ce(base_d)
            retention_passed = bool(
                r_ci[1] < 0 and retention_delta["all_seeds_better"]
                and delta_h1 < 0 and delta_replay_vs_base <= 0.8 * delta_h1
            )
            return {
                "benefit": {
                    "passed": benefit_passed,
                    "delta": benefit_delta["mean_seed_delta_ce_minus_base"],
                    "per_seed": benefit_delta["per_seed"],
                    "all_seeds_better": benefit_delta["all_seeds_better"],
                    "gap_domain": round(gap_domain, 6),
                    "gap_replay": round(gap_replay, 6),
                    "gap_reduction": gap_reduction,
                },
                "retention": {
                    "passed": retention_passed,
                    "delta": retention_delta["mean_seed_delta_ce_minus_base"],
                    "per_seed": retention_delta["per_seed"],
                    "all_seeds_better": retention_delta["all_seeds_better"],
                    "delta_replay_vs_base": round(delta_replay_vs_base, 6),
                    "delta_h1_control": round(delta_h1, 6),
                },
                "mean_ce": {
                    "domain_test": round(mean_ce(d), 6),
                    "general_test": round(mean_ce(g), 6),
                },
                "ppl": {
                    "domain_test": round(math.exp(mean_ce(d)), 3),
                    "general_test": round(math.exp(mean_ce(g)), 3),
                },
            }

        metrics_by_step = {str(s): step_metrics(s) for s in step_keys}
        final_metrics_s = metrics_by_step[str(final_step)]
        final_blocks = p0_blocks[config][final_step]
        dom_steps = []
        dual_steps = []
        one_steps = []
        for s in step_keys:
            if s == final_step:
                continue
            # H_P0a: intermediate lower CE than final on both splits.
            dom_ok = True
            axis = []
            for split in ("domain_test", "general_test"):
                fm = final_metrics(final_blocks[split], p0_blocks[config][s][split],
                                   rounds=rounds)
                ci = fm["mean_seed_delta_ce_minus_base"]["ci95"]
                ok = bool(ci[1] < 0 and fm["all_seeds_better"])
                dom_ok = dom_ok and ok
                axis.append(ok)
            if dom_ok:
                dom_steps.append(s)
            # H_P0b: intermediate passes both thresholds while final does not.
            m_s = metrics_by_step[str(s)]
            final_both = bool(final_metrics_s["benefit"]["passed"]
                              and final_metrics_s["retention"]["passed"])
            if (m_s["benefit"]["passed"] and m_s["retention"]["passed"]
                    and not final_both):
                dual_steps.append(s)
            if any(axis):
                one_steps.append(s)
        configs_out[config] = {
            "baseline_means": {k: round(v, 6) for k, v in means_base.items()},
            "metrics_by_step": metrics_by_step,
            "h_p0a_steps": dom_steps,
            "h_p0b_steps": dual_steps,
            "one_axis_steps": one_steps,
            "dominates_final": bool(dom_steps),
            "dual_threshold_at_intermediate": bool(dual_steps),
        }
        any_dominance += [(config, s) for s in dom_steps]
        any_dual += [(config, s) for s in dual_steps]
        any_one_axis += [(config, s) for s in one_steps]

    gates_passed = all(bool(gates.get(c, {}).get("passed")) for c in CONFIG_KEYS)
    repro_passed = bool(reproduction.get("passed"))
    h_p0a = bool(any_dominance)
    h_p0b = bool(any_dual)
    if not gates_passed:
        verdict = "manipulation_failed"
    elif not repro_passed:
        verdict = "reproduction_failed"
    elif h_p0a or h_p0b:
        verdict = "confirmed"
    elif any_one_axis:
        verdict = "partial"
    else:
        verdict = "not_confirmed"
    return {
        "verdict": verdict,
        "hypotheses": {"H_P0a": h_p0a, "H_P0b": h_p0b},
        "verdict_flags": {
            "dominance": h_p0a,
            "dual_threshold": h_p0b,
            "one_axis_partial": bool(any_one_axis),
            "gate_passed_all": gates_passed,
            "reproduction_passed": repro_passed,
        },
        "dominance_evidence": [{"config": c, "step": s} for c, s in any_dominance],
        "dual_threshold_evidence": [{"config": c, "step": s} for c, s in any_dual],
        "one_axis_evidence": [{"config": c, "step": s} for c, s in any_one_axis],
        "configs": configs_out,
        "reproduction": reproduction,
    }


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-followup replay intermediate checkpoints")
    parser.add_argument("--domain-train", required=True)
    parser.add_argument("--domain-dev", required=True)
    parser.add_argument("--domain-test", required=True)
    parser.add_argument("--general-train", required=True)
    parser.add_argument("--general-dev", required=True)
    parser.add_argument("--general-test", required=True)
    parser.add_argument("--shared-train", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--teacher-uniform20", required=True)
    parser.add_argument("--teacher-uniform10", required=True)
    parser.add_argument("--teacher-late10", required=True)
    parser.add_argument("--baseline-dir", default=str(HERE / "results"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=list(DEFAULT_STEPS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks-out", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device, device_name = torch.device("cuda"), "cuda"
    else:
        device, device_name = torch.device("cpu"), "cpu"
    out_path = Path(args.out)
    blocks_out = Path(args.blocks_out) if args.blocks_out else \
        out_path.with_name("p0_intermediate_blocks.npz")
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else \
        out_path.parent / "p0_intermediate_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    steps = sorted(set(int(x) for x in args.checkpoint_steps))
    if args.steps not in steps:
        raise SystemExit("--steps must be included in --checkpoint-steps")

    tokenizer = BPETokenizer.load(args.tokenizer)
    vocab = len(tokenizer)
    d_train = load_ids(tokenizer, Path(args.domain_train))
    d_dev = load_ids(tokenizer, Path(args.domain_dev))
    g_train = load_ids(tokenizer, Path(args.general_train))
    g_dev = load_ids(tokenizer, Path(args.general_dev))
    data_sha = compute_data_sha256({
        "domain/train.txt": Path(args.domain_train),
        "domain/dev.txt": Path(args.domain_dev),
        "domain/test.txt": Path(args.domain_test),
        "general/train.txt": Path(args.general_train),
        "general/dev.txt": Path(args.general_dev),
        "general/test.txt": Path(args.general_test),
        "tokenizer.json": Path(args.tokenizer),
        "shared_train.txt": Path(args.shared_train),
    })
    data_ok = all(data_sha.get(k) == v for k, v in EXPECTED_DATA_SHA.items())

    teacher_paths = {
        "uniform20": Path(args.teacher_uniform20),
        "uniform10": Path(args.teacher_uniform10),
        "late10": Path(args.teacher_late10),
    }
    teacher_meta = {}
    teacher_ok = True
    for cfg, p in teacher_paths.items():
        if not p.exists():
            teacher_ok = False
            teacher_meta[cfg] = {"file": p.name, "sha256": None, "error": "missing"}
            continue
        sha = file_sha256(p)
        teacher_meta[cfg] = {"file": p.name, "sha256": sha, "bytes": p.stat().st_size}
        if sha != CONFIGS[cfg]["teacher_sha"]:
            teacher_ok = False

    baseline_paths = {
        cfg: Path(args.baseline_dir) / CONFIGS[cfg]["baseline_file"] for cfg in CONFIG_KEYS
    }
    baseline_sha = {}
    baseline_ok = True
    for cfg, p in baseline_paths.items():
        if not p.exists():
            baseline_ok = False
            baseline_sha[cfg] = None
            continue
        sha = file_sha256(p)
        baseline_sha[cfg] = sha
        if sha != CONFIGS[cfg]["baseline_sha"]:
            baseline_ok = False

    def fail_json(verdict: str, reason: str, extra: dict | None = None) -> None:
        payload = {
            "experiment": "P0-followup-intermediate-checkpoints",
            "verdict": verdict,
            "reason": reason,
            "data_sha256": data_sha,
            "teachers": teacher_meta,
            "baseline_sha256": baseline_sha,
            "seeds": args.seeds,
            "steps": steps,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if extra:
            payload.update(extra)
        _save_json(out_path, payload)
        print(json.dumps({"verdict": verdict, "reason": reason}, ensure_ascii=False), flush=True)

    if not data_ok:
        fail_json("integrity_failed", "data SHA mismatch vs frozen 8-file contract")
        return
    if not teacher_ok:
        fail_json("integrity_failed", "teacher SHA mismatch/missing vs frozen contract")
        return
    if not baseline_ok:
        fail_json("integrity_failed", "baseline blocks SHA mismatch/missing")
        return

    baselines = {}
    archived_final = {}
    gates = {}
    for cfg in CONFIG_KEYS:
        b, a, g = _load_baseline_file(baseline_paths[cfg], args.seeds)
        baselines[cfg] = b
        archived_final[cfg] = a
        gates[cfg] = g
    if not all(gates[c].get("passed") for c in CONFIG_KEYS):
        fail_json("manipulation_failed", "archived teacher gate failed", {"gates": gates})
        return

    dev_curves = {}
    checkpoints = {}
    for cfg in CONFIG_KEYS:
        teacher, _ = _load_teacher(teacher_paths[cfg], device)
        dev_curves[cfg] = {}
        checkpoints[cfg] = {}
        for seed in args.seeds:
            model = build_student(vocab, seed).to(device)
            curve, saved = train_replay_p0(
                model, teacher, d_train, g_train, config=cfg,
                steps=args.steps, checkpoint_steps=steps,
                batch_size=args.batch_size, seq_len=args.seq_len,
                lr=args.lr, alpha=args.alpha, temperature=args.temperature,
                seed=seed, device=device, domain_dev_ids=d_dev,
                general_dev_ids=g_dev, eval_batch_size=args.eval_batch_size,
                checkpoint_root=ckpt_dir,
            )
            dev_curves[cfg][str(seed)] = curve
            checkpoints[cfg][str(seed)] = {str(k): v for k, v in saved.items()}
            print(f"[{cfg} seed={seed}] dev_end domain/general="
                  f"{curve[-1]['domain_dev']['ce']:.4f}/{curve[-1]['general_dev']['ce']:.4f}",
                  flush=True)

    # Test evaluation only after all training/checkpoint saving completed.
    d_test = load_ids(tokenizer, Path(args.domain_test))
    g_test = load_ids(tokenizer, Path(args.general_test))
    p0_blocks = {}
    blocks_arrays = {}
    for cfg in CONFIG_KEYS:
        p0_blocks[cfg] = {}
        for seed in args.seeds:
            p0_blocks[cfg][seed] = {}
            for s in steps:
                ckpt_rel = checkpoints[cfg][str(seed)][str(s)]["path"]
                model = _load_student_checkpoint(ckpt_dir / ckpt_rel, device)
                d_ce = eval_blocks(model, d_test, seq_len=args.seq_len,
                                   batch_size=args.eval_batch_size, device=device)
                g_ce = eval_blocks(model, g_test, seq_len=args.seq_len,
                                   batch_size=args.eval_batch_size, device=device)
                p0_blocks[cfg][seed][s] = {"domain_test": d_ce, "general_test": g_ce}
                blocks_arrays[f"test/{cfg}/seed{seed}/step{s}/domain_test"] = d_ce
                blocks_arrays[f"test/{cfg}/seed{seed}/step{s}/general_test"] = g_ce

    # Reproduction check: new final step1000 vs archived replay_kd final blocks.
    repro = {"threshold": REPRO_TOL, "details": {}}
    max_diff = 0.0
    max_mean_delta = 0.0
    for cfg in CONFIG_KEYS:
        repro["details"][cfg] = {}
        for seed in args.seeds:
            repro["details"][cfg][str(seed)] = {}
            for split in ("domain_test", "general_test"):
                new = p0_blocks[cfg][seed][1000][split]
                old = archived_final[cfg][split][seed]
                mx = max((abs(a - b) for a, b in zip(new, old)), default=0.0)
                md = abs((sum(new) / len(new)) - (sum(old) / len(old))) if new else 0.0
                max_diff = max(max_diff, mx)
                max_mean_delta = max(max_mean_delta, md)
                repro["details"][cfg][str(seed)][split] = {
                    "max_abs_diff": mx, "abs_mean_ce_delta": md}
    repro["max_abs_diff"] = max_diff
    repro["max_mean_ce_delta"] = max_mean_delta
    repro["passed"] = bool(max_diff <= REPRO_TOL and max_mean_delta <= REPRO_TOL)

    p0_for_summary = {
        cfg: {
            s: {
                "domain_test": {seed: p0_blocks[cfg][seed][s]["domain_test"]
                                for seed in args.seeds},
                "general_test": {seed: p0_blocks[cfg][seed][s]["general_test"]
                                 for seed in args.seeds},
            }
            for s in steps
        }
        for cfg in CONFIG_KEYS
    }
    summary = summarize_p0(p0_for_summary, baselines, archived_final, gates, repro,
                           steps=steps)
    blocks_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(blocks_out, **{k: np.asarray(v, dtype=np.float64)
                                       for k, v in blocks_arrays.items()})
    blocks_info = {"file": blocks_out.name, "sha256": file_sha256(blocks_out),
                   "bytes": blocks_out.stat().st_size, "arrays": len(blocks_arrays)}
    result = {
        "experiment": "P0-followup-intermediate-checkpoints",
        "verdict": summary["verdict"],
        "hypotheses": summary["hypotheses"],
        "verdict_flags": summary["verdict_flags"],
        "dominance_evidence": summary["dominance_evidence"],
        "dual_threshold_evidence": summary["dual_threshold_evidence"],
        "one_axis_evidence": summary["one_axis_evidence"],
        "configs": summary["configs"],
        "reproduction": summary["reproduction"],
        "gates": gates,
        "gate_passed_all": summary["verdict_flags"]["gate_passed_all"],
        "seeds": args.seeds,
        "steps": steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "data_sha256": data_sha,
        "data_match": {"all_match": data_ok},
        "teachers": teacher_meta,
        "baseline_sha256": baseline_sha,
        "blocks": {"domain_test": 3121, "general_test": 3136},
        "blocks_file": blocks_info,
        "checkpoints": checkpoints,
        "dev_curves": dev_curves,
        "seconds": round(time.perf_counter() - started, 1),
        "device": device_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_json(out_path, result)
    print(json.dumps({
        "verdict": result["verdict"],
        "hypotheses": result["hypotheses"],
        "reproduction": {k: result["reproduction"][k] for k in
                         ("passed", "max_abs_diff", "max_mean_ce_delta", "threshold")},
        "seconds": result["seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
