#!/usr/bin/env python3
"""Step 23: int8 PTQ for the Step 12 GPT checkpoint.

Step 15's `quantize_ptq.py` targets Step 13/14's `DecoderOnlyLM` (different keys
and module layout), so the capstone uses the same *utilities* on the Step 12
model instead of forcing an incompatible loader. This is the integration gap the
capstone is supposed to surface.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEP12 = ROOT / "step12"
STEP15 = ROOT / "step15"
sys.path.insert(0, str(STEP15))

from quant_utils import QuantLinear, model_size_mb  # noqa: E402


def load_step12(path: Path):
    if "step12_model" in sys.modules:
        module = sys.modules["step12_model"]
    else:
        spec = importlib.util.spec_from_file_location("step12_model", STEP12 / "model.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_model"] = module
        spec.loader.exec_module(module)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = module.GPT(module.GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), checkpoint["config"]


def load_tokenizer():
    if "step12_tokenizer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("step12_tokenizer", STEP12 / "tokenizer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_tokenizer"] = module
        spec.loader.exec_module(module)
    return sys.modules["step12_tokenizer"].BPETokenizer.load(STEP12 / "data" / "tokenizer.json")


def replace_linears(model: nn.Module) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, QuantLinear):
            continue
        if "lm_head" in name or "embed" in name:
            continue
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attribute, QuantLinear(module))
        replaced += 1
    return replaced


def perplexity(model: nn.Module, ids: list[int], seq_len: int, batches: int,
               batch_size: int = 1, seed: int = 0) -> float:
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    generator = torch.Generator().manual_seed(seed)
    total, count = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            index = torch.randint(0, len(chunks), (batch_size,), generator=generator)
            input_ids = torch.tensor([chunks[i] for i in index.tolist()])
            logits = model(input_ids)["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
            total += float(loss)
            count += 1
    return math.exp(total / max(1, count))


def main() -> None:
    parser = argparse.ArgumentParser(description="int8 PTQ for a Step 12 GPT checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-samples", type=int, default=20,
                        help="number of batches used for PPL")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model, config = load_step12(Path(args.checkpoint))
    tokenizer = load_tokenizer()
    val_ids = tokenizer.encode(
        (STEP12 / "data" / "val.txt").read_text(encoding="utf-8", errors="ignore"))

    started = time.perf_counter()
    ppl_fp32 = perplexity(model, val_ids, args.seq_len, args.eval_samples)
    t_fp32 = time.perf_counter() - started

    replaced = replace_linears(model)
    started = time.perf_counter()
    ppl_int8 = perplexity(model, val_ids, args.seq_len, args.eval_samples)
    t_int8 = time.perf_counter() - started

    sizes = model_size_mb(model)
    payload = {
        "method": "ptq_int8_per_channel",
        "checkpoint": str(args.checkpoint),
        "quantized_linears": replaced,
        "ppl_fp32": round(ppl_fp32, 4),
        "ppl_int8": round(ppl_int8, 4),
        "ppl_delta": round(ppl_int8 - ppl_fp32, 4),
        "storage_fp32_mb": round(sizes["fp32_mb"], 4),
        "storage_int8_mb": round(sizes["int8_mb"], 4),
        "compression_ratio": round(sizes["fp32_mb"] / max(sizes["int8_mb"], 1e-9), 4),
        "latency_fp32_s": round(t_fp32, 3),
        "latency_int8_s": round(t_int8, 3),
        "total_params": sizes["total_params"],
        "eval_samples": args.eval_samples,
        "seq_len": args.seq_len,
        "note": "PPL on Step 12 val, plain LM（非 completion-only）",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
