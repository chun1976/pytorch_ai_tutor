#!/usr/bin/env python3
"""Device parity: same weights, same batch, CPU vs GPU.

Answers one question: if a run moves from CPU to GPU, do the *numbers* change
because of the device, or because of the training run? This isolates the former.

    python experiments/parity.py --device cuda   # computes both sides

Outputs `parity.json`: per-dtype max/mean logit difference, loss difference and
top-1 agreement.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_model_module():
    spec = importlib.util.spec_from_file_location("step12_model", ROOT / "step12" / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["step12_model"] = module
    spec.loader.exec_module(module)
    return module


def build(seed: int = 0, vocab: int = 1024):
    module = load_model_module()
    torch.manual_seed(seed)
    cfg = module.GPTConfig(d_model=256, n_heads=8, n_layers=4, n_kv_heads=2,
                           vocab_size=vocab, max_seq_len=256)
    model = module.GPT(cfg).eval()
    tokens = torch.randint(0, vocab, (4, 128), generator=torch.Generator().manual_seed(1))
    targets = torch.randint(0, vocab, (4, 128), generator=torch.Generator().manual_seed(2))
    return model, tokens, targets


def run(model, tokens, targets, device: str, dtype: torch.dtype):
    m = model.to(device=device, dtype=dtype)
    t = tokens.to(device)
    y = targets.to(device)
    with torch.no_grad():
        out = m(t, labels=y)            # step12 GPT returns {"logits", "loss"}
    return out["logits"].float().cpu(), float(out["loss"].cpu())


def compare(reference, candidate) -> dict:
    max_abs = float((reference - candidate).abs().max())
    mean_abs = float((reference - candidate).abs().mean())
    agree = float((reference.argmax(-1) == candidate.argmax(-1)).float().mean())
    return {"max_abs_logit_diff": max_abs, "mean_abs_logit_diff": mean_abs,
            "top1_agreement": agree}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "experiments" / "parity.json"))
    args = parser.parse_args()

    model, tokens, targets = build()
    cpu_logits, cpu_loss = run(model, tokens, targets, "cpu", torch.float32)
    payload = {"cpu_loss": cpu_loss, "device": "cpu"}

    if torch.cuda.is_available():
        payload["device"] = torch.cuda.get_device_name(0)
        for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16),
                            ("fp16", torch.float16)):
            if dtype is torch.bfloat16 and torch.cuda.get_device_capability(0)[0] < 8:
                payload[name] = {"skipped": "no bf16 on this GPU"}
                continue
            try:
                gpu_logits, gpu_loss = run(model, tokens, targets, "cuda", dtype)
                stats = compare(cpu_logits, gpu_logits)
                stats["gpu_loss"] = gpu_loss
                stats["loss_diff"] = abs(gpu_loss - cpu_loss)
                payload[name] = stats
            except RuntimeError as exc:                     # e.g. fp16 instability
                payload[name] = {"error": str(exc)[:200]}
    else:
        payload["note"] = "no CUDA device; CPU reference only"

    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
