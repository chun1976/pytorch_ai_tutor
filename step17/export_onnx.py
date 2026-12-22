#!/usr/bin/env python3
"""Step 17 optional exercise: export the full-forward GPT to ONNX and verify it.

This exports only the full forward (no KV cache), which is enough to verify
graph-export equivalence with ONNX Runtime. A cache-aware export would need
past_key_values as explicit graph inputs/outputs; that is intentionally left
as an advanced exercise in step-17-inference.md.

Usage:
    cd step17 && python export_onnx.py --out results/gpt_full.onnx --seq-len 16
    cd step17 && python export_onnx.py --checkpoint ../step12/checkpoints/sft.pt \
        --out results/sft_full.onnx --seq-len 16

Optional dependencies (not needed for the rest of Step 17):
    pip install onnx onnxruntime
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kv_cache import merge_json, step12_model_module  # noqa: E402

DEFAULT_OUT = HERE / "results" / "gpt_full.onnx"
DEFAULT_JSON = HERE / "results" / "infer.json"


class LogitsOnly(nn.Module):
    """Wrap GPT so ONNX has one tensor input and one tensor output."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)["logits"]


def build_tiny_model(seed: int = 0):
    """Deterministic tiny GPT so the ONNX exercise needs no checkpoint."""
    model_mod = step12_model_module()
    torch.manual_seed(seed)
    config = model_mod.GPTConfig(
        d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
        vocab_size=64, max_seq_len=64, ffn_hidden=128, dropout=0.0,
    )
    model = model_mod.GPT(config).eval()
    meta = {"source": "tiny-random-init", "trained": False, "seed": seed,
            "config": asdict(config)}
    return model, meta


def load_model(checkpoint: str | None):
    if not checkpoint:
        return build_tiny_model()
    model_mod = step12_model_module()
    path = Path(checkpoint)
    if not path.is_absolute() and not path.exists():
        path = HERE.parent / "step12" / "checkpoints" / checkpoint
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = model_mod.GPTConfig(**payload["config"])
    model = model_mod.GPT(config)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    meta = {"source": str(path), "trained": True,
            "step": payload.get("step"), "val_loss": payload.get("val_loss"),
            "config": dict(payload["config"])}
    return model, meta


def export_full_forward(
    model: nn.Module,
    output_path: Path,
    *,
    seq_len: int = 16,
    batch_size: int = 1,
    opset: int = 17,
    seed: int = 0,
) -> dict:
    """Export the full forward and return export metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len),
                        generator=generator, dtype=torch.long)
    wrapper = LogitsOnly(model).eval()
    try:
        torch.onnx.export(
            wrapper,
            (ids,),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
            dynamo=False,
        )
    except Exception as exc:  # optional dependency or unsupported ops
        return {"ok": False, "path": str(output_path),
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "pip install onnx onnxruntime"},
    return {"ok": True, "path": str(output_path), "bytes": output_path.stat().st_size}


def verify_with_onnxruntime(
    model: nn.Module,
    onnx_path: Path,
    *,
    seq_len: int = 16,
    batch_size: int = 1,
    seed: int = 0,
    atol: float = 1e-4,
) -> dict:
    """Compare PyTorch full-forward logits with ONNX Runtime CPU logits."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"available": False, "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "pip install onnxruntime"}
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len),
                        generator=generator, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        torch_logits = model(ids)["logits"].cpu().numpy()
    try:
        session = ort.InferenceSession(str(onnx_path),
                                       providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ort_logits = session.run(None, {input_name: ids.numpy()})[0]
    except Exception as exc:
        return {"available": True, "passed": False,
                "error": f"{type(exc).__name__}: {exc}"}
    max_abs_diff = float(np.max(np.abs(ort_logits - torch_logits)))
    return {
        "available": True,
        "passed": bool(max_abs_diff < atol),
        "max_abs_diff": max_abs_diff,
        "atol": atol,
        "input_shape": list(ids.shape),
        "output_shape": list(ort_logits.shape),
        "providers": ["CPUExecutionProvider"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 17 ONNX export exercise (full forward)")
    parser.add_argument("--checkpoint", default=None,
                        help="optional step12 checkpoint; default = tiny random GPT")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output .onnx path")
    parser.add_argument("--out-json", default=str(DEFAULT_JSON),
                        help="where to merge JSON results")
    parser.add_argument("--section", default="onnx")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model, meta = load_model(args.checkpoint)
    out_path = Path(args.out)
    export = export_full_forward(
        model, out_path, seq_len=args.seq_len, batch_size=args.batch_size,
        opset=args.opset, seed=args.seed,
    )
    verify = {"available": False, "passed": False, "error": "export failed"}
    if export["ok"]:
        verify = verify_with_onnxruntime(
            model, out_path, seq_len=args.seq_len, batch_size=args.batch_size,
            seed=args.seed, atol=args.atol,
        )
    payload = {
        "model": meta,
        "export": export,
        "verify": verify,
        "note": "full forward only (no KV cache); dynamic batch/seq axes; "
                "TensorRT exercise requires NVIDIA GPU and is documented in "
                "step-17-inference.md",
    }
    merge_json(args.out_json, args.section, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"model: {meta['source']} (trained={meta['trained']})")
        print(f"export: ok={export['ok']} path={export.get('path')} "
              f"bytes={export.get('bytes')} error={export.get('error')}")
        print(f"verify: passed={verify.get('passed')} "
              f"max|Δlogits|={verify.get('max_abs_diff')} "
              f"error={verify.get('error')}")
        print(f"results → {args.out_json} [{args.section}]")
    return 0 if export["ok"] and verify.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
