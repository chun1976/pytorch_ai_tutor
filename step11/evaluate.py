#!/usr/bin/env python3
"""Step 11 — 评估脚本：perplexity + LoRA/全参对比 + 生成样例。

用法：
    # 评估单个 checkpoint
    python evaluate.py --checkpoint checkpoints/latest.pt

    # 对比 LoRA 与全参微调
    python evaluate.py \
        --checkpoint checkpoints/latest.pt \
        --baseline-checkpoint checkpoints/full.pt \
        --out results/eval.json

设计说明：
- 与 sft_lora.py 使用同一套 tokenizer 构建流程，保证词表一致
- 评估集取数据集最后 ``--eval-ratio`` 的样本（与训练集不重叠）
- loss 使用 ignore_index=0（pad），与 Trainer._compute_loss 对齐
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

_STEP_DIR = Path(__file__).parent
if str(_STEP_DIR) not in sys.path:
    sys.path.insert(0, str(_STEP_DIR))

from model import DecoderOnlyLM, DecoderOnlyLMConfig  # noqa: E402
from sft_lora import (  # noqa: E402
    InstructionSample,
    SimpleTokenizer,
    InstructionDataset,
    TrainConfig,
)

PROJECT_ROOT = Path(__file__).parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "latest.pt"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "alpaca_style.jsonl"


# ============================================================
# 1. 构建 tokenizer 与数据集
# ============================================================
def build_tokenizer(dataset_path: Path) -> SimpleTokenizer:
    """按 sft_lora.py main() 的顺序重建 tokenizer，保证词表一致。"""
    texts: list[str] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample = InstructionSample(
                instruction=data.get("instruction", ""),
                input=data.get("input", ""),
                output=data.get("output", ""),
            )
            if sample.instruction or sample.output:
                # 必须用模板后的全文训练 tokenizer，
                # 否则 "指令：" 等模板 token 会变成 <unk>
                texts.append(sample.full_text)

    tokenizer = SimpleTokenizer()
    tokenizer.train_char_level(texts)
    return tokenizer


def build_dataset(
    dataset_path: Path,
    tokenizer: SimpleTokenizer,
    max_seq_len: int,
    eval_ratio: float,
    seed: int = 42,
) -> tuple[InstructionDataset, Subset]:
    """返回完整数据集与确定性划分出的评估子集（最后 eval_ratio 部分）。"""
    dataset = InstructionDataset(dataset_path, tokenizer, max_seq_len=max_seq_len)
    n = len(dataset)
    if n == 0:
        raise ValueError("数据集中没有有效样本")

    n_eval = max(1, int(n * eval_ratio))
    # 固定取末尾样本；可用 seed 打乱，但默认保持确定性
    if seed != 42:
        g = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n, generator=g).tolist()
    else:
        indices = list(range(n))
    eval_indices = indices[-n_eval:]
    return dataset, Subset(dataset, eval_indices)


# ============================================================
# 2. 加载 checkpoint
# ============================================================
def infer_max_seq_len(state_dict: dict[str, torch.Tensor], default: int = 256) -> int:
    for key, value in state_dict.items():
        if key.endswith("rope_cos"):
            return int(value.shape[2])
    return default


def load_checkpoint_model(
    checkpoint_path: Path,
    device: str = "cpu",
) -> tuple[DecoderOnlyLM, dict[str, Any]]:
    """从 checkpoint 构建模型并加载权重。"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    model_cfg = checkpoint.get("model_config", {})
    train_cfg = checkpoint.get("config", {})

    cfg = DecoderOnlyLMConfig(
        d_model=model_cfg.get("d_model", train_cfg.get("d_model", 256)),
        n_heads=model_cfg.get("n_heads", train_cfg.get("n_heads", 8)),
        n_layers=model_cfg.get("n_layers", train_cfg.get("n_layers", 4)),
        vocab_size=model_cfg.get("vocab_size", train_cfg.get("vocab_size", 1024)),
        max_seq_len=train_cfg.get("max_seq_len", infer_max_seq_len(state_dict)),
        lora_rank=model_cfg.get("lora_rank", train_cfg.get("lora_rank", 4)),
        lora_alpha=model_cfg.get("lora_alpha", train_cfg.get("lora_alpha", 8.0)),
        lora_dropout=0.0,
        dropout=0.0,
        apply_lora=model_cfg.get("apply_lora", train_cfg.get("apply_lora", True)),
    )
    model = DecoderOnlyLM(cfg).to(device)
    model.load_state_dict(state_dict)
    # 与 Trainer 一致：LoRA 模式只保留 lora_A/B 可训练
    model.freeze_non_lora()
    model.eval()
    return model, checkpoint


# ============================================================
# 3. 评估指标
# ============================================================
@torch.no_grad()
def evaluate_loss(
    model: DecoderOnlyLM,
    loader: DataLoader,
    device: str,
) -> tuple[float, float, int]:
    """返回 (平均 loss, tokens/秒, token 数)。"""
    total_loss = 0.0
    total_tokens = 0
    start = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids)["logits"]

        logits_shifted = logits[:, :-1, :].reshape(-1, logits.size(-1))
        labels_shifted = labels[:, 1:].reshape(-1)
        loss = F.cross_entropy(
            logits_shifted, labels_shifted, ignore_index=0, reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += labels_shifted.numel()

    elapsed = max(time.perf_counter() - start, 1e-9)
    mean_loss = total_loss / max(total_tokens, 1)
    return mean_loss, total_tokens / elapsed, total_tokens


def safe_ppl(loss: float) -> float:
    """exp(loss)，过大时返回 inf，避免 OverflowError。"""
    if loss > 50:
        return float("inf")
    return math.exp(loss)


@torch.no_grad()
def generate_samples(
    model: DecoderOnlyLM,
    tokenizer: SimpleTokenizer,
    prompts: list[str],
    device: str,
    max_new_tokens: int = 40,
) -> list[dict[str, str]]:
    """对固定 prompt 做贪心生成。"""
    outputs: list[dict[str, str]] = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        if not ids:
            continue
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0.0
        )
        text = tokenizer.decode(generated[0].tolist())
        outputs.append({"prompt": prompt, "output": text})
    return outputs


def summarize_checkpoint(
    name: str,
    checkpoint_path: Path,
    loader: DataLoader,
    tokenizer: SimpleTokenizer,
    device: str,
    prompts: list[str],
) -> dict[str, Any]:
    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    total_params = model.param_count()
    trainable = model.trainable_param_count()

    loss, tokens_per_sec, num_tokens = evaluate_loss(model, loader, device)
    samples = generate_samples(model, tokenizer, prompts, device)

    return {
        "name": name,
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "total_params": total_params,
        "trainable_params": trainable,
        "trainable_ratio": trainable / max(total_params, 1) * 100,
        "eval_loss": loss,
        "eval_ppl": safe_ppl(loss),
        "tokens_per_sec": tokens_per_sec,
        "eval_tokens": num_tokens,
        "samples": samples,
    }


# ============================================================
# 4. CLI
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 11 评估：PPL、LoRA/全参对比、生成样例",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--baseline-checkpoint", type=Path, default=None,
        help="可选：第二个 checkpoint（如全参数微调）用于对比",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="默认从 checkpoint 推断")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--samples", type=int, default=3,
                        help="生成几个固定 prompt")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "eval.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in [args.checkpoint, args.dataset]:
        if not path.exists():
            raise SystemExit(f"文件不存在: {path}")
    if args.baseline_checkpoint and not args.baseline_checkpoint.exists():
        raise SystemExit(f"baseline checkpoint 不存在: {args.baseline_checkpoint}")

    tokenizer = build_tokenizer(args.dataset)

    # max_seq_len 优先取 CLI，其次从 checkpoint 推断
    if args.max_seq_len is not None:
        max_seq_len = args.max_seq_len
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        max_seq_len = ckpt.get("config", {}).get(
            "max_seq_len",
            infer_max_seq_len(ckpt["model_state_dict"]),
        )

    dataset, eval_subset = build_dataset(
        args.dataset, tokenizer, max_seq_len, args.eval_ratio
    )
    loader = DataLoader(eval_subset, batch_size=args.batch_size, shuffle=False)
    print(f"[evaluate] 数据集 {len(dataset)} 条，评估 {len(eval_subset)} 条，"
          f"seq_len={max_seq_len}")

    prompts = [
        # 必须与 InstructionSample.prompt 的模板一致，否则会出现 <unk>
        "将以下中文翻译成英文：今天天气真好\n\n输出：",
        "总结以下段落的主要内容\n\n输入：Transformer 通过自注意力机制实现并行计算。\n\n输出：",
        "回答以下问题：水的化学式是什么？\n\n输出：",
    ][: args.samples]

    results = [
        summarize_checkpoint(
            "model", args.checkpoint, loader, tokenizer, args.device, prompts
        )
    ]
    if args.baseline_checkpoint:
        results.append(
            summarize_checkpoint(
                "baseline", args.baseline_checkpoint, loader, tokenizer,
                args.device, prompts,
            )
        )

    # 打印对比表
    print("\n" + "=" * 78)
    print(f"{'name':<10} {'params':>12} {'trainable':>12} {'loss':>10} {'ppl':>12}")
    print("-" * 78)
    for r in results:
        print(f"{r['name']:<10} {r['total_params']:>12,} "
              f"{r['trainable_params']:>12,} {r['eval_loss']:>10.4f} "
              f"{r['eval_ppl']:>12.3f}")
    print("=" * 78)

    payload: dict[str, Any] = {"results": results}
    if len(results) == 2:
        base, cand = results[0], results[1]
        payload["delta"] = {
            "eval_loss": cand["eval_loss"] - base["eval_loss"],
            "eval_ppl": cand["eval_ppl"] - base["eval_ppl"],
        }
        print(f"[delta] loss {payload['delta']['eval_loss']:+.4f}, "
              f"ppl {payload['delta']['eval_ppl']:+.3f}")

    print("\n[生成样例]")
    for sample in results[0]["samples"]:
        print(f"  prompt: {sample['prompt'][:40]}...")
        print(f"  output: {sample['output'][:120]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[evaluate] 结果已保存: {args.out}")


if __name__ == "__main__":
    main()
