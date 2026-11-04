#!/usr/bin/env python3
"""Step 11 — 把 LoRA 权重合并进基础模型并导出。

背景：本项目的 LoRA 采用「独立分支」实现——
    q = W_q(x) + lora_Q(x)
其中 ``lora_Q`` 是一个完整的 ``LoRALinear``（含自己的 base_linear）。
导出时需要把三者折叠成一个普通 ``nn.Linear``：

    W_q_new = W_q + lora_base + (alpha/r) * B @ A
    b_q_new = lora_base.bias

折叠后 ``apply_lora=False``，推理时不再有额外矩阵乘法。

用法：
    python export.py --checkpoint checkpoints/latest.pt --output checkpoints/merged.pt
    python export.py --checkpoint checkpoints/latest.pt --check
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_STEP_DIR = Path(__file__).parent
if str(_STEP_DIR) not in sys.path:
    sys.path.insert(0, str(_STEP_DIR))

from model import DecoderOnlyLM, DecoderOnlyLMConfig, LoRALinear  # noqa: E402


# ============================================================
# 1. 折叠 LoRA
# ============================================================
_LORA_PAIRS = (("lora_Q", "W_q"), ("lora_K", "W_k"), ("lora_V", "W_v"))


def fold_lora(model: DecoderOnlyLM) -> DecoderOnlyLM:
    """把模型中所有 LoRA 分支折叠进对应的 W_q/W_k/W_v，并关闭 LoRA。

    原地修改并返回 model。折叠后前向结果与折叠前一致（浮点误差内）。
    """
    for block in model.blocks:
        attn = block.attn
        if not getattr(attn, "apply_lora", False):
            continue

        for lora_name, base_name in _LORA_PAIRS:
            lora: LoRALinear = getattr(attn, lora_name)
            base: nn.Linear = getattr(attn, base_name)

            merged_lora = lora.merge_and_unload()  # 含 bias

            folded = nn.Linear(
                base.in_features, base.out_features, bias=True
            ).to(base.weight.device, dtype=base.weight.dtype)

            with torch.no_grad():
                folded.weight.copy_(
                    (base.weight.float() + merged_lora.weight.float()).to(
                        base.weight.dtype
                    )
                )
                bias = merged_lora.bias
                if base.bias is not None:
                    bias = bias + base.bias
                folded.bias.copy_(bias.to(folded.bias.dtype))

            setattr(attn, base_name, folded)
            delattr(attn, lora_name)

        attn.apply_lora = False

    # 让配置与模型状态一致（仅用于导出元信息）
    return model


# ============================================================
# 2. 从 checkpoint 构建模型
# ============================================================
def infer_max_seq_len(state_dict: dict[str, torch.Tensor]) -> int:
    """从 rope_cos 缓冲区形状推断训练时的 max_seq_len。"""
    for key, value in state_dict.items():
        if key.endswith("rope_cos"):
            return int(value.shape[2])
    return 512


def build_model_from_checkpoint(
    checkpoint_path: Path,
    device: str = "cpu",
) -> tuple[DecoderOnlyLM, dict[str, Any]]:
    """加载 checkpoint，返回（带 LoRA 的模型, 原始 checkpoint）。"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    model_cfg_dict = checkpoint.get("model_config", {})

    cfg = DecoderOnlyLMConfig(
        d_model=model_cfg_dict.get("d_model", 256),
        n_heads=model_cfg_dict.get("n_heads", 8),
        n_layers=model_cfg_dict.get("n_layers", 4),
        vocab_size=model_cfg_dict.get("vocab_size", 1024),
        max_seq_len=infer_max_seq_len(state_dict),
        lora_rank=model_cfg_dict.get("lora_rank", 4),
        lora_alpha=model_cfg_dict.get("lora_alpha", 8.0),
        lora_dropout=0.0,
        dropout=0.0,
        apply_lora=model_cfg_dict.get("apply_lora", True),
    )
    model = DecoderOnlyLM(cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


# ============================================================
# 3. CLI
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="合并 LoRA 权重并导出可独立推理的模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/latest.pt"),
        help="输入 checkpoint（含 LoRA）",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("checkpoints/merged.pt"),
        help="输出 checkpoint（已合并）",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", choices=["cpu", "cuda"],
    )
    parser.add_argument(
        "--check", action="store_true",
        help="导出前后各跑一次前向，验证 logits 一致",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint 不存在: {args.checkpoint}")

    model, checkpoint = build_model_from_checkpoint(args.checkpoint, args.device)
    before = model.param_count()

    # 一致性检查需要固定输入
    probe = None
    logits_before = None
    if args.check:
        torch.manual_seed(0)
        probe = torch.randint(
            0, model.config.vocab_size, (2, 32), device=args.device
        )
        with torch.no_grad():
            logits_before = model(probe)["logits"].clone()

    fold_lora(model)
    after = model.param_count()

    if args.check and probe is not None:
        with torch.no_grad():
            logits_after = model(probe)["logits"]
        max_diff = (logits_before - logits_after).abs().max().item()
        print(f"[check] max |logits_before - logits_after| = {max_diff:.3e}")
        if max_diff > 1e-4:
            raise SystemExit("[check] 失败：折叠前后输出不一致")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = asdict(model.config)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "d_model": cfg["d_model"],
                "n_heads": cfg["n_heads"],
                "n_layers": cfg["n_layers"],
                "vocab_size": cfg["vocab_size"],
                "max_seq_len": cfg["max_seq_len"],
                "apply_lora": False,
            },
            "source_checkpoint": str(args.checkpoint),
            "source_epoch": checkpoint.get("epoch"),
            "source_loss": checkpoint.get("loss"),
        },
        args.output,
    )

    print(f"[export] LoRA 已合并：{args.checkpoint} → {args.output}")
    print(f"[export] 参数量: {before:,} → {after:,}")


if __name__ == "__main__":
    main()
