#!/usr/bin/env python3
"""
Action - ONNX Export Utility
==============================
Export PyTorch models to ONNX format for deployment.

支持导出的模型：
- step02 MLP (MNIST)
- step03 VisionTransformer (MNIST)
- step04 CIFAR-10 CNN
- step05 VisionTransformerStep5 (with/without RoPE)

用法：
    python onnx_export.py --model vit --input-shape 1 1 28 28 --output model.onnx
    python onnx_export.py --model mlp --output mlp.onnx
    python onnx_export.py --model cifar10 --output cifar10.onnx
"""
from __future__ import annotations

import argparse
import sys
import pathlib
from typing import Any

import torch
import torch.nn as nn


def add_to_path(module_dir: str) -> None:
    """添加模块目录到 Python path。"""
    p = pathlib.Path(module_dir)
    if str(p.resolve()) not in sys.path:
        sys.path.insert(0, str(p.resolve()))


def export_mlp(
    output_path: str,
    input_shape: tuple[int, ...] = (1, 1, 28, 28),
) -> str:
    """导出 step02 MLP 模型。"""
    # Import MLP from step02
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step02"))
    from train import MLP  # noqa: E402

    model = MLP()
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    return output_path


def export_vit(
    output_path: str,
    input_shape: tuple[int, ...] = (1, 1, 28, 28),
    patch_size: int = 7,
    d_model: int = 384,
    num_heads: int = 8,
    num_layers: int = 6,
) -> str:
    """导出 step03 VisionTransformer 模型。"""
    parent = pathlib.Path(__file__).parent.parent / "step03"
    sys.path.insert(0, str(parent))

    from model import VisionTransformer  # noqa: E402

    model = VisionTransformer(
        patch_size=patch_size, d_model=d_model,
        num_heads=num_heads, num_layers=num_layers,
    )
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    return output_path


def export_cifar10(
    output_path: str,
    input_shape: tuple[int, ...] = (1, 3, 32, 32),
) -> str:
    """导出 step04 CIFAR-10 CNN 模型。"""
    parent = pathlib.Path(__file__).parent.parent / "step04"
    sys.path.insert(0, str(parent))

    from data_augmentation_cifar10 import CIFAR10CNN  # noqa: E402

    model = CIFAR10CNN()
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    return output_path


def verify_onnx(onnx_path: str) -> dict[str, Any]:
    """验证 ONNX 模型可以加载并推理。"""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print("onnx/onnxruntime 未安装。安装：pip install onnx onnxruntime")
        return {"verified": False, "error": "onnx not installed"}

    # 加载
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    # 推理
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    shape = session.get_inputs()[0].shape

    # 根据模型类型创建 dummy 输入
    if len(shape) == 4:
        if shape[1] == 3:  # CIFAR-10
            dummy = numpy_random(shape)
        else:  # MNIST
            dummy = numpy_random(shape)
    else:
        dummy = numpy_random(shape)

    result = session.run(None, {input_name: dummy})
    print(f"  ONNX 模型: {onnx_path}")
    print(f"  输入形状: {session.get_inputs()[0].shape}")
    print(f"  输出形状: {result[0].shape}")
    print(f"  验证通过!")

    return {"verified": True, "input_shape": list(shape), "output_shape": list(result[0].shape)}


def numpy_random(shape: tuple[int, ...]) -> list:
    """创建随机 numpy 数组（避免依赖）。"""
    import numpy as np  # noqa: F811
    return [np.random.randn(*shape).astype(np.float32)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch models to ONNX")
    parser.add_argument(
        "--model", type=str, default="vit",
        choices=["mlp", "vit", "cifar10"],
        help="模型类型",
    )
    parser.add_argument("--output", type=str, default="model.onnx", help="输出路径")
    parser.add_argument("--verify", action="store_true", help="验证导出的模型")
    parser.add_argument("--input-shape", type=int, nargs=4, default=None)
    args: Any = parser.parse_args()

    input_shape = tuple(args.input_shape) if args.input_shape else None

    print("=" * 60)
    print(f"ONNX Export: {args.model}")
    print("=" * 60)

    if args.model == "mlp":
        shape = input_shape or (1, 1, 28, 28)
        export_mlp(args.output, shape)
    elif args.model == "vit":
        shape = input_shape or (1, 1, 28, 28)
        export_vit(args.output, shape)
    elif args.model == "cifar10":
        shape = input_shape or (1, 3, 32, 32)
        export_cifar10(args.output, shape)

    print(f"\n已导出: {args.output}")

    if args.verify:
        print("\nVerifying ONNX model...")
        verify_onnx(args.output)


if __name__ == "__main__":
    main()
