#!/usr/bin/env python3
"""
Action - Complete Deployment Pipeline
=======================================
端到端部署流程：
1. 加载 step03 ViT 模型
2. 导出为 ONNX
3. 使用 ONNX Runtime 进行推理
4. 启动 FastAPI 服务

用法：
    python deployment_pipeline.py --export          # 仅导出 ONNX
    python deployment_pipeline.py --serve           # 启动服务
    python deployment_pipeline.py --export --serve  # 导出 + 启动服务
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

import torch
import torch.nn as nn


def export_vit_to_onnx(
    output_path: str = "action/vit_model.onnx",
    patch_size: int = 7,
    d_model: int = 384,
    num_heads: int = 8,
    num_layers: int = 6,
) -> None:
    """将 step03 ViT 导出为 ONNX。"""
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "step03"))

    from model import VisionTransformer  # noqa: E402

    model = VisionTransformer(
        patch_size=patch_size, d_model=d_model,
        num_heads=num_heads, num_layers=num_layers,
    )
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28)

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

    params = sum(p.numel() for p in model.parameters())
    print(f"ViT 模型已导出到: {output_path}")
    print(f"  参数数量: {params:,}")
    print(f"  patch_size={patch_size}, d_model={d_model}, "
          f"num_heads={num_heads}, num_layers={num_layers}")


def verify_onnx_runtime(onnx_path: str) -> None:
    """验证 ONNX 模型可以用 onnxruntime 推理。"""
    try:
        import onnxruntime as ort  # noqa: F811
    except ImportError:
        print("onnxruntime 未安装。安装：pip install onnxruntime")
        return

    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name

    # 测试推理
    import numpy as np  # noqa: F811
    dummy_input = np.random.randn(1, 1, 28, 28).astype(np.float32)
    result = session.run(None, {input_name: dummy_input})

    print(f"\nONNX Runtime 验证:")
    print(f"  输入名称: {input_name}")
    print(f"  输入形状: {dummy_input.shape}")
    print(f"  输出形状: {result[0].shape}")
    print(f"  输出类别: {result[0].argmax(axis=-1).tolist()}")
    print("  验证通过!")


def create_fastapi_app(onnx_path: str | None = None) -> Any:
    """创建 FastAPI 应用。"""
    from fastapi import FastAPI, HTTPException  # noqa: F811
    from fastapi.responses import JSONResponse  # noqa: F811

    app = FastAPI(title="Torch-AI-Tutor Deployment Pipeline")

    # 加载 ONNX 模型
    ort_session: Any = None
    if onnx_path:
        try:
            import onnxruntime as ort  # noqa: F811
            ort_session = ort.InferenceSession(onnx_path)
            print(f"已加载 ONNX 模型: {onnx_path}")
        except Exception as e:
            print(f"警告: 无法加载 ONNX 模型: {e}")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "healthy"}

    @app.post("/predict")
    async def predict(request: dict[str, Any]) -> dict[str, Any]:
        if ort_session is None:
            raise HTTPException(status_code=503, detail="ONNX 模型未加载")

        if "data" not in request:
            raise HTTPException(status_code=400, detail="缺少 'data' 字段")

        try:
            import numpy as np  # noqa: F811
            input_data = np.array(request["data"], dtype=np.float32)
            input_name = ort_session.get_inputs()[0].name
            result = ort_session.run(None, {input_name: input_data})
            predictions = result[0].argmax(axis=-1).tolist()
            probabilities = result[0].tolist()
            return {
                "predictions": predictions,
                "probabilities": probabilities,
                "input_shape": list(input_data.shape),
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Deployment Pipeline")
    parser.add_argument("--export", action="store_true", help="导出 ONNX 模型")
    parser.add_argument("--verify", action="store_true", help="验证 ONNX 模型")
    parser.add_argument("--serve", action="store_true", help="启动 FastAPI 服务")
    parser.add_argument("--port", type=int, default=8000, help="服务端口")
    parser.add_argument("--onnx-path", type=str, default="action/vit_model.onnx")
    args: Any = parser.parse_args()

    print("=" * 60)
    print("Torch-AI-Tutor Deployment Pipeline")
    print("=" * 60)

    if args.export:
        print("\n[1/3] 导出 ViT 模型到 ONNX...")
        export_vit_to_onnx(args.onnx_path)

    if args.verify:
        print("\n[2/3] 验证 ONNX 模型...")
        verify_onnx_runtime(args.onnx_path)

    if args.serve:
        print("\n[3/3] 启动 FastAPI 服务...")
        app = create_fastapi_app(args.onnx_path if args.export or pathlib.Path(args.onnx_path).exists() else None)
        try:
            import uvicorn
            uvicorn.run(app, host="0.0.0.0", port=args.port)
        except ImportError:
            print("uvicorn 未安装。安装：pip install uvicorn[standard]")
            print(f"启动命令：uvicorn {__file__}:app --host 0.0.0.0 --port {args.port}")


if __name__ == "__main__":
    main()
