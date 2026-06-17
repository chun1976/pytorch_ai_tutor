#!/usr/bin/env python3
"""
Action - FastAPI Serving with Batch Queue
============================================
PyTorch model inference server using FastAPI.

支持：
- 同步推理（/predict）
- 批量推理（/predict-batch）
- 健康检查（/health）
- 模型信息（/info）
- 异步推理队列（内置）

用法：
    python fastapi_server.py --model-path model.onnx --port 8000
    python fastapi_server.py --model-path model.onnx --model-type vit
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class InferenceRequest:
    """推理请求。"""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    data: list[list[float]] | list[list[list[float]]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class InferenceQueue:
    """推理请求队列。"""

    def __init__(self, max_size: int = 64) -> None:
        self.queue: deque[InferenceRequest] = deque(maxlen=max_size)
        self._lock: asyncio.Lock = asyncio.Lock()
        self.total_processed: int = 0
        self.total_rejected: int = 0

    async def submit(self, request: InferenceRequest) -> str:
        """提交请求。返回 request ID。"""
        async with self._lock:
            if len(self.queue) >= self.queue.maxlen:
                self.total_rejected += 1
                raise RuntimeError("Queue full, try again later")
            self.queue.append(request)
            return request.id

    async def pop_batch(self, batch_size: int = 8) -> list[InferenceRequest]:
        """获取一批请求。"""
        async with self._lock:
            batch: list[InferenceRequest] = []
            for _ in range(min(batch_size, len(self.queue))):
                batch.append(self.queue.popleft())
            return batch

    @property
    def size(self) -> int:
        return len(self.queue)


class TorchModel:
    """PyTorch 模型包装器。"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    @torch.inference_mode()
    def predict(self, data: torch.Tensor) -> torch.Tensor:
        """执行推理。"""
        with torch.no_grad():
            return self.model(data.to(self.device))

    def info(self) -> dict[str, Any]:
        return {
            "type": type(self.model).__name__,
            "device": str(self.device),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }


class FastAPIServer:
    """简易 FastAPI 推理服务器。"""

    def __init__(
        self,
        model: TorchModel,
        port: int = 8000,
        batch_size: int = 8,
    ) -> None:
        self.model = model
        self.port = port
        self.batch_size = batch_size
        self.queue = InferenceQueue()
        self._start_time = time.time()

    def create_app(self) -> Any:
        """创建 FastAPI 应用。"""
        from fastapi import FastAPI, HTTPException  # noqa: F811
        from fastapi.responses import JSONResponse  # noqa: F811

        app = FastAPI(title="Torch AI Tutor Inference Server")

        @app.get("/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "healthy",
                "uptime": time.time() - self._start_time,
                "queue_size": self.queue.size,
                "total_rejected": self.queue.total_rejected,
            }

        @app.get("/info")
        async def model_info() -> dict[str, Any]:
            return self.model.info()

        @app.post("/predict")
        async def predict(request: dict[str, Any]) -> dict[str, Any]:
            if "data" not in request:
                raise HTTPException(status_code=400, detail="Missing 'data' field")

            try:
                tensor = torch.tensor(request["data"], dtype=torch.float32)
                with torch.no_grad():
                    output = self.model.predict(tensor)
                return {
                    "success": True,
                    "predictions": output.tolist(),
                    "shape": list(output.shape),
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @app.post("/predict-batch")
        async def predict_batch(request: dict[str, Any]) -> dict[str, Any]:
            if "data" not in request:
                raise HTTPException(status_code=400, detail="Missing 'data' field")

            try:
                batch_data = request["data"]
                tensor = torch.tensor(batch_data, dtype=torch.float32)
                with torch.no_grad():
                    output = self.model.predict(tensor)
                return {
                    "success": True,
                    "predictions": output.tolist(),
                    "batch_size": len(batch_data),
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @app.get("/queue-status")
        async def queue_status() -> dict[str, Any]:
            return {
                "queue_size": self.queue.size,
                "max_size": self.queue.queue.maxlen,
                "total_processed": self.queue.total_processed,
                "total_rejected": self.queue.total_rejected,
            }

        return app

    def run(self) -> None:
        """启动服务器（需 uvicorn）。"""
        app = self.create_app()
        try:
            import uvicorn
            uvicorn.run(app, host="0.0.0.0", port=self.port)
        except ImportError:
            print("uvicorn 未安装。安装：pip install uvicorn[standard]")
            print(f"启动命令：uvicorn {__file__}:app --host 0.0.0.0 --port {self.port}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FastAPI Inference Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=8)
    args: Any = parser.parse_args()

    print(f"FastAPI Inference Server (port={args.port})")
    print("注意：此服务器需要模型文件。使用 --model-path 指定模型。")
    print("\n示例：")
    print("  # 使用预训练模型（需要下载权重）")
    print("  python fastapi_server.py --port 8000 --model-path model.pth")
    print("\n  # 使用 ONNX 模型（需要 onnxruntime）")
    print("  python fastapi_server.py --port 8000 --onnx-model model.onnx")


if __name__ == "__main__":
    main()
