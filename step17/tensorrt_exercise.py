#!/usr/bin/env python3
"""Step 17 optional exercise: build a TensorRT engine from ONNX and verify it.

Requires an NVIDIA GPU + TensorRT Python bindings (CUDA 12.x -> tensorrt-cu12),
plus torch/onnxruntime for the reference comparison. The engine `.plan` is
hardware/TRT-version specific and should not be committed.

Example:
    PYTHONPATH=/home/wayne/.venvs/tensorrt/lib/python3.12/site-packages \\
      .env/bin/python tensorrt_exercise.py \\
        --onnx /tmp/opencode/trt_tiny_gpt.onnx \\
        --engine /tmp/opencode/gpt_full_fp16.plan \\
        --precision fp16 --out-json results/tensorrt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_engine(onnx_path: Path, engine_path: Path, *, precision: str,
                 seq_len: int, max_seq: int, workspace_mb: int) -> dict:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    input_name = network.get_input(0).name
    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, (1, 1), (1, seq_len), (1, max_seq))
    config.add_optimization_profile(profile)

    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build returned None")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return {
        "built": True,
        "build_seconds": round(time.perf_counter() - started, 2),
        "bytes": engine_path.stat().st_size,
        "sha256": sha256_file(engine_path),
        "input_name": input_name,
    }


def run_engine(engine_path: Path, ids: np.ndarray, *, iters: int = 50) -> tuple[np.ndarray, float]:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("failed to deserialize TensorRT engine")
    context = engine.create_execution_context()

    input_name = None
    output_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_name = name
        else:
            output_name = name
    if input_name is None or output_name is None:
        raise RuntimeError("engine has no input/output tensors")

    context.set_input_shape(input_name, tuple(ids.shape))
    out_shape = tuple(context.get_tensor_shape(output_name))
    if any(dim < 0 for dim in out_shape):
        raise RuntimeError(f"unresolved output shape {out_shape}")

    in_dtype = torch.int64 if engine.get_tensor_dtype(input_name) in (
        trt.DataType.INT64, trt.DataType.INT32) else torch.float32
    out_trt_dtype = engine.get_tensor_dtype(output_name)
    out_dtype = torch.float16 if out_trt_dtype == trt.DataType.HALF else torch.float32
    input_t = torch.from_numpy(ids).to(device="cuda", dtype=in_dtype).contiguous()
    output_t = torch.empty(out_shape, dtype=out_dtype, device="cuda")
    context.set_tensor_address(input_name, int(input_t.data_ptr()))
    context.set_tensor_address(output_name, int(output_t.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(5):
        if not context.execute_async_v3(stream_handle=stream):
            raise RuntimeError("execute_async_v3 failed")
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        if not context.execute_async_v3(stream_handle=stream):
            raise RuntimeError("execute_async_v3 failed")
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - started) * 1000.0 / iters
    logits = output_t.detach().float().cpu().numpy()
    return logits, latency_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 17 ONNX -> TensorRT exercise")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", default="results/gpt_full_fp16.plan")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--workspace-mb", type=int, default=256)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-json", default="results/tensorrt.json")
    parser.add_argument("--atol", type=float, default=None)
    args = parser.parse_args()

    import onnxruntime as ort
    import tensorrt as trt

    onnx_path = Path(args.onnx).resolve()
    engine_path = Path(args.engine).resolve()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, args.vocab_size, size=(1, args.seq_len), dtype=np.int64)

    t_ort = time.perf_counter()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ref_logits = session.run(None, {input_name: ids})[0]
    ort_ms = (time.perf_counter() - t_ort) * 1000.0

    build = build_engine(
        onnx_path, engine_path, precision=args.precision,
        seq_len=args.seq_len, max_seq=args.max_seq,
        workspace_mb=args.workspace_mb,
    )
    logits, latency_ms = run_engine(engine_path, ids, iters=args.iters)
    max_abs_diff = float(np.max(np.abs(logits - ref_logits.astype(np.float32))))
    mean_abs_diff = float(np.mean(np.abs(logits - ref_logits.astype(np.float32))))
    atol = args.atol if args.atol is not None else (1e-2 if args.precision == "fp16" else 1e-4)
    payload = {
        "tensorrt_version": trt.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "precision": args.precision,
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "engine_file": engine_path.name,
        "engine_sha256": build["sha256"],
        "engine_bytes": build["bytes"],
        "build_seconds": build["build_seconds"],
        "input_shape": list(ids.shape),
        "output_shape": list(logits.shape),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "atol": atol,
        "passed": bool(max_abs_diff < atol),
        "tensorrt_gpu_latency_ms": round(latency_ms, 4),
        "onnxruntime_cpu_latency_ms": round(ort_ms, 4),
        "iters": args.iters,
        "note": "Tiny GPT full-forward ONNX; engine is hardware/TRT-version specific and not committed.",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
