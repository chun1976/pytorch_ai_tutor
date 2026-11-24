#!/usr/bin/env python3
"""Step 17: FastAPI inference service.

One process, one worker thread per request (FastAPI's sync-threadpool), one
global model guarded by a lock. That is the honest CPU service: concurrency is
limited by the GIL, and the chapter measures it instead of hiding it.

Endpoints:
    GET  /health    model provenance + limits
    POST /generate  {prompt, max_new_tokens, temperature, top_k}
    GET  /stats     request counters
"""
from __future__ import annotations

import argparse
import threading
import time
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from kv_cache import cached_generate, load_step12_model, load_tokenizer


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class InferenceEngine:
    """Wraps model + tokenizer with the same validation the HTTP layer needs."""

    def __init__(self, model=None, tokenizer=None, checkpoint: Optional[str] = None,
                 device: str = "cpu") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint = checkpoint
        self.device = device
        self.meta: dict = {"source": "injected", "trained": True}
        self._lock = threading.Lock()
        self._stats = {"requests": 0, "tokens": 0, "errors": 0, "total_s": 0.0}
        if self.model is not None and self.tokenizer is None:
            raise ValueError("a tokenizer is required when injecting a model")

    @classmethod
    def from_checkpoints(cls, checkpoint: Optional[str] = None, device: str = "cpu") -> "InferenceEngine":
        model, meta = load_step12_model(checkpoint, device=device)
        tokenizer = load_tokenizer()
        engine = cls(model=model, tokenizer=tokenizer, checkpoint=checkpoint, device=device)
        engine.meta = meta
        return engine

    # -- properties --------------------------------------------------------
    @property
    def max_seq_len(self) -> int:
        return self.model.config.max_seq_len

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size

    def info(self) -> dict:
        return {
            "status": "ok",
            "model": self.meta.get("source"),
            "trained": self.meta.get("trained"),
            "step": self.meta.get("step"),
            "device": self.device,
            "params": sum(p.numel() for p in self.model.parameters()),
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "n_kv_heads": self.model.config.n_kv_heads,
            "stats": dict(self._stats),
        }

    # -- generation --------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int, temperature: float = 0.0,
                 top_k: Optional[int] = None) -> dict:
        if not prompt:
            raise ValueError("prompt must not be empty")
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        if len(prompt_ids) + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt ({len(prompt_ids)} tokens) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_seq_len ({self.max_seq_len})"
            )

        start = time.perf_counter()
        with self._lock:
            result = cached_generate(
                self.model,
                torch.tensor([prompt_ids]),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            elapsed = time.perf_counter() - start
            new_ids = result["tokens"][0, len(prompt_ids):].tolist()
            text = self.tokenizer.decode(new_ids)
            self._stats["requests"] += 1
            self._stats["tokens"] += len(new_ids)
            self._stats["total_s"] += elapsed

        return {
            "text": text,
            "prompt_tokens": len(prompt_ids),
            "new_tokens": len(new_ids),
            "ttft_ms": round(result["ttft_s"] * 1000, 2),
            "latency_ms": round(elapsed * 1000, 2),
            "tokens_per_s": round(len(new_ids) / elapsed, 2) if elapsed else None,
            "model": self.meta.get("source"),
        }


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192, description="raw text prompt")
    max_new_tokens: int = Field(32, ge=1, le=256)
    temperature: float = Field(0.0, ge=0.0, le=2.0, description="0 = greedy")
    top_k: Optional[int] = Field(None, ge=1, le=1_000_000)


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    new_tokens: int
    ttft_ms: float
    latency_ms: float
    tokens_per_s: Optional[float]
    model: Optional[str]


def create_app(engine: Optional[InferenceEngine] = None) -> FastAPI:
    """Build the app. Tests inject a tiny engine; production passes nothing."""
    app = FastAPI(title="torch-ai-tutor Step 17 inference", version="1.0.0")
    state: dict = {"engine": engine}

    def get_engine() -> InferenceEngine:
        if state["engine"] is None:
            state["engine"] = InferenceEngine.from_checkpoints()
        return state["engine"]

    @app.get("/health")
    def health() -> dict:
        return get_engine().info()

    @app.get("/stats")
    def stats() -> dict:
        return get_engine().info()["stats"]

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> dict:
        engine = get_engine()
        try:
            return engine.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
            )
        except ValueError as exc:
            engine._stats["errors"] += 1
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 17 FastAPI inference server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)
    engine = InferenceEngine.from_checkpoints(args.checkpoint, device=args.device)
    info = engine.info()
    print(f"[server] model={info['model']} trained={info['trained']} "
          f"params={info['params']:,} max_seq_len={info['max_seq_len']}")

    import uvicorn
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
