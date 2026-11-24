#!/usr/bin/env python3
"""Step 17: concurrency benchmark for the FastAPI service.

Starts the real uvicorn server in a background thread, then hammers it with a
thread pool. On CPU the numbers are dominated by the GIL and by the model being
tiny; the point is the shape of the curve (TTFT flat, throughput saturating),
not absolute throughput.
"""
from __future__ import annotations

import argparse
import csv
import socket
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import httpx

from server import InferenceEngine, create_app

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPT = "人工智能的发展经历了多个阶段，"  # 11 chars, char-level tokenizer


def free_port(preferred: int = 8123) -> int:
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def start_server(app, port: int, host: str = "127.0.0.1"):
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def wait_ready(client: httpx.Client, timeout: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout
    last_error: Optional[Exception] = None
    while time.perf_counter() < deadline:
        try:
            response = client.get("/health")
            if response.status_code == 200:
                return response.json()
        except Exception as exc:  # noqa: BLE001 - server may not be listening yet
            last_error = exc
        time.sleep(0.05)
    raise RuntimeError(f"server did not become ready: {last_error}")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def run_level(client: httpx.Client, concurrency: int, requests: int,
              max_new_tokens: int, prompt: str) -> dict:
    def one(_: int) -> dict:
        start = time.perf_counter()
        response = client.post("/generate", json={
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
        })
        elapsed = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        body = response.json()
        return {
            "client_ms": elapsed,
            "ttft_ms": body["ttft_ms"],
            "new_tokens": body["new_tokens"],
        }

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, range(requests)))
    wall = time.perf_counter() - start

    latencies = [row["client_ms"] for row in results]
    ttfts = [row["ttft_ms"] for row in results]
    tokens = sum(row["new_tokens"] for row in results)
    return {
        "concurrency": concurrency,
        "requests": requests,
        "new_tokens": tokens,
        "wall_s": round(wall, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
        "latency_p50_ms": round(statistics.median(latencies), 2),
        "latency_p95_ms": round(percentile(latencies, 0.95), 2),
        "tokens_per_s": round(tokens / wall, 2) if wall else None,
        "req_per_s": round(len(results) / wall, 3) if wall else None,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="service benchmark")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default=str(HERE / "results" / "bench.csv"))
    args = parser.parse_args()

    import torch
    torch.set_num_threads(1)

    engine = InferenceEngine.from_checkpoints(args.checkpoint, device=args.device)
    print(f"[bench] model={engine.meta['source']} trained={engine.meta['trained']}")

    port = free_port(args.port)
    server, thread = start_server(create_app(engine), port)
    base = f"http://127.0.0.1:{port}"

    rows = []
    try:
        with httpx.Client(base_url=base, timeout=300.0) as client:
            info = wait_ready(client)
            print(f"[bench] server ready on {base} ({info['max_seq_len']} max_seq_len)")
            # Warm-up so the first request does not pay model/JIT-ish costs.
            client.post("/generate", json={"prompt": args.prompt, "max_new_tokens": 4})

            for concurrency in args.concurrency:
                row = run_level(client, concurrency, args.requests,
                                args.max_new_tokens, args.prompt)
                rows.append(row)
                print(f"c={row['concurrency']:<2} wall={row['wall_s']:>6.2f}s "
                      f"ttft p50/p95={row['ttft_p50_ms']:>7.1f}/{row['ttft_p95_ms']:>7.1f}ms "
                      f"lat p95={row['latency_p95_ms']:>8.1f}ms "
                      f"{row['tokens_per_s']:>8.1f} tok/s")
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    write_csv(Path(args.out), rows)
    print(f"\nresults → {args.out}")


if __name__ == "__main__":
    main()
