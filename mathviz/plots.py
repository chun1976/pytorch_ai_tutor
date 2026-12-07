#!/usr/bin/env python3
"""Math views for Steps 1-9: principle → geometry → application.

Every figure is generated from code, deterministic (fixed seeds), and written to
``docs/figures/``. Nothing here trains a model; the point is to make the math
visible so a reader can connect an equation to a shape.

    python mathviz/plots.py            # all figures
    python mathviz/plots.py --only conv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
SEED = 7


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 1. Loss landscape + optimizers (calculus, step06)
# ---------------------------------------------------------------------------
def loss_landscape() -> Path:
    def f(x, y):
        return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2      # Rosenbrock

    def grad(x, y):
        dx = -2 * (1 - x) - 400 * x * (y - x ** 2)
        dy = 200 * (y - x ** 2)
        return np.array([dx, dy])

    def run(kind: str, steps: int = 4000, lr: float = 1e-3):
        p = np.array([-1.2, 1.0])
        v = np.zeros(2)
        m = np.zeros(2)
        s = np.zeros(2)
        trail = [p.copy()]
        for t in range(1, steps + 1):
            g = grad(*p)
            if kind == "sgd":
                p = p - lr * g
            elif kind == "momentum":
                v = 0.9 * v - lr * g
                p = p + v
            else:                                           # adam
                m = 0.9 * m + 0.1 * g
                s = 0.999 * s + 0.001 * g * g
                mh = m / (1 - 0.9 ** t)
                sh = s / (1 - 0.999 ** t)
                p = p - lr * mh / (np.sqrt(sh) + 1e-8)
            trail.append(p.copy())
        return np.array(trail)

    xs = np.linspace(-2.0, 2.0, 400)
    ys = np.linspace(-1.0, 3.0, 400)
    X, Y = np.meshgrid(xs, ys)
    Z = f(X, Y)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(X, Y, np.log1p(Z), levels=40, cmap="viridis", alpha=0.85)
    colors = {"sgd": "#ff5252", "momentum": "#40c4ff", "adam": "#ffffff"}
    for kind, color in colors.items():
        trail = run(kind)
        ax.plot(trail[:, 0], trail[:, 1], color=color, lw=1.6, label=kind, alpha=0.9)
    ax.set_title("Same landscape, three optimizers (log-contour of Rosenbrock)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="upper right")
    return _save(fig, "01-landscape-optimizers.png")


# ---------------------------------------------------------------------------
# 2. Attention as geometry: inner product + temperature, and RoPE rotation
# ---------------------------------------------------------------------------
def attention_geometry() -> Path:
    rng = np.random.default_rng(SEED)
    q = rng.normal(size=2)
    keys = rng.normal(size=(8, 2))
    scores = keys @ q

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    for temp, style in ((0.5, "-o"), (1.0, "-s"), (2.0, "-^")):
        logits = scores / temp
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        ax.plot(range(1, 9), weights, style, label=f"T={temp}")
    ax.set_title("softmax(q·k / T): temperature reshapes attention")
    ax.set_xlabel("key index"); ax.set_ylabel("attention weight")
    ax.legend()

    ax = axes[1]
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="0.8")
    base = np.array([1.0, 0.0])
    for pos in range(4):
        ang = pos * np.pi / 6
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        v = rot @ base
        ax.arrow(0, 0, v[0], v[1], head_width=0.06, color=plt.cm.viridis(pos / 4),
                 length_includes_head=True)
        ax.text(v[0] * 1.12, v[1] * 1.12, f"pos {pos}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_title("RoPE: position becomes rotation angle")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    return _save(fig, "02-attention-and-rope.png")


# ---------------------------------------------------------------------------
# 3. Low rank: why LoRA works (linear algebra, step11/15)
# ---------------------------------------------------------------------------
def low_rank() -> Path:
    rng = np.random.default_rng(SEED)
    U, _ = np.linalg.qr(rng.normal(size=(192, 192)))
    V, _ = np.linalg.qr(rng.normal(size=(192, 192)))
    decay = np.logspace(0, -3, 192)
    W = U @ np.diag(decay) @ V.T

    s = np.linalg.svd(W, compute_uv=False)
    ranks = [1, 2, 4, 8, 16, 32]
    errors = []
    for r in ranks:
        Ur, sr, Vtr = np.linalg.svd(W, full_matrices=False)
        Wr = (Ur[:, :r] * sr[:r]) @ Vtr[:r]
        errors.append(np.linalg.norm(W - Wr) / np.linalg.norm(W))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(s, "-o", ms=3)
    axes[0].set_title("singular values: most of the matrix is low rank")
    axes[0].set_xlabel("index"); axes[0].set_ylabel("σ (log)")

    axes[1].plot(ranks, [e * 100 for e in errors], "-o")
    axes[1].set_title("rank-r reconstruction relative error")
    axes[1].set_xlabel("rank r"); axes[1].set_ylabel("error %")
    axes[1].grid(alpha=0.3)
    return _save(fig, "03-low-rank-lora.png")


# ---------------------------------------------------------------------------
# 4. Entropy vs temperature, cross-entropy geometry (information theory)
# ---------------------------------------------------------------------------
def entropy_temperature() -> Path:
    logits = np.array([3.0, 2.0, 1.0, 0.0])
    temps = np.linspace(0.2, 4.0, 120)
    ent, pmax = [], []
    for t in temps:
        z = logits / t
        p = np.exp(z - z.max())
        p /= p.sum()
        ent.append(-(p * np.log(p + 1e-12)).sum())
        pmax.append(p.max())

    ps = np.linspace(1e-3, 1 - 1e-3, 200)
    ce = -np.log(ps)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(temps, ent, label="entropy H(p)")
    axes[0].plot(temps, pmax, label="max probability")
    axes[0].set_title("low temperature → confident, low entropy")
    axes[0].set_xlabel("temperature T"); axes[0].legend()

    axes[1].plot(ps, ce)
    axes[1].set_title("cross-entropy -log p: the cost of being wrong")
    axes[1].set_xlabel("probability of the true token")
    axes[1].set_ylabel("-log p"); axes[1].set_ylim(0, 7)
    return _save(fig, "04-entropy-temperature.png")


# ---------------------------------------------------------------------------
# 5. Convolution as a geometric operation (step04)
# ---------------------------------------------------------------------------
def convolution_geometry() -> Path:
    size = 48
    yy, xx = np.mgrid[0:size, 0:size] / size
    image = np.zeros((size, size))
    image += (np.abs(xx - 0.3) < 0.12) * 1.0
    image += (np.abs(yy - 0.6) < 0.15) * 0.6
    image += 0.08 * np.random.default_rng(SEED).normal(size=(size, size))

    sobel_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=float)
    sobel_y = sobel_x.T

    def conv(img, k):
        out = np.zeros((img.shape[0] - 2, img.shape[1] - 2))
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = (img[i:i + 3, j:j + 3] * k).sum()
        return out

    gx, gy = conv(image, sobel_x), conv(image, sobel_y)
    mag = np.hypot(gx, gy)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, data, title, cmap in (
        (axes[0], image, "input", "gray"),
        (axes[1], gx, "conv with ∂x kernel", "RdBu_r"),
        (axes[2], gy, "conv with ∂y kernel", "RdBu_r"),
        (axes[3], mag, "gradient magnitude", "magma"),
    ):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    return _save(fig, "05-convolution-geometry.png")


# ---------------------------------------------------------------------------
# 6. Normalization as whitening (step05)
# ---------------------------------------------------------------------------
def normalization_geometry() -> Path:
    rng = np.random.default_rng(SEED)
    mean = np.array([2.0, 1.0])
    cov = np.array([[2.0, 1.4], [1.4, 1.2]])
    pts = rng.multivariate_normal(mean, cov, size=600)

    def whiten(x):
        mu = x.mean(axis=0)
        xc = x - mu
        c = np.cov(xc, rowvar=False)
        vals, vecs = np.linalg.eigh(c)
        return (xc @ vecs) / np.sqrt(vals)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, data, title in ((axes[0], pts, "raw: shifted and correlated"),
                            (axes[1], whiten(pts), "whitened: zero mean, unit var")):
        ax.scatter(data[:, 0], data[:, 1], s=6, alpha=0.5)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="0.7", lw=0.8); ax.axvline(0, color="0.7", lw=0.8)
    axes[1].set_xlim(axes[0].get_xlim())
    axes[1].set_ylim(axes[1].get_ylim())
    return _save(fig, "06-normalization-whitening.png")


# ---------------------------------------------------------------------------
# 7. Attention entropy vs temperature and head dimension (step03)
# ---------------------------------------------------------------------------
def attention_entropy() -> Path:
    rng = np.random.default_rng(SEED)
    n = 32
    temps = np.linspace(0.2, 4.0, 80)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for d in (8, 32, 128):
        q = rng.normal(size=d)
        keys = rng.normal(size=(n, d))
        scores = keys @ q / np.sqrt(d)          # the 1/sqrt(d) scaling
        ent = []
        for t in temps:
            z = scores / t
            p = np.exp(z - z.max()); p /= p.sum()
            ent.append(-(p * np.log(p + 1e-12)).sum() / np.log(n))
        axes[0].plot(temps, ent, label=f"d={d}")
    axes[0].set_title("normalised attention entropy (1 = uniform)")
    axes[0].set_xlabel("temperature T"); axes[0].legend()

    dims = [4, 8, 16, 32, 64, 128, 256]
    raw, scaled = [], []
    for d in dims:
        q = rng.normal(size=d)
        keys = rng.normal(size=(n, d))
        s_raw = keys @ q
        z = s_raw - s_raw.max(); p = np.exp(z); p /= p.sum()
        raw.append(-(p * np.log(p + 1e-12)).sum() / np.log(n))
        s_sc = s_raw / np.sqrt(d)
        z = s_sc - s_sc.max(); p = np.exp(z); p /= p.sum()
        scaled.append(-(p * np.log(p + 1e-12)).sum() / np.log(n))
    axes[1].semilogx(dims, raw, "-o", label="no scaling")
    axes[1].semilogx(dims, scaled, "-s", label="scaled by 1/√d")
    axes[1].set_title("why 1/√d: entropy collapses as d grows")
    axes[1].set_xlabel("head dimension d"); axes[1].legend()
    return _save(fig, "07-attention-entropy.png")


# ---------------------------------------------------------------------------
# 8. Data-parallel scaling: ring all-reduce cost (step07)
# ---------------------------------------------------------------------------
def ddp_scaling() -> Path:
    workers = np.arange(1, 33)
    msg_mb = 40.0                       # gradient bytes per worker
    bandwidth = 25.0                    # MB/s per link (100 Gb/s-ish, illustrative)
    latency = 0.02                      # s per hop
    compute = 1.0                       # s per step on one worker

    ring = 2 * (workers - 1) / workers * (msg_mb / bandwidth) + latency * np.log2(workers)
    ideal = compute / workers
    real = compute / workers + ring
    speedup = compute / real

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(workers, ideal * 1000, "--", label="perfect (1/N)")
    axes[0].loglog(workers, real * 1000, "-o", label="compute + ring all-reduce")
    axes[0].set_title("step time vs workers")
    axes[0].set_xlabel("workers"); axes[0].set_ylabel("ms per step")
    axes[0].legend()

    axes[1].plot(workers, speedup, "-o", label="actual")
    axes[1].plot(workers, workers, "--", color="0.6", label="linear")
    axes[1].set_title("speedup saturates when communication dominates")
    axes[1].set_xlabel("workers"); axes[1].set_ylabel("speedup")
    axes[1].legend()
    return _save(fig, "08-ddp-scaling.png")


# ---------------------------------------------------------------------------
# 9. Corpus statistics: Zipf + dedup probability (step09)
# ---------------------------------------------------------------------------
def corpus_zipf() -> Path:
    import collections
    import re

    corpus = (Path(__file__).resolve().parents[1] / "step12" / "data_sample"
              / "sample_corpus.txt")
    text = corpus.read_text(encoding="utf-8", errors="replace") if corpus.exists() else "a b c"
    words = re.findall(r"[a-z]+", text.lower())
    counts = collections.Counter(words)
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(ranks, freqs, "-", label="observed")
    if len(freqs) > 10:
        slope = np.polyfit(np.log(ranks[:200]), np.log(freqs[:200]), 1)[0]
        axes[0].loglog(ranks[:200], np.exp(np.polyval(
            np.polyfit(np.log(ranks[:200]), np.log(freqs[:200]), 1),
            np.log(ranks[:200]))), "--", label=f"fit slope {slope:.2f}")
    axes[0].set_title(f"word frequency vs rank (n={len(words)} tokens)")
    axes[0].set_xlabel("rank"); axes[0].set_ylabel("count"); axes[0].legend()

    sims = np.linspace(0, 1, 200)
    for k in (1, 4, 16):
        axes[1].plot(sims, 1 - (1 - sims) ** k, label=f"k={k} hashes")
    axes[1].set_title("MinHash: P(match) = 1-(1-sim)^k")
    axes[1].set_xlabel("Jaccard similarity"); axes[1].set_ylabel("match probability")
    axes[1].legend()
    return _save(fig, "09-corpus-zipf-minhash.png")


# ---------------------------------------------------------------------------
# 10. MLP decision boundary (step01)
# ---------------------------------------------------------------------------
def mlp_decision_boundary() -> Path:
    rng = np.random.default_rng(SEED)
    n = 300
    t = rng.uniform(0, 2 * np.pi, n)
    inner = np.c_[np.cos(t), np.sin(t)] * 0.55 + rng.normal(scale=0.08, size=(n, 2))
    outer = np.c_[np.cos(t), np.sin(t)] * 1.35 + rng.normal(scale=0.12, size=(n, 2))
    X = np.r_[inner, outer]
    y = np.r_[np.zeros(n), np.ones(n)]

    W1 = rng.normal(scale=0.8, size=(2, 64)); b1 = np.zeros(64)
    W2 = rng.normal(scale=0.8, size=(64, 1)); b2 = np.zeros(1)
    lr = 1.5
    for _ in range(8000):
        h = np.tanh(X @ W1 + b1)
        logit = (h @ W2 + b2).ravel()
        p = 1 / (1 + np.exp(-logit))
        g = (p - y)[:, None] / len(X)
        gW2 = h.T @ g; gb2 = g.sum(axis=0)
        dh = g @ W2.T * (1 - h ** 2)
        gW1 = X.T @ dh; gb1 = dh.sum(axis=0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2

    xx, yy = np.meshgrid(np.linspace(-1.7, 1.7, 300), np.linspace(-1.7, 1.7, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    h = np.tanh(grid @ W1 + b1)
    prob = 1 / (1 + np.exp(-(h @ W2 + b2))).ravel()
    prob = prob.reshape(xx.shape)

    accuracy = ((prob_final := (1 / (1 + np.exp(-((np.tanh(X @ W1 + b1)) @ W2 + b2)))).ravel() > 0.5) == (y > 0.5)).mean()
    if accuracy < 0.95:
        raise RuntimeError(f"MLP failed to separate the rings (acc={accuracy:.3f})")

    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.contourf(xx, yy, prob, levels=30, cmap="RdBu_r", alpha=0.75)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, c="#1f77b4", label="inner")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, c="#d62728", label="outer")
    ax.set_aspect("equal")
    ax.set_title("MLP boundary: straight lines in, curved decision surface out")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "10-mlp-decision-boundary.png")


# ---------------------------------------------------------------------------
# 11. FlashAttention: memory is O(n) instead of O(n^2) (step05)
# ---------------------------------------------------------------------------
def attention_memory() -> Path:
    lens = np.array([128, 256, 512, 1024, 2048, 4096, 8192])
    heads, d, bytes_per = 8, 64, 2
    naive = lens ** 2 * heads * bytes_per / 1024 ** 2
    online = lens * d * heads * bytes_per / 1024 ** 2

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(lens, naive, "-o", label="naive softmax: O(n²)")
    ax.loglog(lens, online, "-s", label="online/Flash: O(n)")
    ax.set_xlabel("sequence length"); ax.set_ylabel("attention matrix memory (MB)")
    ax.set_title("why long context needs fused attention")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    return _save(fig, "11-attention-memory.png")


# ---------------------------------------------------------------------------
# 12. Token length distribution (step09)
# ---------------------------------------------------------------------------
def token_lengths() -> Path:
    import re
    corpus = (Path(__file__).resolve().parents[1] / "step12" / "data_sample"
              / "sample_corpus.txt")
    text = corpus.read_text(encoding="utf-8", errors="replace") if corpus.exists() else ""
    words = re.findall(r"[A-Za-z]+", text)
    lens = np.array([len(w) for w in words]) if words else np.array([1])
    cjk = re.findall(r"[\u4e00-\u9fff]", text)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].hist(lens, bins=np.arange(1, lens.max() + 2) - 0.5, color="#4c78a8")
    axes[0].set_title(f"word length (n={len(lens)})")
    axes[0].set_xlabel("characters per word"); axes[0].set_ylabel("count")

    axes[1].bar(["ascii words", "CJK chars"], [len(lens), len(cjk)], color=["#4c78a8", "#f58518"])
    axes[1].set_title("what a char-level tokenizer actually counts")
    return _save(fig, "12-token-lengths.png")


# ---------------------------------------------------------------------------
# 13. Training memory budget (step08)
# ---------------------------------------------------------------------------
def memory_budget() -> Path:
    params = np.array([10e6, 100e6, 1e9])
    gb = 1024 ** 3
    weights = params * 2 / gb              # bf16
    grads = params * 2 / gb
    adam = params * 8 / gb                 # fp32 m and v
    # activations: batch*seq*d*layers*k, approximated as 0.5×params per sample batch
    activations = params * 0.5 / gb * np.array([1.0, 1.0, 1.0])

    labels = ["10M", "100M", "1B"]
    x = np.arange(len(params))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x, weights, label="weights (bf16)")
    ax.bar(x, grads, bottom=weights, label="grads (bf16)")
    ax.bar(x, adam, bottom=weights + grads, label="Adam states (fp32)")
    ax.bar(x, activations, bottom=weights + grads + adam, label="activations (rough)")
    for i, total in enumerate(weights + grads + adam + activations):
        ax.text(i, total * 1.03, f"{total:.1f} GB", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("GB"); ax.set_title("where training memory goes")
    ax.legend(fontsize=8)
    return _save(fig, "13-memory-budget.png")


# ---------------------------------------------------------------------------
# 14. Numerical gradient check (step06)
# ---------------------------------------------------------------------------
def gradient_check() -> Path:
    import torch

    torch.manual_seed(SEED)
    X = torch.randn(32, 8, dtype=torch.float64)
    y = torch.randn(32, 3, dtype=torch.float64)
    W1 = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
    W2 = torch.randn(16, 3, dtype=torch.float64, requires_grad=True)

    def loss_fn():
        h = torch.tanh(X @ W1)
        return ((h @ W2 - y) ** 2).mean()

    loss_fn().backward()
    analytic = W1.grad.clone()

    eps_list = np.logspace(-8, 0, 17)
    errors = []
    for eps in eps_list:
        idx = (3, 5)
        original = W1[idx].item()

        W1.data[idx] = original + eps
        plus = loss_fn().item()
        W1.data[idx] = original - eps
        minus = loss_fn().item()
        W1.data[idx] = original

        numeric = (plus - minus) / (2 * eps)
        errors.append(abs(numeric - analytic[idx].item()) /
                      (abs(analytic[idx].item()) + 1e-12))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(eps_list, errors, "-o", ms=3)
    ax.axvline(1e-5, ls="--", color="0.6", label="typical working range")
    ax.set_xlabel("finite-difference step ε")
    ax.set_ylabel("relative error vs autograd")
    ax.set_title("gradient check: truncation on the left, roundoff on the right")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    return _save(fig, "14-gradient-check.png")


# ---------------------------------------------------------------------------
# 15. fp16 / bf16 / fp32 representable range (step08)
# ---------------------------------------------------------------------------
def fp16_range() -> Path:
    specs = {
        "fp32": dict(max=3.4e38, normal=1.2e-38, sub=1.4e-45, bits=23),
        "fp16": dict(max=65504, normal=6.1e-5, sub=6e-8, bits=10),
        "bf16": dict(max=3.4e38, normal=1.2e-38, sub=9e-41, bits=7),
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (name, spec) in enumerate(specs.items()):
        ax.hlines(i, spec["sub"], spec["max"], lw=8, alpha=0.7, label=name)
        ax.plot([spec["normal"]], [i], "o", color="k", ms=4)
        ax.text(spec["max"] * 1.5, i, f"max {spec['max']:.0e}", va="center", fontsize=8)
        ax.text(spec["normal"], i + 0.28, "min normal", fontsize=7, ha="center")

    rng = np.random.default_rng(SEED)
    typical = np.abs(rng.normal(0, 0.02, 2000))
    ax.scatter(typical, np.full_like(typical, -0.6), s=3, alpha=0.3, label="typical weights")
    ax.set_xscale("log")
    ax.set_yticks([-0.6, 0, 1, 2])
    ax.set_yticklabels(["weights", "fp32", "fp16", "bf16"])
    ax.set_xlabel("magnitude (log)")
    ax.set_title("why fp16 needs loss scaling and bf16 does not")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "15-fp16-range.png")


# ---------------------------------------------------------------------------
# 16. Batch size → activation memory, measured on CPU (step08)
# ---------------------------------------------------------------------------
def batch_memory() -> Path:
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import resource, sys, torch, torch.nn as nn
        torch.manual_seed(0)
        b = int(sys.argv[1])
        m = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 8, 1024, batch_first=True), 4)
        x = torch.randn(b, 128, 256, requires_grad=True)
        out = m(x).pow(2).mean()
        out.backward()
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        """
    )
    batches = [1, 2, 4, 8, 16, 32]
    peaks = []
    for b in batches:
        proc = subprocess.run([sys.executable, "-c", script, str(b)],
                              capture_output=True, text=True)
        peaks.append(float(proc.stdout.strip().splitlines()[-1]))

    base = peaks[0]
    deltas = [p - base for p in peaks]
    slope, intercept = np.polyfit(batches, deltas, 1)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(batches, deltas, "-o", label="measured (peak RSS − baseline)")
    ax.plot(batches, slope * np.array(batches) + intercept, "--",
            label=f"fit: {slope:.1f} MB per sample")
    ax.set_xlabel("batch size"); ax.set_ylabel("extra memory (MB)")
    ax.set_title("activation memory grows linearly with batch")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _save(fig, "16-batch-memory.png")


# ---------------------------------------------------------------------------
# 17. Bradley-Terry preference model and the DPO loss (step13)
# ---------------------------------------------------------------------------
def bradley_terry_dpo() -> Path:
    diff = np.linspace(-6, 6, 400)
    sigma = 1 / (1 + np.exp(-diff))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(diff, sigma)
    axes[0].axhline(0.5, color="0.8", lw=0.8)
    axes[0].set_title("P(i beats j) = σ(r_i − r_j)")
    axes[0].set_xlabel("score difference"); axes[0].set_ylabel("probability")
    axes[0].grid(alpha=0.3)

    for beta in (0.1, 0.5, 1.0):
        loss = -np.log(1 / (1 + np.exp(-beta * diff)) + 1e-12)
        axes[1].plot(diff, loss, label=f"β={beta}")
    axes[1].set_ylim(0, 4)
    axes[1].set_title("DPO: −log σ(β·Δ)  (Δ = logp_w − logp_l)")
    axes[1].set_xlabel("preference margin Δ"); axes[1].legend(); axes[1].grid(alpha=0.3)
    return _save(fig, "17-bradley-terry-dpo.png")


# ---------------------------------------------------------------------------
# 18. GAE: the bias-variance knob λ (step14)
# ---------------------------------------------------------------------------
def gae_bias_variance() -> Path:
    rewards = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    values = np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    gamma = 0.99

    def gae(lam: float) -> np.ndarray:
        adv = np.zeros(len(rewards))
        last = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] - values[t]
            last = delta + gamma * lam * last
            adv[t] = last
        return adv

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    steps = np.arange(len(rewards))
    for lam in (0.0, 0.9, 1.0):
        axes[0].plot(steps, gae(lam), "-o", label=f"λ={lam}")
    axes[0].set_title("GAE(λ): how far the credit assignment reaches")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("advantage")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # bias-variance proxy: bootstrap the rewards and look at estimate spread
    rng = np.random.default_rng(SEED)
    lams = np.linspace(0, 1, 11)
    spread = []
    for lam in lams:
        samples = [gae(lam) for _ in range(200)]
        spread.append(float(np.mean(np.std(samples, axis=0))))
    axes[1].plot(lams, spread, "-o")
    axes[1].set_title("estimate spread grows with λ (illustrative)")
    axes[1].set_xlabel("λ"); axes[1].set_ylabel("std of advantage")
    axes[1].grid(alpha=0.3)
    return _save(fig, "18-gae-lambda.png")


# ---------------------------------------------------------------------------
# 19. MoE routing: temperature, top-k and load balance (step18)
# ---------------------------------------------------------------------------
def moe_routing() -> Path:
    logits = np.array([2.0, 1.0, 0.5, 0.0])
    temps = np.linspace(0.1, 3.0, 120)
    probs = []
    for t in temps:
        z = logits / t
        p = np.exp(z - z.max()); p /= p.sum()
        probs.append(p)
    probs = np.array(probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i in range(4):
        axes[0].plot(temps, probs[:, i], label=f"expert {i}")
    axes[0].set_title("router softmax vs temperature")
    axes[0].set_xlabel("temperature"); axes[0].set_ylabel("gate weight")
    axes[0].legend(fontsize=8)

    rng = np.random.default_rng(SEED)
    tokens = 2048
    base = rng.dirichlet(np.array([5, 2, 1, 1]), size=tokens)     # skewed router
    for offset, aux in zip((-0.2, 0.2), (0.0, 0.3)):
        # the aux loss penalises load: p <- p - aux * load_share, applied iteratively
        probs = base.copy()
        for _ in range(5):
            load = np.bincount(np.argmax(probs, axis=1), minlength=4) / tokens
            if aux == 0:
                break
            probs = base - aux * load
            probs = np.clip(probs, 1e-9, None)
            probs = probs / probs.sum(axis=1, keepdims=True)
        load = np.bincount(np.argmax(probs, axis=1), minlength=4).astype(float)
        share = load / tokens * 100
        axes[1].bar(np.arange(4) + offset, share, width=0.35,
                    label=f"aux={aux} (max {share.max():.0f}%)", alpha=0.85)
    axes[1].set_title("expert load share (aux loss nudges balance)")
    axes[1].set_xlabel("expert"); axes[1].set_ylabel("% of tokens")
    axes[1].legend(fontsize=8)
    return _save(fig, "19-moe-routing.png")


# ---------------------------------------------------------------------------
# 20. Discounting and memory decay (step22)
# ---------------------------------------------------------------------------
def discount_and_decay() -> Path:
    k = np.arange(0, 100)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for gamma in (0.9, 0.99):
        axes[0].plot(k, gamma ** k, label=f"γ={gamma}")
    axes[0].set_title("MDP discount: how far the future counts")
    axes[0].set_xlabel("steps ahead"); axes[0].set_ylabel("γ^k")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    days = np.linspace(0, 120, 300)
    for tau in (7, 30, 90):
        axes[1].plot(days, np.exp(-days / tau), label=f"τ={tau}d")
    axes[1].axhline(0.5, color="0.8", lw=0.8)
    axes[1].set_title("memory weight decays with age")
    axes[1].set_xlabel("days since last use"); axes[1].set_ylabel("weight")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    return _save(fig, "20-discount-decay.png")


# ---------------------------------------------------------------------------
# 21. Uniform quantisation: error grid and SNR vs bit width (step15)
# ---------------------------------------------------------------------------
def quantization_error() -> Path:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=4000)
    scale = 1.0 / 127                      # symmetric int8 over [-1, 1]
    q = np.clip(np.round(x / scale), -127, 127) * scale
    err = q - x

    bits = np.arange(2, 17)
    snr = 10 * np.log10((1.0 ** 2) / ((1.0 / (2 ** (bits - 1))) ** 2 / 12))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(err, bins=60, color="#4c78a8")
    axes[0].set_title(f"rounding error, int8 (max |e| = {np.abs(err).max():.4f})")
    axes[0].set_xlabel("quantisation error"); axes[0].set_ylabel("count")

    axes[1].plot(bits, snr, "-o")
    axes[1].set_title("signal-to-quantisation-noise vs bits (≈6 dB/bit)")
    axes[1].set_xlabel("bits"); axes[1].set_ylabel("SNR (dB)"); axes[1].grid(alpha=0.3)
    return _save(fig, "21-quantisation-error.png")


# ---------------------------------------------------------------------------
# 22. KV cache: linear memory, quadratic attention (step17)
# ---------------------------------------------------------------------------
def kv_cache_cost() -> Path:
    seq = np.array([128, 256, 512, 1024, 2048, 4096, 8192])
    layers, heads, dim, bytes_per = 4, 8, 64, 2
    kv_mb = 2 * layers * heads * dim * seq * bytes_per / 1024 ** 2
    attn = seq.astype(float) ** 2
    decode_without = seq.astype(float) ** 2          # recompute attention per new token
    decode_with = seq.astype(float)                  # one query against cached keys

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(seq, kv_mb, "-o")
    axes[0].set_title("KV cache memory grows linearly")
    axes[0].set_xlabel("context length"); axes[0].set_ylabel("KV cache (MB), bf16")
    axes[0].grid(alpha=0.3, which="both")

    axes[1].loglog(seq, decode_without / decode_without[0], "-o", label="no cache (recompute)")
    axes[1].loglog(seq, decode_with / decode_with[0], "-s", label="with cache")
    axes[1].set_title("single-step decode cost (normalised)")
    axes[1].set_xlabel("context length"); axes[1].legend(); axes[1].grid(alpha=0.3, which="both")
    return _save(fig, "22-kv-cache-cost.png")


# ---------------------------------------------------------------------------
# 23. RoPE: frequency ladder and relative-position sensitivity (step19)
# ---------------------------------------------------------------------------
def rope_frequencies() -> Path:
    dims = np.arange(0, 64, 2)
    theta = 10000 ** (-dims / 64)
    wavelength = 2 * np.pi / theta

    rel = np.arange(0, 129)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(dims, wavelength, "-o", ms=3)
    axes[0].set_title("RoPE wavelength per dimension pair (base 10000)")
    axes[0].set_xlabel("dimension index"); axes[0].set_ylabel("wavelength (positions)")
    axes[0].grid(alpha=0.3, which="both")

    for index, label in ((0, "θ=1 (period ≈ 6)"),
                         (len(theta) // 2, "θ=0.01 (period ≈ 628)"),
                         (len(theta) - 1, "θ=1e-4 (period ≈ 6e4)")):
        axes[1].plot(rel, np.cos(rel * theta[index]), label=label)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_title("cos(Δ·θ) for three frequencies: resolution vs range")
    axes[1].set_xlabel("relative distance Δ"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    return _save(fig, "23-rope-frequencies.png")


# ---------------------------------------------------------------------------
# 24. Scaling law: power law, irreducible term, fit bias (step10)
# ---------------------------------------------------------------------------
def scaling_law_fit() -> Path:
    tokens = np.logspace(18, 23, 12)
    alpha, a, c = 0.095, 4.0, 1.7
    loss = a * (tokens / 1e21) ** (-alpha) + c
    rng = np.random.default_rng(SEED)
    observed = loss * (1 + rng.normal(scale=0.01, size=loss.size))

    # naive fit assuming no irreducible term
    slope, intercept = np.polyfit(np.log(tokens), np.log(observed), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(tokens, observed, "o", label="observed (synthetic)")
    axes[0].loglog(tokens, np.exp(intercept) * tokens ** slope, "--",
                   label=f"naive log-log fit, slope {slope:.3f}")
    axes[0].loglog(tokens, loss, "-", alpha=0.6, label="true law + irreducible term")
    axes[0].set_title("power law: a straight line in log-log, until the floor")
    axes[0].set_xlabel("training tokens"); axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which="both")

    axes[1].plot(tokens, (np.exp(intercept) * tokens ** slope) / observed - 1, "-o")
    axes[1].axhline(0, color="0.8")
    axes[1].set_xscale("log")
    axes[1].set_title("naive fit is biased: residual drifts with scale")
    axes[1].set_xlabel("training tokens"); axes[1].set_ylabel("relative error")
    axes[1].grid(alpha=0.3, which="both")
    return _save(fig, "24-scaling-law-fit.png")


# ---------------------------------------------------------------------------
# 25. Bootstrap: sampling distribution and CI coverage (step16)
# ---------------------------------------------------------------------------
def bootstrap_ci() -> Path:
    rng = np.random.default_rng(SEED)
    population = rng.beta(2, 5, size=200_000)
    truth = float(population.mean())

    def coi(sample: np.ndarray, rounds: int = 2000) -> np.ndarray:
        idx = rng.integers(0, len(sample), size=(rounds, len(sample)))
        return sample[idx].mean(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample = rng.choice(population, size=30)
    means = coi(sample)
    low, high = np.percentile(means, [2.5, 97.5])
    axes[0].hist(means, bins=50, color="#4c78a8", alpha=0.85)
    for x in (low, high):
        axes[0].axvline(x, color="#d62728", ls="--")
    axes[0].axvline(truth, color="k", lw=1, label=f"truth {truth:.3f}")
    axes[0].set_title(f"bootstrap means (n=30), 95% CI [{low:.3f}, {high:.3f}]")
    axes[0].set_xlabel("mean"); axes[0].legend(fontsize=8)

    ns = [5, 10, 20, 50, 100, 200]
    coverage = []
    for n in ns:
        hits = 0
        for _ in range(200):
            s = rng.choice(population, size=n)
            lo, hi = np.percentile(coi(s, 400), [2.5, 97.5])
            hits += int(lo <= truth <= hi)
        coverage.append(hits / 200)
    axes[1].plot(ns, coverage, "-o")
    axes[1].axhline(0.95, color="#d62728", ls="--", label="nominal 95%")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0.7, 1.02)
    axes[1].set_title("empirical coverage vs sample size")
    axes[1].set_xlabel("n"); axes[1].set_ylabel("coverage"); axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    return _save(fig, "25-bootstrap-ci.png")


# ---------------------------------------------------------------------------
# 26. InfoNCE: temperature sets the penalty on hard negatives (step20)
# ---------------------------------------------------------------------------
def infonce_temperature() -> Path:
    sims = np.linspace(-1, 1, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for tau in (0.07, 0.2, 0.5):
        # positive similarity fixed at 0.8, one negative at `sims`
        pos, neg = 0.8 / tau, sims / tau
        loss = -np.log(np.exp(pos) / (np.exp(pos) + np.exp(neg)))
        axes[0].plot(sims, loss, label=f"τ={tau}")
    axes[0].set_title("InfoNCE loss vs the hardest negative")
    axes[0].set_xlabel("negative similarity"); axes[0].set_ylabel("loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    taus = np.linspace(0.05, 0.6, 120)
    grads = []
    for tau in taus:
        pos, neg = 0.8 / tau, 0.5 / tau
        p = np.exp(pos) / (np.exp(pos) + np.exp(neg))
        grads.append(abs(float((1 - p) / tau)))       # dL/d(pos similarity)
    axes[1].plot(taus, grads)
    axes[1].set_title("gradient magnitude grows as temperature shrinks")
    axes[1].set_xlabel("temperature τ"); axes[1].set_ylabel("|∂L/∂s_pos|")
    axes[1].grid(alpha=0.3)
    return _save(fig, "26-infonce-temperature.png")


# ---------------------------------------------------------------------------
# 27. BM25 saturation and RRF fusion (step21)
# ---------------------------------------------------------------------------
def bm25_rrf() -> Path:
    tf = np.arange(1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    length_ratio = 2.0          # |d| / avgdl; with 1.0 the b term cancels out
    for k1, b, label in ((1.2, 0.75, "k1=1.2 b=0.75 (default)"),
                         (2.0, 0.75, "k1=2.0 b=0.75"),
                         (1.2, 0.0, "k1=1.2 b=0 (no length norm)")):
        score = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length_ratio))
        axes[0].plot(tf, score, label=label)
    axes[0].set_title(f"BM25 saturation (|d|/avgdl = {length_ratio})")
    axes[0].set_title("BM25 term saturation: more occurrences, diminishing returns")
    axes[0].set_xlabel("term frequency"); axes[0].set_ylabel("score contribution")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    ranks = np.arange(1, 21)
    for k in (10, 60, 100):
        axes[1].plot(ranks, 1 / (k + ranks), "-o", ms=3, label=f"k={k}")
    axes[1].set_yscale("log")
    axes[1].set_title("RRF: 1/(k+rank) flattens the head of each ranking")
    axes[1].set_xlabel("rank"); axes[1].set_ylabel("contribution")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which="both")
    return _save(fig, "27-bm25-rrf.png")


FIGURES = {
    "landscape": loss_landscape,
    "attention": attention_geometry,
    "lowrank": low_rank,
    "entropy": entropy_temperature,
    "conv": convolution_geometry,
    "norm": normalization_geometry,
    "attn_entropy": attention_entropy,
    "ddp": ddp_scaling,
    "corpus": corpus_zipf,
    "mlp": mlp_decision_boundary,
    "attn_mem": attention_memory,
    "toklen": token_lengths,
    "membudget": memory_budget,
    "gradcheck": gradient_check,
    "fp16": fp16_range,
    "batchmem": batch_memory,
    "dpo": bradley_terry_dpo,
    "gae": gae_bias_variance,
    "moe": moe_routing,
    "decay": discount_and_decay,
    "quant": quantization_error,
    "kvcache": kv_cache_cost,
    "ropefreq": rope_frequencies,
    "scaling": scaling_law_fit,
    "bootstrap": bootstrap_ci,
    "infonce": infonce_temperature,
    "bm25": bm25_rrf,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="generate math figures")
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    names = [args.only] if args.only else list(FIGURES)
    for name in names:
        if name not in FIGURES:
            raise SystemExit(f"unknown figure: {name}")
        print(f"[figure] {FIGURES[name]()}")


if __name__ == "__main__":
    main()
