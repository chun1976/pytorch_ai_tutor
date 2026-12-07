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


FIGURES = {
    "landscape": loss_landscape,
    "attention": attention_geometry,
    "lowrank": low_rank,
    "entropy": entropy_temperature,
    "conv": convolution_geometry,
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
