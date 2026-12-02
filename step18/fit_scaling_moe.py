#!/usr/bin/env python3
"""Step 18: fit L(D) = L∞ + a·D^(−α) per model and locate the crossover.

Follows the Step 10 recipe (grid α, linear least squares for the remaining two
parameters) because it needs no new dependency and stays inspectable. With 4
points a bootstrap CI would be meaningless, so this reports the point estimate,
R² and RMSE only.

Usage:
    python fit_scaling_moe.py --runs results/scaling_1.1M.json results/scaling_4.4M.json \
        --out results/scaling_fit.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_run(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text())
    tokens = payload["data"]["train_tokens"]
    return {
        "run": str(path),
        "name": Path(path).stem.replace("scaling_", ""),
        "tokens": tokens,
        "tokens_per_param": payload["budget"]["tokens_per_param"],
        "dense": payload["final"]["dense"]["val_loss"],
        "moe": payload["final"]["moe"]["val_loss"],
        "paired_delta": payload.get("paired", {}).get("mean_delta"),
        "paired_ci95": payload.get("paired", {}).get("ci95"),
        "paired_verdict": payload.get("paired", {}).get("verdict"),
    }


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def _linear_fit(x: list[float], y: list[float]) -> tuple[float, float, float, float]:
    """Least squares y = c + m·x. Returns (c, m, r2, rmse)."""
    n = len(x)
    mean_x, mean_y = sum(x) / n, sum(y) / n
    sxx = sum((xi - mean_x) ** 2 for xi in x)
    if sxx == 0:
        return mean_y, 0.0, 0.0, 0.0
    sxy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    m = sxy / sxx
    c = mean_y - m * mean_x
    residuals = [yi - (c + m * xi) for xi, yi in zip(x, y)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((yi - mean_y) ** 2 for yi in y)
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    rmse = math.sqrt(ss_res / n)
    return c, m, r2, rmse


def fit_power_law(tokens: list[int], losses: list[float],
                  grid_step: float = 0.01, alpha_max: float = 2.0) -> dict:
    """Grid α, solve (L∞, a) by linear least squares, keep best R².

    Constraints: a > 0 (loss must fall with data), L∞ ≥ 0 and L∞ ≤ min(loss).
    """
    best = None
    alpha = grid_step
    while alpha <= alpha_max + 1e-9:
        x = [d ** (-alpha) for d in tokens]
        c, m, r2, rmse = _linear_fit(x, losses)
        if m > 0 and 0 <= c <= min(losses):
            candidate = {"alpha": round(alpha, 4), "a": m, "linf": c,
                         "r2": r2, "rmse": rmse}
            if best is None or candidate["r2"] > best["r2"]:
                best = candidate
        alpha += grid_step
    if best is None:
        return {"error": "no feasible fit under a>0, 0<=Linf<=min(loss)"}
    best["a"] = round(best["a"], 4)
    best["linf"] = round(best["linf"], 4)
    best["r2"] = round(best["r2"], 6)
    best["rmse"] = round(best["rmse"], 6)
    return best


def curve(fit: dict, tokens: float) -> float:
    return fit["linf"] + fit["a"] * tokens ** (-fit["alpha"])


def find_crossover(dense_fit: dict, moe_fit: dict,
                   lo: float, hi: float, iterations: int = 200) -> float | None:
    """Bisection on L_dense(D) − L_moe(D). None if no sign change."""
    def gap(d: float) -> float:
        return curve(dense_fit, d) - curve(moe_fit, d)

    lo, hi = max(lo, 1.0), max(hi, 2.0)
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        return None
    for _ in range(iterations):
        mid = math.sqrt(lo * hi)
        g_mid = gap(mid)
        if g_lo * g_mid <= 0:
            hi, g_hi = mid, g_mid
        else:
            lo, g_lo = mid, g_mid
    return math.sqrt(lo * hi)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="fit L(D) and find the MoE/dense crossover")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=str(HERE / "results" / "scaling_fit.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    points = sorted((load_run(path) for path in args.runs), key=lambda p: p["tokens"])
    if len(points) < 2:
        raise SystemExit("need at least 2 points to compare")

    tokens = [p["tokens"] for p in points]
    # L(D) = Linf + a·D^-α has three parameters; with fewer than 3 points the fit is
    # exact by construction (R²=1) and tells you nothing.
    if len(points) >= 3:
        dense_fit = fit_power_law(tokens, [p["dense"] for p in points])
        moe_fit = fit_power_law(tokens, [p["moe"] for p in points])
    else:
        dense_fit = {"error": "need >=3 points for a 3-parameter fit"}
        moe_fit = {"error": "need >=3 points for a 3-parameter fit"}

    crossover = None
    if "error" not in dense_fit and "error" not in moe_fit:
        crossover = find_crossover(dense_fit, moe_fit, min(tokens) / 10, max(tokens) * 10)

    payload = {
        "points": points,
        "fit": {"dense": dense_fit, "moe": moe_fit},
        "crossover_tokens": round(crossover, 1) if crossover else None,
        "crossover_note": (
            "no sign change in [D_min/10, D_max*10]: the curves do not cross inside the "
            "fitted range" if crossover is None else "solved by bisection"
        ),
        "gaps": [
            {"tokens": p["tokens"], "tokens_per_param": p["tokens_per_param"],
             "delta_moe_minus_dense": round(p["moe"] - p["dense"], 4)}
            for p in points
        ],
        "caveat": "2-4 points cannot support a confidence interval; treat as a point estimate",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"{'point':>7} {'tokens':>10} {'t/p':>6} {'dense':>8} {'moe':>8} {'delta':>8}")
    for point, gap in zip(points, payload["gaps"]):
        print(f"{point['name']:>7} {gap['tokens']:>10,} {gap['tokens_per_param']:>6} "
              f"{point['dense']:>8.4f} {point['moe']:>8.4f} "
              f"{gap['delta_moe_minus_dense']:>8.4f}")
    print(f"\ndense: a={dense_fit.get('a')} alpha={dense_fit.get('alpha')} "
          f"Linf={dense_fit.get('linf')} R²={dense_fit.get('r2')}")
    print(f"moe:   a={moe_fit.get('a')} alpha={moe_fit.get('alpha')} "
          f"Linf={moe_fit.get('linf')} R²={moe_fit.get('r2')}")
    print(f"crossover: {payload['crossover_tokens']} tokens "
          f"({payload['crossover_note']})")
    print(f"\nresults → {out}")


if __name__ == "__main__":
    main()
