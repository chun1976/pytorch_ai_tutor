#!/usr/bin/env python3
"""fit_scaling_law.py — Fit power-law scaling model L(N, D) = a*N^(-alpha) + b*D^(-beta) + L_inf.

输入：scaling_laws_lm.json（由 scaling_laws_lm.py 生成）
输出：results/fit.json — 拟合参数、R²、RMSE、compute-optimal 点

算法：
- 对 alpha, beta 在 [0.05, 0.95] 范围以 0.02 为步长网格搜索
- 对每对 (alpha, beta)，用 numpy 线性最小二乘求解 a, b, L_inf
- 拒绝 a<=0 或 b<=0 的点
- 选择使原始 loss 空间 RMSE 最小的参数
- 额外报告 log-space R²（当 L_inf_floor 稳定时）
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path("results")


def fit_power_law(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """拟合 L(N, D) = a*N^(-alpha) + b*D^(-beta) + L_inf。

    Args:
        results: scaling_laws_lm.json 中的结果列表

    Returns:
        拟合结果 dict
    """
    if len(results) < 2:
        raise ValueError(
            f"Need at least 2 data points for fitting (got {len(results)}). "
            "Run `scaling_laws_lm.py --config default` first."
        )

    N = np.array([r["param_count"] for r in results], dtype=float)
    D = np.array([r["train_tokens"] for r in results], dtype=float)
    L = np.array([r["best_val_loss"] for r in results], dtype=float)

    # 过滤无效点
    valid = (N > 0) & (D > 0) & (L > 0)
    N, D, L = N[valid], D[valid], L[valid]

    if len(L) < 2:
        raise ValueError("Not enough valid data points after filtering")

    alpha_range = np.arange(0.05, 1.01, 0.02)
    beta_range = np.arange(0.05, 1.01, 0.02)

    best_score = float("inf")
    best_params: dict[str, Any] = {}
    all_predictions: list[float] = []
    all_actuals: list[float] = []
    log_r2 = None

    print(f"[fit_scaling_law] Grid search: {len(alpha_range)} × {len(beta_range)} = "
          f"{len(alpha_range)*len(beta_range)} combinations")

    for alpha in alpha_range:
        for beta in beta_range:
            # 构造设计矩阵：[N^(-alpha), D^(-beta), 1] → L
            X = np.column_stack([
                N ** (-alpha),
                D ** (-beta),
                np.ones(len(N)),
            ])
            y = L

            try:
                # 线性最小二乘
                coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
                a, b, L_inf = coeffs
            except np.linalg.LinAlgError:
                continue

            # 物理合理性：a>0, b>0, L_inf>=0（损失不可能为负）
            if a <= 0 or b <= 0 or L_inf < 0:
                continue

            # 预测
            L_pred = a * N ** (-alpha) + b * D ** (-beta) + L_inf
            if np.any(L_pred <= 0):
                continue
            residuals_arr = L - L_pred
            # 在 log 空间评估，避免高损失点主导
            rmse = math.sqrt(np.mean(
                (np.log(L) - np.log(L_pred)) ** 2
            ))

            if rmse < best_score:
                best_score = rmse
                best_params = {
                    "alpha": round(float(alpha), 4),
                    "beta": round(float(beta), 4),
                    "a": round(float(a), 8),
                    "b": round(float(b), 8),
                    "L_inf": round(float(L_inf), 8),
                }
                all_predictions = L_pred.tolist()
                all_actuals = L.tolist()

    if not best_params:
        # 回退：固定 L_inf=0，只拟合 a、b
        X = np.column_stack([N ** (-0.3), D ** (-0.3)])
        (a, b), *_ = np.linalg.lstsq(X, L, rcond=None)
        if a > 0 and b > 0:
            L_pred = a * N ** (-0.3) + b * D ** (-0.3)
            best_params = {
                "alpha": 0.3, "beta": 0.3,
                "a": round(float(a), 8), "b": round(float(b), 8),
                "L_inf": 0.0,
            }
            all_predictions = L_pred.tolist()
            all_actuals = L.tolist()
        else:
            raise RuntimeError("No physically valid fit found")

    best_rmse = math.sqrt(
        np.mean((np.array(all_actuals) - np.array(all_predictions)) ** 2)
    )

    # 计算 log-space R²（仅在 L_pred > 0 时）
    pred_arr = np.array(all_predictions)
    actual_arr = np.array(all_actuals)
    mask_pos = pred_arr > 0
    if mask_pos.sum() >= 3:
        log_pred = np.log(pred_arr[mask_pos])
        log_actual = np.log(actual_arr[mask_pos])
        ss_res = np.sum((log_actual - log_pred) ** 2)
        ss_tot = np.sum((log_actual - np.mean(log_actual)) ** 2)
        log_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    else:
        log_r2 = None

    # Compute-optimal: for each C in [1e11, 1e12, 1e13, 1e14],
    # minimize L(N, C/(6N)) over log-spaced N
    compute_optimal = []
    for C_log in [11, 12, 13, 14]:
        C = 10 ** C_log
        N_candidates = np.logspace(4, 10, 300)
        D_candidates = C / (6 * N_candidates)
        L_candidates = (
            best_params["a"] * N_candidates ** (-best_params["alpha"])
            + best_params["b"] * D_candidates ** (-best_params["beta"])
            + best_params["L_inf"]
        )
        best_idx = int(np.argmin(L_candidates))
        compute_optimal.append({
            "C": int(C),
            "N_star": int(round(float(N_candidates[best_idx]))),
            "D_star": int(round(float(D_candidates[best_idx]))),
            "L_optimal": round(float(L_candidates[best_idx]), 6),
        })
        print(f"  C={C:.0e}: N*={compute_optimal[-1]['N_star']:,}, "
              f"D*={compute_optimal[-1]['D_star']:,}, "
              f"L*={compute_optimal[-1]['L_optimal']:.4f}")

    # Per-point predicted vs actual
    point_fit = [
        {"actual": round(float(actual_arr[i]), 4),
         "predicted": round(float(pred_arr[i]), 4),
         "residual": round(float(actual_arr[i] - pred_arr[i]), 4)}
        for i in range(len(actual_arr))
    ]

    output = {
        "n_points": int(len(L)),
        "alpha": best_params["alpha"],
        "beta": best_params["beta"],
        "a": best_params["a"],
        "b": best_params["b"],
        "L_inf": best_params["L_inf"],
        "rmse_raw": round(best_rmse, 6),
        "r2_log_space": round(log_r2, 4) if log_r2 is not None else None,
        "compute_optimal": compute_optimal,
        "point_fit": point_fit,
    }
    return output


def plot_fit(results: list[dict[str, Any]], fit: dict[str, Any]) -> None:
    """绘制拟合曲线（matplotlib optional）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[fit_scaling_law] matplotlib not available, skipping plot")
        return

    N = np.array([r["param_count"] for r in results], dtype=float)
    D = np.array([r["train_tokens"] for r in results], dtype=float)
    L = np.array([r["best_val_loss"] for r in results], dtype=float)
    valid = (N > 0) & (D > 0) & (L > 0)
    N, D, L = N[valid], D[valid], L[valid]

    if len(L) < 2:
        print("[fit_scaling_law] Too few points for plot")
        return

    # 预测曲面（简化：固定 D 为中位数，变化 N）
    D_median = float(np.median(D))
    N_grid = np.logspace(math.log10(N.min()), math.log10(N.max()), 100)
    L_pred_N = (
        fit["a"] * N_grid ** (-fit["alpha"])
        + fit["b"] * D_median ** (-fit["beta"])
        + fit["L_inf"]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(N, L, c=D, cmap="viridis", s=60, alpha=0.8, label="Data points")
    ax.plot(N_grid, L_pred_N, "r-", lw=2, label=f"Fit (D={D_median:.0e})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Parameter Count N")
    ax.set_ylabel("Best Val Loss L")
    ax.set_title(f"Scaling Law Fit: L = {fit['a']:.2e}·N^(-{fit['alpha']:.2f}) "
                 f"+ {fit['b']:.2e}·D^(-{fit['beta']:.2f}) + {fit['L_inf']:.4f}")
    ax.legend()
    plt.colorbar(sc, ax=ax, label="Train Tokens D")
    ax.grid(True, alpha=0.3)

    out_path = RESULTS_DIR / "fit_scaling_law.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[fit_scaling_law] Plot saved to {out_path}")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit power-law scaling model to LM scaling experiment results"
    )
    parser.add_argument(
        "--input", type=str, default=str(RESULTS_DIR / "scaling_laws_lm.json"),
        help="Path to scaling_laws_lm.json",
    )
    parser.add_argument(
        "--output", type=str, default=str(RESULTS_DIR / "fit.json"),
        help="Output path for fit results",
    )
    parser.add_argument("--plot", action="store_true", help="Generate fit plot")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[fit_scaling_law] Error: input file not found: {input_path}")
        return

    with open(input_path) as f:
        results = json.load(f)

    print(f"[fit_scaling_law] Loaded {len(results)} data points from {input_path}")

    if len(results) < 2:
        print(
            f"[fit_scaling_law] Need at least 2 data points, got {len(results)}.\n"
            "  The minimal preset only produces 1 point. Run:\n"
            "    python scaling_laws_lm.py --config default --epochs 3\n"
            "  then re-run this script. Skipping fit (exit 0)."
        )
        return

    fit = fit_power_law(results)

    # Save output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(fit, f, indent=2)
    print(f"[fit_scaling_law] Fit saved to {out_path}")

    print(f"\n{'='*60}")
    print(f"FIT RESULTS")
    print(f"{'='*60}")
    print(f"  N points:      {fit['n_points']}")
    print(f"  alpha:         {fit['alpha']:.4f}")
    print(f"  beta:          {fit['beta']:.4f}")
    print(f"  a:             {fit['a']:.6e}")
    print(f"  b:             {fit['b']:.6e}")
    print(f"  L_inf:         {fit['L_inf']:.6f}")
    print(f"  RMSE (raw):    {fit['rmse_raw']:.6f}")
    print(f"  R² (log-space):{fit.get('r2_log_space', 'N/A')}")
    print(f"{'='*60}")

    if args.plot:
        try:
            plot_fit(results, fit)
        except Exception as e:
            print(f"[fit_scaling_law] Plot skipped: {e}")

    print("\nDone!")


if __name__ == "__main__":
    main()
