"""Holdout mean and 95% CI for a fixed threshold policy."""
from __future__ import annotations

from typing import Any

import numpy as np

import lifecycle as tl


def _t_crit_95(df: int) -> float:
    # Two-sided 95% critical values for small df; large df -> 1.96.
    table = {
        1: 12.706, 2: 4.303, 5: 2.571, 10: 2.228, 20: 2.086, 30: 2.042,
        40: 2.021, 60: 2.000, 120: 1.980,
    }
    if df >= 200:
        return 1.972
    if df in table:
        return table[df]
    keys = sorted(table)
    for k in keys:
        if df <= k:
            return table[k]
    return 1.972


def _ci_halfwidth(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n <= 1:
        return 0.0
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    return float(_t_crit_95(n - 1) * se)



def _evaluate_episodes(
    cfg: tl.LifecycleConfig,
    params: tl.PolicyParams,
    *,
    base_seed: int,
    episodes: int,
    weights: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    returns: list[float] = []
    reported: list[float] = []
    lrs: list[float] = []
    risks: list[float] = []
    costs: list[float] = []
    lccs: list[float] = []
    min_fs: list[float] = []
    feasibles: list[float] = []
    for i in range(int(episodes)):
        ep = tl.simulate_episode(cfg, params, seed=int(base_seed + i * 10007))
        returns.append(float(ep.return_value))
        lrs.append(float(ep.lr))
        risks.append(float(ep.risk))
        costs.append(float(ep.npv))
        lccs.append(float(ep.lcc))
        min_fs.append(float(ep.min_f))
        feasibles.append(1.0 if ep.feasible else 0.0)
        # Return plotted in ablation/uncertainty tables is the same normalized
        # objective CEM/GA/PSO actually optimize, not the unscaled raw mix.
        reported.append(float(ep.return_value))
    return {
        "return_norm": np.asarray(reported, dtype=float),
        "return": np.asarray(returns, dtype=float),
        "lr": np.asarray(lrs, dtype=float),
        "risk": np.asarray(risks, dtype=float),
        "cost": np.asarray(costs, dtype=float),
        "lcc": np.asarray(lccs, dtype=float),
        "min_f": np.asarray(min_fs, dtype=float),
        "feasible": np.asarray(feasibles, dtype=float),
    }


def _summarize(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "ci_halfwidth": _ci_halfwidth(arr),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": float(arr.size),
    }


def evaluate_policy_uncertainty(
    cfg: tl.LifecycleConfig,
    params: tl.PolicyParams,
    *,
    base_seed: int,
    episodes: int,
    weights: tuple[float, float, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    if weights is None:
        weights = (float(cfg.w_lr), float(cfg.w_risk), float(cfg.w_cost))
    samples = _evaluate_episodes(
        cfg,
        params,
        base_seed=int(base_seed),
        episodes=int(episodes),
        weights=weights,
    )
    stats = {key: _summarize(values) for key, values in samples.items()}
    return samples, stats


def holdout_with_uncertainty(
    cfg: tl.LifecycleConfig,
    params: tl.PolicyParams,
    *,
    base_seed: int,
    episodes: int,
) -> dict[str, Any]:
    samples, stats = evaluate_policy_uncertainty(
        cfg,
        params,
        base_seed=int(base_seed),
        episodes=int(episodes),
    )
    return {
        "return": stats["return"]["mean"],
        "lr": stats["lr"]["mean"],
        "risk": stats["risk"]["mean"],
        "lcc": stats["lcc"]["mean"],
        "npv": stats["cost"]["mean"],
        "min_f": stats["min_f"]["mean"],
        "feasible_frac": stats["feasible"]["mean"],
        "reported_return": stats["return"]["mean"],
        "uncertainty": {
            "episodes": int(episodes),
            "ci_level": 0.95,
            "ci_type": "two_sided_t_halfwidth",
            "eval_base_seed": int(base_seed),
            "return": stats["return"],
            "reported_return": stats["return"],
            "lr": stats["lr"],
            "risk": stats["risk"],
            "lcc": stats["lcc"],
            "npv": stats["cost"],
            "min_f": stats["min_f"],
            "feasible_frac": stats["feasible"],
        },
    }


def _fmt(mean: float, hw: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} ± {hw:.{digits}f}"
