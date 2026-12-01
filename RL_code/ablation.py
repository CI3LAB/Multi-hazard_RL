from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager

import lifecycle as tl

# ---------------------------
# Centralized plot font config
# Tune all figure text sizes here.
# ---------------------------
_PLOT_FONT: dict[str, float] = {
    # Metric panel fonts
    "metric_title": 34.0,
    "metric_axis": 33.0,
    "metric_ticks": 29.0,
    "metric_value": 27.0,
    # Convergence fonts
    "conv_title": 21.0,
    "conv_axis": 18.0,
    "conv_ticks": 16.0,
    "conv_legend": 16.0,
    # Tradeoff fonts
    "trade_title": 32.0,
    "trade_axis": 31.0,
    "trade_ticks": 28.0,
    "trade_label": 26.0,
    "trade_legend": 26.0,
    "trade_legend_title": 26.0,
    "trade_bubble_legend": 25.0,
    "trade_bubble_legend_title": 25.0,
    "trade_cbar_label": 28.0,
    "trade_cbar_ticks": 26.0,
    "trade_footer": 26.0,
}

# Muted fills with restrained academic hatch patterns.
_BAR_COLORS: list[str] = [
    "#6F8FBF",
    "#79AFC4",
    "#98C7A3",
    "#E5D48F",
    "#D78895",
    "#A996D2",
    "#C79E74",
]
_BAR_HATCHES: list[str] = [
    "////",
    "\\\\\\\\",
    "----",
    "||||",
    "xxxx",
    "....",
    "++",
]
_BAR_EDGE = "#222222"
_BAR_STEP = 1.00
_BAR_WIDTH = 0.68

_TIMES_NEW_ROMAN = Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf")
if _TIMES_NEW_ROMAN.exists():
    font_manager.fontManager.addfont(str(_TIMES_NEW_ROMAN))
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10.0,
        "hatch.linewidth": 0.7,
        "savefig.dpi": 300,
    }
)


def _font(name: str) -> float:
    return float(_PLOT_FONT[name])


def _apply_full_frame(ax: Any, *, linewidth: float = 0.9, color: str = "#333333") -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(float(linewidth))
        ax.spines[side].set_color(color)


def _plain_log_tick(value: float, _pos: int | None = None) -> str:
    value = float(value)
    if value <= 0.0:
        return ""
    if value >= 10.0:
        if abs(value - round(value)) < 1.0e-6:
            return str(int(round(value)))
        return f"{value:.0f}"
    if value >= 1.0:
        return f"{value:.0f}" if abs(value - round(value)) < 1.0e-6 else f"{value:.1f}"
    return f"{value:.1g}"


def _format_metric_yaxis(ax: Any, axis_spec: dict[str, Any]) -> None:
    ticks = axis_spec.get("ticks")
    if ticks is not None:
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_minor_locator(mticker.NullLocator())

    scale = str(axis_spec["scale"])
    if scale == "log":
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_plain_log_tick))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    elif scale == "symlog":
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(
                lambda value, _pos: f"{value:.0f}" if abs(value) >= 1.0 else f"{value:g}"
            )
        )
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def _display_variant_name(name: str) -> str:
    name_map = {
        "baseline_full": "Default",
        "no_risk_term": "No risk",
        "no_resilience_term": "No resilience",
        "no_cost_term": "No cost",
        "no_pre_reinforcement": "No pre-reinforcement",
        "no_maintenance": "No maintenance",
        "no_repair": "No repair",
        "baseline_equal": "Equal\nweights",
        "cost_oriented": "Cost\noriented",
        "risk_oriented": "Risk\noriented",
        "resilience_oriented": "Resilience\noriented",
        "case1_baseline": "Default",
    }
    return name_map.get(str(name), str(name))


def _variants(base: tl.LifecycleConfig) -> list[dict[str, Any]]:
    return [
        {
            "name": "baseline_full",
            "desc": "Full objective and full intervention modules.",
            "cfg": base,
        },
        {
            "name": "no_risk_term",
            "desc": "Remove risk term from reward and re-balance to w=(resilience, cost, risk)=(0.50, 0.50, 0.00).",
            "cfg": replace(base, w_lr=0.5, w_risk=0.0, w_cost=0.5),
        },
        {
            "name": "no_resilience_term",
            "desc": "Remove resilience-loss term from reward and re-balance to w=(resilience, cost, risk)=(0.00, 0.50, 0.50).",
            "cfg": replace(base, w_lr=0.0, w_risk=0.5, w_cost=0.5),
        },
        {
            "name": "no_cost_term",
            "desc": "Remove cost term from reward.",
            "cfg": replace(base, w_lr=0.5, w_risk=0.5, w_cost=0.0),
        },
        {
            "name": "no_pre_reinforcement",
            "desc": "Disable pre-reinforcement damage reduction and pre-cost differentiation.",
            "cfg": replace(
                base,
                pre_cost_options=(5.0, 5.0, 5.0),
                pre_f0_options=(1.0, 1.0, 1.0),
                pre_fcrit_multipliers=(1.0, 1.0, 1.0),
                pre_hazard_damage_multipliers=(1.0, 1.0, 1.0),
                pre_deterioration_multipliers=(1.0, 1.0, 1.0),
            ),
        },
        {
            "name": "no_maintenance",
            "desc": "Disable periodic maintenance actions throughout the lifecycle.",
            "cfg": replace(
                base,
                maintenance_interval_years=0,
            ),
        },
        {
            "name": "no_repair",
            "desc": "Disable post-disaster repair recovery and repair cost actions.",
            "cfg": replace(
                base,
                repair_costs=(0.0, 0.0, 0.0),
                repair_recovery_deltas=(0.0, 0.0, 0.0),
                repair_recovery_rate_per_year=0.0,
                repair_durations_years=(0.0, 0.0, 0.0),
            ),
        },
    ]


def _safe_ref(value: Any) -> float:
    ref = abs(float(value))
    if not np.isfinite(ref) or ref <= 1.0e-12:
        return 1.0
    return ref


def _reported_return_from_terms(metrics: dict[str, Any], cfg: dict[str, Any]) -> float:
    """Normalized scalarisation used by CEM training (Eq. 16)."""
    w_lr = float(cfg.get("w_lr", 1.0 / 3.0))
    w_risk = float(cfg.get("w_risk", 1.0 / 3.0))
    w_cost = float(cfg.get("w_cost", 1.0 / 3.0))
    lr = float(metrics["lr"])
    risk = float(metrics["risk"])
    cost_metric = str(cfg.get("objective_cost_metric", "npv")).strip().lower()
    cost = float(metrics.get("npv" if cost_metric == "npv" else "lcc", metrics.get("npv", metrics.get("lcc", 0.0))))
    mode = str(cfg.get("objective_normalization", "reference")).strip().lower()
    if mode in {"reference", "ref", "normalized", "normalised"}:
        lr /= _safe_ref(cfg.get("lr_ref", 1.0))
        risk /= _safe_ref(cfg.get("risk_ref", 1.0))
        cost /= _safe_ref(cfg.get("cost_ref", 1.0))
    return float(-(w_lr * lr + w_risk * risk + w_cost * cost))


def _ensure_reported_return(record: dict[str, Any]) -> None:
    cfg = record.get("cfg", {})
    if not isinstance(cfg, dict):
        cfg = {}
    for key in ("best_eval_train", "best_eval_holdout"):
        metrics = record.get(key)
        if not isinstance(metrics, dict):
            continue
        if "return" in metrics:
            metrics["reported_return"] = float(metrics["return"])
        else:
            metrics["reported_return"] = _reported_return_from_terms(metrics, cfg)


def _global_lr_scale(records: list[dict[str, Any]]) -> dict[str, Any]:
    lr_all = np.array(
        [float(r["best_eval_holdout"]["lr"]) for r in records],
        dtype=float,
    )
    lr_min = float(np.min(lr_all))
    sorted_lr = np.sort(lr_all)
    raw_lr_max = float(sorted_lr[-1])
    second_largest = float(sorted_lr[-2]) if sorted_lr.size >= 2 else raw_lr_max
    # A catastrophic no-repair outcome can be several times larger than all
    # other cases. Cap that outlier at the smallest bubble, preserving the
    # visually informative proportional differences among the normal cases.
    lr_max = second_largest if raw_lr_max > 3.0 * max(second_largest, 1.0e-12) else raw_lr_max
    lr_refs = np.array([lr_min, float(np.median(np.clip(lr_all, lr_min, lr_max))), lr_max], dtype=float)
    return {
        "lr_min": lr_min,
        "lr_max": lr_max,
        "lr_refs": lr_refs,
        "size_min": 120.0,
        "size_span": 420.0,
    }


def _bubble_sizes_from_lr(lr_values: np.ndarray, scale: dict[str, Any]) -> np.ndarray:
    lr_values = np.asarray(lr_values, dtype=float)
    lr_min = float(scale["lr_min"])
    lr_max = float(scale["lr_max"])
    size_min = float(scale["size_min"])
    size_span = float(scale["size_span"])
    if lr_max - lr_min <= 1.0e-12:
        return np.full_like(lr_values, size_min + 0.5 * size_span)
    clipped_lr = np.clip(lr_values, lr_min, lr_max)
    return size_min + size_span * (lr_max - clipped_lr) / (lr_max - lr_min)


def _metric_value(record: dict[str, Any], metric_key: str) -> float:
    metrics = record["best_eval_holdout"]
    if metric_key == "reported_return":
        if "reported_return" not in metrics:
            _ensure_reported_return(record)
        return float(record["best_eval_holdout"]["reported_return"])
    return float(metrics[metric_key])


def _metric_axis_spec(metric_key: str, vals: np.ndarray) -> dict[str, Any]:
    vals = np.asarray(vals, dtype=float)
    if metric_key == "reported_return":
        return {
            "scale": "symlog",
            "scale_kwargs": {"linthresh": 1.0, "linscale": 1.0, "base": 10},
            "ymin": -200.0,
            "ymax": 0.0,
            "label_suffix": " symlog",
            "ticks": [-150.0, -50.0, -10.0, -5.0, -3.0, -1.0, 0.0],
        }

    if metric_key in {"lcc", "npv"}:
        vmax = float(np.nanmax(vals)) if vals.size else 80.0
        if not math.isfinite(vmax) or vmax <= 0.0:
            vmax = 80.0
        hi = vmax * 1.22
        step = 20.0 if hi > 60.0 else 10.0
        ymax = float(math.ceil(hi / step) * step)
        ticks = list(np.arange(0.0, ymax + 0.5 * step, step, dtype=float))
        return {
            "scale": "linear",
            "scale_kwargs": {},
            "ymin": 0.0,
            "ymax": ymax,
            "label_suffix": "",
            "ticks": ticks,
        }

    positive = vals[vals > 0.0]
    if positive.size == 0:
        return {
            "scale": "linear",
            "scale_kwargs": {},
            "ymin": 0.0,
            "ymax": 1.0,
            "label_suffix": "",
        }

    if metric_key == "lr":
        return {
            "scale": "log",
            "scale_kwargs": {"base": 10},
            "ymin": 2.0,
            "ymax": 200.0,
            "label_suffix": " log",
            "ticks": [2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0],
        }
    if metric_key == "risk":
        return {
            "scale": "log",
            "scale_kwargs": {"base": 10},
            "ymin": 1.0,
            "ymax": 2000.0,
            "label_suffix": " log",
            "ticks": [1.0, 10.0, 100.0, 1000.0],
        }

    vmin = float(np.min(positive))
    vmax = float(np.max(vals))
    return {
        "scale": "log",
        "scale_kwargs": {"base": 10},
        "ymin": max(vmin / 1.8, 1.0e-3),
        "ymax": max(vmax * 1.8, vmin * 2.0),
        "label_suffix": " log",
    }


def _annotation_style_for_metric(metric_key: str, value: float) -> tuple[int, str]:
    if metric_key == "reported_return":
        return (-8, "top") if value <= 0.0 else (8, "bottom")
    return (8, "bottom")


def _metric_annotation_override(
    metric_key: str,
    variant_name: str,
    *,
    panel_kind: str,
) -> dict[str, Any] | None:
    if metric_key == "reported_return" and variant_name == "no_repair":
        return {"xytext": (-48, 8), "ha": "right", "va": "bottom"}
    if metric_key in {"lcc", "npv"}:
        if panel_kind == "single":
            overrides = {
                "baseline_full": {"xytext": (-28, 12), "ha": "center", "va": "bottom"},
                "no_risk_term": {"xytext": (-12, 28), "ha": "center", "va": "bottom"},
                "no_resilience_term": {"xytext": (20, 14), "ha": "center", "va": "bottom"},
                "no_cost_term": {"xytext": (0, 12), "ha": "center", "va": "bottom"},
                "no_pre_reinforcement": {"xytext": (0, 24), "ha": "center", "va": "bottom"},
                "no_maintenance": {"xytext": (16, 12), "ha": "center", "va": "bottom"},
                "no_repair": {"xytext": (0, 8), "ha": "center", "va": "bottom"},
            }
            return overrides.get(variant_name)
        if panel_kind == "grid":
            overrides = {
                "baseline_full": {"xytext": (-10, 5), "ha": "center", "va": "bottom"},
                "no_risk_term": {"xytext": (-4, 13), "ha": "center", "va": "bottom"},
                "no_resilience_term": {"xytext": (10, 5), "ha": "center", "va": "bottom"},
                "no_pre_reinforcement": {"xytext": (0, 12), "ha": "center", "va": "bottom"},
                "no_repair": {"xytext": (0, 5), "ha": "center", "va": "bottom"},
            }
            return overrides.get(variant_name)
    return None

def _plot_one_metric_bar(
    records: list[dict[str, Any]],
    *,
    metric_key: str,
    metric_ylabel: str,
    higher_better: bool,
    out_path: Path,
) -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    names = [r["name"] for r in records]
    labels = []
    for n in names:
        txt = _display_variant_name(n)
        txt = txt.replace(" No ", "\nNo ")
        labels.append(txt)
    x = np.arange(len(names), dtype=float) * _BAR_STEP
    fig, ax = plt.subplots(figsize=(16.0, 9.8))
    vals = np.array([_metric_value(r, metric_key) for r in records], dtype=float)
    bars = ax.bar(
        x,
        vals,
        width=_BAR_WIDTH,
        color=[_BAR_COLORS[i % len(_BAR_COLORS)] for i in range(len(vals))],
        edgecolor=_BAR_EDGE,
        linewidth=0.95,
        alpha=0.96,
        zorder=3,
    )
    for i, b in enumerate(bars):
        b.set_hatch(_BAR_HATCHES[i % len(_BAR_HATCHES)])
    ax.set_facecolor("#F7F7F7")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=14, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="both", labelsize=_font("metric_ticks"))
    ax.tick_params(axis="x", pad=8)
    axis_spec = _metric_axis_spec(metric_key, vals)
    ax.set_yscale(axis_spec["scale"], **axis_spec["scale_kwargs"])
    ax.set_ylim(float(axis_spec["ymin"]), float(axis_spec["ymax"]))
    _format_metric_yaxis(ax, axis_spec)
    ax.set_ylabel(metric_ylabel + str(axis_spec["label_suffix"]), fontsize=_font("metric_axis"))
    ax.grid(True, axis="y", which="major", linestyle="--", linewidth=0.8, alpha=0.45, zorder=0)
    _apply_full_frame(ax, linewidth=0.95)
    ax.margins(x=0.04 if metric_key == "reported_return" else 0.06)
    baseline = float(vals[0])
    ax.axhline(
        baseline,
        color="#2F4F4F",
        linestyle=":",
        linewidth=1.0,
        alpha=0.8,
        zorder=2,
    )
    for i, b in enumerate(bars):
        v = float(vals[i])
        delta = v - baseline
        sign = "+" if delta >= 0 else ""
        marker = ""
        if i != 0:
            marker = " \u2191" if higher_better and delta >= 0 else ""
            marker = marker or (" \u2193" if (not higher_better and delta <= 0) else "")
        label = f"{v:.2f}\n({sign}{delta:.2f}){marker}"
        y_shift, va = _annotation_style_for_metric(metric_key, v)
        label_font = _font("metric_value")
        override = _metric_annotation_override(metric_key, str(names[i]), panel_kind="single")
        xytext = (0, y_shift)
        ha = "center"
        if override is not None:
            xytext = tuple(override["xytext"])
            ha = str(override["ha"])
            va = str(override["va"])
        ax.annotate(
            label,
            xy=(b.get_x() + b.get_width() / 2.0, v),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=label_font,
            clip_on=False,
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def _metric_specs() -> list[tuple[str, str, bool, str, str]]:
    return [
        ("reported_return", "Return", True, "ablation_metric_return.png", "(a) Return"),
        ("lr", "Resilience loss", False, "ablation_metric_lr.png", "(b) Resilience loss"),
        ("risk", "Risk", False, "ablation_metric_risk.png", "(c) Risk"),
        ("npv", "Cost", False, "ablation_metric_cost.png", "(d) Cost"),
    ]


def _plot_metric_grid(records: list[dict[str, Any]], out_path: Path) -> None:
    labels = []
    for rec in records:
        txt = _display_variant_name(str(rec["name"]))
        labels.append(txt.replace("\n", " "))
    x = np.arange(len(records), dtype=float) * _BAR_STEP

    plt.rcParams["font.family"] = "Times New Roman"
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4))
    for ax, (metric_key, metric_ylabel, higher_better, _filename, caption) in zip(
        axes.flat, _metric_specs()
    ):
        vals = np.array(
            [_metric_value(r, metric_key) for r in records],
            dtype=float,
        )
        bars = ax.bar(
            x,
            vals,
            width=_BAR_WIDTH,
            color=[_BAR_COLORS[i % len(_BAR_COLORS)] for i in range(len(vals))],
            edgecolor=_BAR_EDGE,
            linewidth=0.6,
            alpha=0.96,
            zorder=3,
        )
        for i, b in enumerate(bars):
            b.set_hatch(_BAR_HATCHES[i % len(_BAR_HATCHES)])

        axis_spec = _metric_axis_spec(metric_key, vals)
        ax.set_yscale(axis_spec["scale"], **axis_spec["scale_kwargs"])
        ax.set_ylim(float(axis_spec["ymin"]), float(axis_spec["ymax"]))
        _format_metric_yaxis(ax, axis_spec)

        baseline = float(vals[0])
        ax.axhline(
            baseline,
            color="#2F4F4F",
            linestyle=":",
            linewidth=0.6,
            alpha=0.8,
            zorder=2,
        )
        for i, b in enumerate(bars):
            v = float(vals[i])
            delta = v - baseline
            sign = "+" if delta >= 0 else ""
            marker = ""
            if i != 0:
                marker = " \u2191" if higher_better and delta >= 0 else ""
                marker = marker or (" \u2193" if (not higher_better and delta <= 0) else "")
            label = f"{v:.2f}\n({sign}{delta:.2f}){marker}"
            y_shift, va = _annotation_style_for_metric(metric_key, v)
            override = _metric_annotation_override(metric_key, str(records[i]["name"]), panel_kind="grid")
            xytext = (0, 4 if y_shift > 0 else -4)
            ha = "center"
            if override is not None:
                raw_xytext = tuple(override["xytext"])
                xytext = (int(raw_xytext[0]), int(raw_xytext[1]))
                ha = str(override["ha"])
                va = str(override["va"])
            ax.annotate(
                label,
                xy=(b.get_x() + b.get_width() / 2.0, v),
                xytext=xytext,
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=18.8,
                clip_on=False,
            )

        ax.set_facecolor("#F7F7F7")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", rotation_mode="anchor", fontsize=18.0)
        ax.tick_params(axis="y", labelsize=19.4)
        ax.tick_params(axis="x", pad=7)
        ax.set_ylabel(metric_ylabel + str(axis_spec["label_suffix"]), fontsize=20.5)
        ax.grid(True, axis="y", which="major", linestyle="--", linewidth=0.5, alpha=0.40, zorder=0)
        _apply_full_frame(ax, linewidth=0.8)
        ax.margins(x=0.12 if metric_key == "reported_return" else 0.06)
        ax.text(0.5, -0.34, caption, transform=ax.transAxes, ha="center", va="top", fontsize=21.5)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.16, wspace=0.30, hspace=0.58)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_panels(records: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ylabel, higher_better, filename, _caption in _metric_specs():
        _plot_one_metric_bar(
            records,
            metric_key=key,
            metric_ylabel=ylabel,
            higher_better=higher_better,
            out_path=out_dir / filename,
        )
    shutil.copy2(out_dir / "ablation_metric_cost.png", out_dir / "ablation_metric_npv.png")
    _plot_metric_grid(records, out_dir / "ablation_metrics.png")


def _plot_tradeoff(
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    bubble_scale: dict[str, Any] | None = None,
    annotate_labels: bool = True,
) -> None:
    names = [str(r["name"]) for r in records]
    cost = np.array([float(r["best_eval_holdout"]["npv"]) for r in records], dtype=float)
    risk = np.array([float(r["best_eval_holdout"]["risk"]) for r in records], dtype=float)
    lr = np.array([float(r["best_eval_holdout"]["lr"]) for r in records], dtype=float)
    ret = np.array([_metric_value(r, "reported_return") for r in records], dtype=float)

    scale = _global_lr_scale(records) if bubble_scale is None else dict(bubble_scale)
    lr_min = float(scale["lr_min"])
    lr_max = float(scale["lr_max"])
    bubble_sizes = _bubble_sizes_from_lr(lr, scale)

    display_cost = np.array(cost, dtype=float, copy=True)
    display_risk = np.array(risk, dtype=float, copy=True)
    name_set = set(names)

    fig, ax = plt.subplots(figsize=(11.6, 7.0))
    scatter_ref = ax.scatter(
        display_cost,
        display_risk,
        s=bubble_sizes,
        c=ret,
        cmap="viridis",
        alpha=0.88,
        edgecolors="black",
        linewidths=0.8,
        zorder=3,
    )
    ax.set_facecolor("#F7F7F7")
    ax.grid(True, which="both", linestyle="--", linewidth=0.8, alpha=0.45, zorder=0)
    _apply_full_frame(ax, linewidth=0.9)
    ax.tick_params(axis="both", labelsize=_font("trade_ticks"))

    risk_positive = display_risk[display_risk > 0.0]
    if risk_positive.size > 0:
        ax.set_yscale("log", base=10)
        ax.set_ylim(0.8, 2000.0)
        ax.yaxis.set_major_locator(mticker.FixedLocator([1.0, 10.0, 100.0, 1000.0]))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_plain_log_tick))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    if name_set == {"baseline_equal", "cost_oriented", "risk_oriented", "resilience_oriented"}:
        label_offsets = {
            "baseline_equal": (20, -10),
            "cost_oriented": (-24, 12),
            "risk_oriented": (18, 16),
            "resilience_oriented": (18, -16),
        }
        label_align = {
            "baseline_equal": ("left", "top"),
            "cost_oriented": ("right", "bottom"),
            "risk_oriented": ("left", "bottom"),
            "resilience_oriented": ("left", "top"),
        }
    else:
        label_offsets = {
            "baseline_full": (12, 10),
            "no_risk_term": (10, 10),
            "no_resilience_term": (-25, -14),
            "no_cost_term": (14, 0),
            "no_pre_reinforcement": (14, 16),
            "no_maintenance": (10, 8),
            "no_repair": (14, -10),
        }
        label_align = {
            "baseline_full": ("left", "top"),
            "no_risk_term": ("left", "bottom"),
            "no_resilience_term": ("right", "top"),
            "no_cost_term": ("left", "center"),
            "no_pre_reinforcement": ("left", "bottom"),
            "no_maintenance": ("left", "bottom"),
            "no_repair": ("left", "top"),
        }
    if annotate_labels:
        for i, name in enumerate(names):
            dx, dy = label_offsets.get(name, (8, 8))
            ha, va = label_align.get(name, ("left", "bottom"))
            ax.annotate(
                _display_variant_name(name),
                xy=(display_cost[i], display_risk[i]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=_font("trade_label"),
                ha=ha,
                va=va,
                annotation_clip=False,
            )

    cbar = fig.colorbar(scatter_ref, ax=ax, pad=0.03, fraction=0.05)
    cbar.set_label("Holdout return", rotation=90, fontsize=_font("trade_cbar_label"))
    cbar.ax.tick_params(labelsize=_font("trade_cbar_ticks"))

    # Bubble-size legend for LR values.
    lr_refs = np.array(scale["lr_refs"], dtype=float)
    size_refs = _bubble_sizes_from_lr(lr_refs, scale)
    size_handles = [
        ax.scatter([], [], s=float(size_refs[i]), color="#6A6A6A", alpha=0.78, edgecolors="none")
        for i in range(3)
    ]
    ax.legend(
        size_handles,
        [f"LR={float(v):.2f}" for v in lr_refs],
        title="Bubble size (LR)",
        loc="upper right",
        bbox_to_anchor=(0.96, 0.98),
        ncols=1,
        frameon=False,
        markerscale=0.58,
        labelspacing=1.15,
        handletextpad=1.0,
        borderpad=0.3,
        fontsize=_font("trade_bubble_legend"),
        title_fontsize=_font("trade_bubble_legend_title"),
    )

    cmin = float(np.nanmin(display_cost)) if display_cost.size else 0.0
    cmax = float(np.nanmax(display_cost)) if display_cost.size else 100.0
    span = max(cmax - cmin, 1.0)
    x_lo = max(0.0, cmin - 0.18 * span)
    x_hi = cmax + 0.18 * span
    x_span = max(x_hi - x_lo, 1.0)
    raw_step = x_span / 5.0
    mag = 10.0 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 10.0
    x_step = mag
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if mult * mag >= raw_step * 0.9:
            x_step = mult * mag
            break
    x_lo = math.floor(x_lo / x_step) * x_step
    x_hi = math.ceil(x_hi / x_step) * x_step
    ax.set_xlim(x_lo, x_hi)
    ax.xaxis.set_major_locator(mticker.FixedLocator(
        list(np.arange(x_lo, x_hi + 0.5 * x_step, x_step))))
    ax.set_xlabel("Cost", fontsize=_font("trade_axis"))
    ax.set_ylabel("Risk log", fontsize=_font("trade_axis"))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def _plot_tradeoff_pair(
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    bubble_scale: dict[str, Any] | None = None,
) -> None:
    _plot_tradeoff(
        records, out_path, bubble_scale=bubble_scale, annotate_labels=True)
    unlabeled = out_path.with_name(f"{out_path.stem}_unlabeled{out_path.suffix}")
    _plot_tradeoff(
        records, unlabeled, bubble_scale=bubble_scale, annotate_labels=False)
