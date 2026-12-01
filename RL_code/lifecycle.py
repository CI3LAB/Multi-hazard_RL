"""Lifecycle environment used by the adopted PPO study.

Finite-horizon functionality under Weibull deterioration and independent
earthquake and fire occurrences. The actions are pre-reinforcement,
maintenance, and repair.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

_TIMES_NEW_ROMAN_PATH = Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf")
if _TIMES_NEW_ROMAN_PATH.exists():
    font_manager.fontManager.addfont(str(_TIMES_NEW_ROMAN_PATH))

_TEX_BODY_FONT_PT = 10.0
_TEX_TEXTWIDTH_IN = 6.5
_TEX_HALF_WIDTH_IN = _TEX_TEXTWIDTH_IN * 0.49
_TEX_MED_WIDTH_IN = _TEX_TEXTWIDTH_IN * 0.72
_LINEWIDTH_SCALE = 0.6
_PLOT_TITLES = False

_TABLE2_EQ_DF_LEVELS: tuple[float, float, float] = (0.10, 0.30, 0.60)
_TABLE2_FIRE_DF_LEVELS: tuple[float, float, float] = (0.10, 0.20, 0.30)


def _lw(x: float) -> float:
    return float(x) * float(_LINEWIDTH_SCALE)


# F_crit / F_1 / F_2 threshold lines: khaki, orange, red.
_F_THRESH_KHAKI = "#C6A664"
_F_THRESH_ORANGE = "#E67E22"
_F_THRESH_RED = "#C0392B"


def _draw_f_threshold_lines(
    ax: Any,
    cfg: "LifecycleConfig",
    *,
    f_crit_line: float | None = None,
    with_labels: bool = False,
    use_tex_lw: bool = True,
) -> None:
    fcrit = cfg.f_crit if f_crit_line is None else float(f_crit_line)
    lw_c = _lw(1.2) if use_tex_lw else 1.2
    lw_12 = _lw(1.0) if use_tex_lw else 1.0
    kw_c: dict[str, Any] = {
        "color": _F_THRESH_KHAKI, "linestyle": "--", "linewidth": lw_c}
    kw_1: dict[str, Any] = {
        "color": _F_THRESH_ORANGE, "linestyle": "--", "linewidth": lw_12}
    kw_2: dict[str, Any] = {
        "color": _F_THRESH_RED, "linestyle": "--", "linewidth": lw_12}
    if with_labels:
        kw_c["label"] = r"$F_{crit}$"
        kw_1["label"] = r"$F_1$"
        kw_2["label"] = r"$F_2$"
    ax.axhline(fcrit, **kw_c)
    ax.axhline(cfg.f_1, **kw_1)
    ax.axhline(cfg.f_2, **kw_2)


def _nice_linear_axis(
    y_min: float,
    y_max: float,
    *,
    n_ticks: int = 6,
    pad: float = 0.08,
    anchor_zero: bool = True,
) -> tuple[float, float, np.ndarray]:
    lo = float(y_min) if math.isfinite(float(y_min)) else 0.0
    hi = float(y_max) if math.isfinite(float(y_max)) else lo + 1.0
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    lo_p = lo - float(pad) * span
    hi_p = hi + float(pad) * span
    if anchor_zero and lo >= 0.0:
        lo_p = 0.0
    raw_step = (hi_p - lo_p) / float(max(2, int(n_ticks) - 1))
    if raw_step <= 0.0:
        raw_step = 1.0
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = mag
    for mult in (1.0, 2.0, 2.5, 3.0, 5.0, 10.0):
        if mult * mag >= raw_step * 0.9:
            step = mult * mag
            break
    lo_tick = math.floor(lo_p / step) * step
    if anchor_zero and lo >= 0.0:
        lo_tick = 0.0
    hi_tick = math.ceil(hi_p / step) * step
    if hi_tick <= lo_tick:
        hi_tick = lo_tick + step
    ticks = np.arange(lo_tick, hi_tick + 0.5 * step, step, dtype=float)
    return float(lo_tick), float(hi_tick), ticks


def _apply_even_ylim(ax: Any, y_min: float, y_max: float, *, n_ticks: int = 6,
                     pad: float = 0.08, anchor_zero: bool = True) -> None:
    lo, hi, ticks = _nice_linear_axis(
        y_min, y_max, n_ticks=n_ticks, pad=pad, anchor_zero=anchor_zero)
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(v)}" if abs(v - round(v)) < 1.0e-9 else f"{v:g}"
                        for v in ticks])


_KEY_LINE_EFFECT: list[Any] = []


def _tex_rc_params(base_font_pt: float = _TEX_BODY_FONT_PT) -> dict[str, Any]:
    base = float(base_font_pt)
    tick = max(1.0, base - 1.0)
    legend = max(1.0, base - 1.0)
    return {
        "font.family": "Times New Roman",
        "font.size": base,
        "axes.titlesize": base,
        "axes.labelsize": base,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "legend.fontsize": legend,
        "figure.titlesize": base,
        "lines.linewidth": _lw(1.2),
        "savefig.dpi": 300,
    }


def _figsize_for_tex(width_in: float, height_in: float) -> tuple[float, float]:
    w = float(max(1.0, width_in))
    h = float(max(1.0, height_in))
    return (w, h)


def _write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8",
                       retries: int = 5, sleep_seconds: float = 0.15) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        tmp = path.with_name(
            f"{path.name}.tmp.{os.getpid()}.{int(time.time() * 1000)}.{attempt}"
        )
        try:
            tmp.write_text(text, encoding=encoding)
            os.replace(tmp, path)
            return
        except OSError as err:
            last_err = err
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt + 1 >= max(1, int(retries)):
                raise
            time.sleep(float(sleep_seconds))
    if last_err is not None:
        raise last_err


@dataclass(frozen=True)
class LifecycleConfig:
    horizon_years: int = 100
    dt_years: float = 1.0
    record_dt_years: float = 0.25
    maintenance_interval_years: int = 10

    lambda_eq_per_year: float = 0.025
    lambda_fire_per_year: float = 0.20
    hazard_intensities: tuple[float, float, float] = _TABLE2_FIRE_DF_LEVELS
    hazard_intensity_probs: tuple[float, float, float] = (0.60, 0.30, 0.10)
    eq_intensities: tuple[float, float, float] | None = _TABLE2_EQ_DF_LEVELS
    eq_intensity_probs: tuple[float, float, float] | None = None
    fire_intensities: tuple[float, float,
                            float] | None = _TABLE2_FIRE_DF_LEVELS
    fire_intensity_probs: tuple[float, float, float] | None = None

    f_crit: float = 0.70
    f_1: float = 0.50
    f_2: float = 0.30
    c_1: float = 1.0
    c_2: float = 4.0
    c_3: float = 10.0

    pre_cost_options: tuple[float, float, float] = (5.0, 10.0, 20.0)
    # Pre-reinforcement does not raise initial functionality. It only reduces
    # subsequent hazard damage. Deterioration and F_crit are unchanged, so
    # maintenance and repair remain the aging and recovery levers.
    pre_f0_options: tuple[float, float, float] = (1.00, 1.00, 1.00)
    pre_fcrit_multipliers: tuple[float, float, float] = (1.00, 1.00, 1.00)
    pre_hazard_damage_multipliers: tuple[float, float, float] = (
        1.00, 0.95, 0.88)
    pre_deterioration_multipliers: tuple[float, float, float] = (
        1.00, 1.00, 1.00)
    deterioration_model: str = "weibull"
    det_alpha_T_levels: tuple[float, float, float] = (0.80, 0.45, 0.20)
    det_tau_years: float = 55.0
    det_k: float = 2.2
    det_sigma: float = 0.0
    base_deterioration_rate: float = 0.030

    maint_costs: tuple[float, float, float] = (0.0, 0.25, 0.6)
    maint_rate_multipliers: tuple[float, float, float] = (1.00, 0.70, 0.45)

    repair_costs: tuple[float, float, float] = (0.0, 3.0, 10.0)
    # Total functionality restored at each repair level, delivered over
    # repair_durations_years. The live path uses delta/duration as the rate.
    repair_recovery_deltas: tuple[float, float, float] = (0.0, 0.15, 0.30)
    repair_recovery_rate_per_year: float = 0.25
    repair_durations_years: tuple[float, float, float] = (0.0, 1.0, 1.5)
    hazard_transition_durations: tuple[float, float, float] = (0.5, 1.0, 1.5)

    w_lr: float = 1.0
    w_risk: float = 1.0
    w_cost: float = 1.20
    discount_rate: float = 0.03
    # Cost metric used in objective: "lcc" (undiscounted cash) or "npv"
    # (exponentially discounted cost). Pre-reinforcement is paid at t=0, so
    # its discount factor is 1. Maintenance and repair use the interval-average
    # factor (e^{-γt}-e^{-γ(t+Δt)})/(γΔt).
    objective_cost_metric: str = "npv"
    # Objective aggregation mode: "reference" divides LR, risk, and selected
    # cost by fixed reference values before weighting.
    objective_normalization: str = "reference"
    lr_ref: float = 1.0
    risk_ref: float = 1.0
    cost_ref: float = 1.0
    floor_ref: float = 1.0
    w_floor: float = 0.0
    repair_stop_years: float = 0.0


@dataclass(frozen=True)
class PolicyParams:
    pre_index: int
    maint_t1: float
    maint_t2: float
    repair_t1: float
    repair_t2: float


@dataclass(frozen=True)
class EpisodeResult:
    t_years: list[float]
    f: list[float]
    cumulative_cost: list[float]
    lr: float
    risk: float
    lcc: float
    npv: float
    min_f: float
    feasible: bool
    return_value: float


def _clip_lo(x: float, lo: float = 0.0) -> float:
    v = float(x)
    return float(lo) if v < lo else v


def _clip01(x: float) -> float:
    v = float(x)
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _initial_f(cfg: LifecycleConfig, pre_index: int) -> float:
    idx = int(np.clip(pre_index, 0, len(cfg.pre_f0_options) - 1))
    return float(max(0.0, cfg.pre_f0_options[idx]))


def _f_plot_ylim(cfg: LifecycleConfig) -> tuple[float, float]:
    f_top = max(1.02, max(float(x) for x in cfg.pre_f0_options) + 0.05)
    return (-0.02, float(f_top))


def _cf(cfg: LifecycleConfig, f: float, f_crit: float) -> float:
    if f >= f_crit:
        return 0.0
    if f >= cfg.f_1:
        return cfg.c_1
    if f >= cfg.f_2:
        return cfg.c_2
    return cfg.c_3


def _case_short_name(name: str) -> str:
    short_map = {
        "case1_baseline": "case1",
        "case2a_fire_dominant": "case2a",
        "case2b_eq_dominant": "case2b",
        "case3a_cost_oriented": "case3a",
        "case3b_risk_oriented": "case3b",
        "case3c_resilience_oriented": "case3c",
    }
    return short_map.get(str(name), str(name))


def _baseline_policy_params() -> PolicyParams:
    # Prescriptive F_crit rule: no extra pre-reinforcement. Once F drops
    # below F_crit=0.70, always apply the strongest maintenance and repair
    # (no intermediate grade). This is a common code-limit policy and is
    # later and coarser than the CEM schedule.
    return PolicyParams(
        pre_index=0,
        maint_t1=0.70,
        maint_t2=0.70,
        repair_t1=0.70,
        repair_t2=0.70,
    )


def _hazard_level_index_from_intensity(
    intensity: float,
    *,
    eq_levels: tuple[float, float, float],
    fire_levels: tuple[float, float, float],
) -> int:
    x = float(intensity)
    tol = 1.0e-9
    for idx, v in enumerate(eq_levels):
        if abs(x - float(v)) <= tol:
            return int(idx)
    for idx, v in enumerate(fire_levels):
        if abs(x - float(v)) <= tol:
            return int(idx)
    all_levels = [float(v) for v in eq_levels] + [float(v)
                                                  for v in fire_levels]
    if not all_levels:
        return 0
    nearest = min(all_levels, key=lambda v: abs(v - x))
    if nearest in [float(v) for v in eq_levels]:
        return int([float(v) for v in eq_levels].index(nearest))
    return int([float(v) for v in fire_levels].index(nearest))


def _maint_feature(f: float, f0: float) -> float:
    # Thresholds live in [0.05, 0.95]. F/F0 is kept so a later F0 reserve,
    # if re-enabled, would not change the maintenance schedule.
    return float(f) / max(float(f0), 1.0e-12)


def _choose_maint(params: PolicyParams, f: float) -> int:
    t1 = max(params.maint_t1, params.maint_t2)
    t2 = min(params.maint_t1, params.maint_t2)
    if f >= t1:
        return 0
    if f >= t2:
        return 1
    return 2


def _choose_repair(params: PolicyParams, f_after_damage: float) -> int:
    t1 = max(params.repair_t1, params.repair_t2)
    t2 = min(params.repair_t1, params.repair_t2)
    if f_after_damage >= t1:
        return 0
    if f_after_damage >= t2:
        return 1
    return 2


def _hazard_prob_from_rate(lambda_per_year: float, dt_years: float) -> float:
    if lambda_per_year <= 0.0:
        return 0.0
    dt = max(0.0, float(dt_years))
    return float(1.0 - math.exp(-lambda_per_year * dt))


def _discount_factor(discount_rate: float, t_years: float) -> float:
    if discount_rate <= 0.0:
        return 1.0
    return float(math.exp(-discount_rate * t_years))


def _avg_discount_factor(discount_rate: float, t0_years: float, t1_years: float) -> float:
    dt = float(max(0.0, float(t1_years) - float(t0_years)))
    if dt <= 0.0:
        return _discount_factor(discount_rate, float(t0_years))
    if discount_rate <= 1.0e-12:
        return 1.0
    r = float(discount_rate)
    e0 = math.exp(-r * float(t0_years))
    e1 = math.exp(-r * float(t1_years))
    return float((e0 - e1) / (r * dt))


def _objective_uses_reference_normalization(cfg: LifecycleConfig) -> bool:
    mode = str(cfg.objective_normalization).strip().lower()
    return mode in {"reference", "ref", "normalized", "normalised"}


def _safe_ref(x: float) -> float:
    v = abs(float(x))
    if not math.isfinite(v) or v <= 1.0e-12:
        return 1.0
    return v


def _objective_cost_value(cfg: LifecycleConfig, *, lcc: float, npv: float) -> float:
    cost_metric = str(cfg.objective_cost_metric).strip().lower()
    return float(npv if cost_metric == "npv" else lcc)


def _objective_return_value(
    cfg: LifecycleConfig,
    *,
    lr: float,
    risk: float,
    lcc: float,
    npv: float,
    floor_violation: float,
) -> float:
    cost_value = _objective_cost_value(cfg, lcc=lcc, npv=npv)
    lr_term = float(lr)
    risk_term = float(risk)
    cost_term = float(cost_value)
    floor_term = float(floor_violation)
    if _objective_uses_reference_normalization(cfg):
        lr_term /= _safe_ref(cfg.lr_ref)
        risk_term /= _safe_ref(cfg.risk_ref)
        cost_term /= _safe_ref(cfg.cost_ref)
        floor_term /= _safe_ref(cfg.floor_ref)
    return float(-(cfg.w_lr * lr_term +
                   cfg.w_risk * risk_term +
                   cfg.w_cost * cost_term +
                   cfg.w_floor * floor_term))

def _lr_increment_pdf(
    f0: float,
    f1: float,
    *,
    t0: float,
    t1: float,
    gamma: float,
) -> float:
    dt = float(max(0.0, t1 - t0))
    if dt <= 0.0:
        return 0.0
    if gamma <= 1.0e-12:
        f_mid = 0.5 * (float(f0) + float(f1))
        return float(max(0.0, 1.0 - f_mid) * dt)

    f0 = float(f0)
    f1 = float(f1)
    gamma = float(gamma)
    exp_t0 = math.exp(-gamma * float(t0))
    exp_t1 = math.exp(-gamma * float(t1))
    i0 = (exp_t0 - exp_t1) / gamma
    i1 = (exp_t0 - exp_t1 * (1.0 + gamma * dt)) / (gamma * gamma)
    a = 1.0 - f0
    m = (f1 - f0) / dt
    return float(a * i0 - m * i1)


def _weibull_g(t_years: float, *, tau_years: float, k: float, horizon_years: float) -> float:
    t = max(0.0, float(t_years))
    tau = max(1.0e-9, float(tau_years))
    kk = max(1.0e-9, float(k))
    T = max(1.0e-9, float(horizon_years))
    denom = 1.0 - math.exp(-((T / tau) ** kk))
    if denom <= 0.0:
        return 0.0
    return float((1.0 - math.exp(-((t / tau) ** kk))) / denom)


def _effective_f_crit(cfg: LifecycleConfig, pre_index: int) -> float:
    idx = int(np.clip(pre_index, 0, len(cfg.pre_fcrit_multipliers) - 1))
    mult = float(cfg.pre_fcrit_multipliers[idx])
    f_crit_eff = cfg.f_crit * mult
    if f_crit_eff > cfg.f_crit:
        f_crit_eff = cfg.f_crit
    if f_crit_eff <= cfg.f_1:
        f_crit_eff = cfg.f_1 + 1.0e-6
    return float(f_crit_eff)


def _cumulative_lr_and_risk(
    cfg: LifecycleConfig,
    t_years: list[float],
    f_series: list[float],
    *,
    f_crit_eff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.array(t_years, dtype=float)
    f = np.array(f_series, dtype=float)
    n = int(min(t.size, f.size))
    if n <= 1:
        z = np.zeros(n, dtype=float)
        return t[:n], z, z

    t = t[:n]
    f = f[:n]
    lr_cum = np.zeros(n, dtype=float)
    risk_cum = np.zeros(n, dtype=float)
    for k in range(n - 1):
        t0 = float(t[k])
        t1 = float(t[k + 1])
        dt = float(max(0.0, t1 - t0))
        f0 = float(f[k])
        f1 = float(f[k + 1])
        if dt <= 0.0:
            # Hazard damage/recovery may be recorded at identical timestamps.
            # Count instantaneous downward jumps as event-risk increments.
            risk_inc = 0.0
            drop = max(0.0, f0 - f1)
            if drop > 0.0:
                cf_val_event = _cf(cfg, f1, f_crit=f_crit_eff)
                if cf_val_event > 0.0:
                    risk_inc = cf_val_event * drop
            lr_cum[k + 1] = lr_cum[k]
            risk_cum[k + 1] = risk_cum[k] + risk_inc
            continue

        f_mid = 0.5 * (f0 + f1)
        lr_inc = _lr_increment_pdf(
            f0, f1, t0=t0, t1=t1, gamma=0.0)
        cf_val = _cf(cfg, f_mid, f_crit=f_crit_eff)
        risk_inc = (cf_val * dt) if cf_val > 0.0 else 0.0
        lr_cum[k + 1] = lr_cum[k] + lr_inc
        risk_cum[k + 1] = risk_cum[k] + risk_inc
    return t, lr_cum, risk_cum


def simulate_episode(cfg: LifecycleConfig, params: PolicyParams, seed: int, *, record_hazard_steps: bool = False) -> EpisodeResult:
    rng = np.random.default_rng(seed)

    horizon_years = float(cfg.horizon_years)
    decision_dt = float(cfg.dt_years)
    record_dt = float(min(cfg.record_dt_years, decision_dt))
    if record_dt <= 0.0:
        record_dt = decision_dt

    horizon_steps = int(round(horizon_years / record_dt))
    pre_index = int(np.clip(params.pre_index, 0,
                    len(cfg.pre_cost_options) - 1))
    f_crit_eff = _effective_f_crit(cfg, pre_index)

    f = _initial_f(cfg, pre_index)
    f_init = float(f)
    pre_cost = float(cfg.pre_cost_options[pre_index])
    cost = pre_cost
    # Pre-reinforcement occurs only at t=0; the discount factor is 1.
    npv = pre_cost * _discount_factor(cfg.discount_rate, 0.0)
    det_mult = float(cfg.pre_deterioration_multipliers[pre_index])
    haz_mult = float(cfg.pre_hazard_damage_multipliers[pre_index])

    t_years: list[float] = [0.0]
    f_series: list[float] = [f]
    cumulative_cost: list[float] = [cost]

    lr = 0.0
    risk = 0.0
    floor_violation = 0.0
    min_f = float(f)
    feasible = True

    maint_interval_years = float(cfg.maintenance_interval_years)
    if maint_interval_years > 0.0:
        maint_level = _choose_maint(params, _maint_feature(f, f_init))
    else:
        maint_level = 0

    eq_intensities = cfg.hazard_intensities if cfg.eq_intensities is None else cfg.eq_intensities
    eq_probs = cfg.hazard_intensity_probs if cfg.eq_intensity_probs is None else cfg.eq_intensity_probs
    fire_intensities = cfg.hazard_intensities if cfg.fire_intensities is None else cfg.fire_intensities
    fire_probs = cfg.hazard_intensity_probs if cfg.fire_intensity_probs is None else cfg.fire_intensity_probs

    active_procs: list[dict[str, float]] = []

    def _apply_procs(dt: float) -> float:
        nonlocal active_procs
        delta_f = 0.0
        updated: list[dict[str, float]] = []
        for p in active_procs:
            delay = float(p["delay"])
            remaining = float(p["remaining"])
            rate = float(p["rate"])
            if remaining <= 0.0:
                continue
            if delay >= dt:
                p["delay"] = delay - dt
                updated.append(p)
                continue
            active_time = dt - max(0.0, delay)
            p["delay"] = 0.0
            used = min(active_time, remaining)
            delta_f += rate * used
            remaining -= used
            p["remaining"] = remaining
            if remaining > 1.0e-12:
                updated.append(p)
        active_procs = updated
        return float(delta_f)

    t = 0.0
    for _ in range(horizon_steps):
        if t >= horizon_years - 1.0e-12:
            break

        is_year_boundary = abs(t - round(t / decision_dt)
                               * decision_dt) <= 1.0e-9
        if is_year_boundary and t > 0.0 and maint_interval_years > 0.0:
            if abs((t % maint_interval_years)) <= 1.0e-9:
                maint_level = _choose_maint(params, _maint_feature(f, f_init))
                maint_cost = float(cfg.maint_costs[maint_level])
                cost += maint_cost
                npv += maint_cost * \
                    _avg_discount_factor(cfg.discount_rate, t, min(
                        horizon_years, t + decision_dt))

        if is_year_boundary:
            dt_h = float(decision_dt)
            events: list[float] = []
            if cfg.lambda_eq_per_year > 0.0 and dt_h > 0.0:
                p = _hazard_prob_from_rate(float(cfg.lambda_eq_per_year), dt_h)
                if float(rng.random()) < p:
                    events.append(
                        float(rng.choice(eq_intensities, p=np.array(eq_probs, dtype=float))))
            if cfg.lambda_fire_per_year > 0.0 and dt_h > 0.0:
                p = _hazard_prob_from_rate(
                    float(cfg.lambda_fire_per_year), dt_h)
                if float(rng.random()) < p:
                    events.append(
                        float(rng.choice(fire_intensities, p=np.array(fire_probs, dtype=float))))
            if len(events) > 1:
                events = [events[i]
                          for i in rng.permutation(len(events)).tolist()]

            for intensity in events:
                intensity_eff = float(intensity) * haz_mult
                f_before_damage = float(f)
                f_after_damage = _clip_lo(float(f) - float(intensity_eff))
                event_drop = max(0.0, f_before_damage - f_after_damage)
                if event_drop > 0.0:
                    event_cf = _cf(cfg, f_after_damage, f_crit=f_crit_eff)
                    if event_cf > 0.0:
                        risk += event_cf * event_drop
                if record_hazard_steps:
                    t_years.append(float(t))
                    f_series.append(float(f_after_damage))
                    cumulative_cost.append(float(cost))
                repair_level = _choose_repair(params, f_after_damage)
                f = f_after_damage
                repair_cost = float(
                    cfg.repair_costs[repair_level]) * (1.0 + 0.8 * float(intensity_eff))
                cost += repair_cost
                npv += repair_cost * \
                    _avg_discount_factor(cfg.discount_rate, t, min(
                        horizon_years, t + decision_dt))
                repair_duration = float(cfg.repair_durations_years[repair_level])
                repair_delta = float(cfg.repair_recovery_deltas[repair_level])
                if repair_duration > 0.0 and repair_delta > 0.0:
                    active_procs.append(
                        {
                            "delay": 0.0,
                            "remaining": repair_duration,
                            "rate": repair_delta / repair_duration,
                        }
                    )
                if record_hazard_steps:
                    t_years.append(float(t))
                    f_series.append(float(f))
                    cumulative_cost.append(float(cost))

        t_next = min(horizon_years, t + record_dt)
        dt_seg = float(max(0.0, t_next - t))
        if dt_seg <= 0.0:
            break

        f0 = float(f)

        if cfg.deterioration_model.lower() == "weibull":
            g0 = _weibull_g(t, tau_years=cfg.det_tau_years,
                            k=cfg.det_k, horizon_years=cfg.horizon_years)
            g1 = _weibull_g(t_next, tau_years=cfg.det_tau_years,
                            k=cfg.det_k, horizon_years=cfg.horizon_years)
            dg = max(0.0, g1 - g0)
            alpha_T = float(cfg.det_alpha_T_levels[int(
                np.clip(maint_level, 0, len(cfg.det_alpha_T_levels) - 1))])
            delta_alpha = alpha_T * det_mult * dg
            if cfg.det_sigma > 0.0:
                delta_alpha *= float(rng.lognormal(mean=0.0,
                                     sigma=float(cfg.det_sigma)))
            f = _clip_lo(f - delta_alpha)
        else:
            det_rate = cfg.base_deterioration_rate * det_mult * \
                cfg.maint_rate_multipliers[maint_level]
            det_rate *= float(rng.lognormal(mean=0.0, sigma=0.15))
            f = _clip_lo(f - det_rate * dt_seg)

        repair_delta = float(_apply_procs(dt_seg))
        f = float(f) + repair_delta
        if repair_delta > 0.0:
            f = min(1.0, f)
        f = _clip_lo(f)
        f1 = float(f)

        f_mid = 0.5 * (f0 + f1)
        lr += _lr_increment_pdf(f0, f1, t0=t, t1=t_next,
                                gamma=0.0)
        cf_val = _cf(cfg, f_mid, f_crit=f_crit_eff)
        if cf_val > 0.0:
            risk += cf_val * dt_seg
        floor_violation += max(0.0, cfg.f_2 - f_mid) * dt_seg

        min_f = min(min_f, f1)
        feasible = feasible and (f1 >= cfg.f_2)

        t = t_next
        t_years.append(t)
        f_series.append(f1)
        cumulative_cost.append(float(cost))

    lcc = cost
    return_value = _objective_return_value(
        cfg,
        lr=lr,
        risk=risk,
        lcc=lcc,
        npv=npv,
        floor_violation=floor_violation,
    )

    return EpisodeResult(
        t_years=t_years,
        f=f_series,
        cumulative_cost=cumulative_cost,
        lr=lr,
        risk=risk,
        lcc=lcc,
        npv=npv,
        min_f=min_f,
        feasible=feasible,
        return_value=return_value,
    )



def _eval_worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _selected_iter_index(iter_trajectories: list[dict[str, Any]]) -> int:
    best_idx = 0
    best_return = -float("inf")
    for i, rec in enumerate(iter_trajectories):
        if bool(rec.get("selected_final", False)):
            return i
        score = rec.get("score")
        if isinstance(score, dict) and "return" in score:
            ret = float(score["return"])
        else:
            ret = float(rec["episode"]["return_value"])
        if ret > best_return:
            best_return = ret
            best_idx = i
    return best_idx


_TRAIN_TRACE_RGB = (0.22, 0.50, 0.82)
_TRAIN_TRACE_ALPHA = 0.58
_TRAIN_TRACE_LW = 1.0


def _plot_training_trace(ax: Any, t: Any, y: Any) -> None:
    ax.plot(
        t,
        y,
        color=_TRAIN_TRACE_RGB,
        alpha=_TRAIN_TRACE_ALPHA,
        linewidth=max(0.6, _lw(_TRAIN_TRACE_LW)),
        zorder=2,
        solid_capstyle="round",
        solid_joinstyle="round",
    )


def _training_plot_indices(
    n: int,
    plot_first_n: int | None,
    plot_interval: int,
) -> list[int]:
    if plot_first_n is None:
        n_show = int(n)
    else:
        n_show = int(max(0, min(n, plot_first_n)))
    step = int(max(1, plot_interval))
    indices = sorted(set(range(0, n_show, step)))
    # Drop the untrained start (iter 0); it is an extreme outlier on LR/risk.
    if len(indices) > 1 and indices[0] == 0:
        indices = indices[1:]
    return indices

def _plot_f_over_time_by_iteration(
    cfg: LifecycleConfig,
    iter_trajectories: list[dict[str, Any]],
    out_path: Path,
    *,
    f_crit_line: float | None = None,
    plot_first_n: int | None = None,
    plot_interval: int = 1,
) -> None:
    with plt.rc_context(_tex_rc_params()):
        fig, ax_pf = plt.subplots(
            1,
            1,
            figsize=_figsize_for_tex(
                _TEX_HALF_WIDTH_IN, _TEX_HALF_WIDTH_IN * 0.72),
        )

        n = len(iter_trajectories)
        best_idx = _selected_iter_index(iter_trajectories)
        plot_indices = _training_plot_indices(n, plot_first_n, plot_interval)

        for i in plot_indices:
            rec = iter_trajectories[i]
            ep = rec["episode"]
            t = np.array(ep["t_years"], dtype=float)
            f = np.array(ep["f"], dtype=float)
            _plot_training_trace(ax_pf, t, f)

        compare_seed = int(iter_trajectories[0].get("compare_seed", 0))
        baseline_ep = simulate_episode(
            cfg, _baseline_policy_params(), seed=compare_seed, record_hazard_steps=True)
        t_base = np.array(baseline_ep.t_years, dtype=float)
        f_base = np.array(baseline_ep.f, dtype=float)
        ax_pf.plot(t_base, f_base, color="tab:red", linewidth=_lw(
            2.0), linestyle="-", label="Fixed-rule", zorder=30, alpha=1.0,
            path_effects=_KEY_LINE_EFFECT)

        best_ep = iter_trajectories[best_idx]["episode"]
        t_best = np.array(best_ep["t_years"], dtype=float)
        f_best = np.array(best_ep["f"], dtype=float)
        ax_pf.plot(t_best, f_best, color="tab:green", linewidth=_lw(
            2.0), label="RL-optimized", zorder=31, alpha=1.0,
            path_effects=_KEY_LINE_EFFECT)

        _draw_f_threshold_lines(ax_pf, cfg, f_crit_line=f_crit_line)
        ax_pf.set_ylim(*_f_plot_ylim(cfg))
        ax_pf.grid(True, alpha=0.25)

        if _PLOT_TITLES:
            ax_pf.set_title("Training trajectories: Functionality",
                            fontweight="bold")
        ax_pf.set_ylabel("Functionality F(t)")
        ax_pf.set_xlabel("Time (years)")
        ax_pf.set_xlim(0.0, float(cfg.horizon_years))
        ax_pf.legend(loc="lower right", ncols=1, framealpha=0.9,
                     fontsize=_TEX_BODY_FONT_PT - 2.0, labelspacing=0.18, borderpad=0.25)

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)


def _plot_cost_over_time_by_iteration(
    cfg: LifecycleConfig,
    iter_trajectories: list[dict[str, Any]],
    out_path: Path,
    *,
    plot_first_n: int | None = None,
    plot_interval: int = 1,
) -> None:
    with plt.rc_context(_tex_rc_params()):
        fig, ax = plt.subplots(
            1,
            1,
            figsize=_figsize_for_tex(
                _TEX_HALF_WIDTH_IN, _TEX_HALF_WIDTH_IN * 0.72),
        )

        n = len(iter_trajectories)
        if n == 0:
            return
        best_idx = _selected_iter_index(iter_trajectories)
        plot_indices = _training_plot_indices(n, plot_first_n, plot_interval)

        y_max = 0.0
        for i in plot_indices:
            rec = iter_trajectories[i]
            ep = rec["episode"]
            t = np.array(ep["t_years"], dtype=float)
            cc = np.array(ep["cumulative_cost"], dtype=float)
            if cc.size:
                y_max = max(y_max, float(np.nanmax(cc)))
            _plot_training_trace(ax, t, cc)

        compare_seed = int(iter_trajectories[0].get("compare_seed", 0))
        baseline_ep = simulate_episode(
            cfg, _baseline_policy_params(), seed=compare_seed, record_hazard_steps=True)
        t_base = np.array(baseline_ep.t_years, dtype=float)
        cc_base = np.array(baseline_ep.cumulative_cost, dtype=float)
        if cc_base.size:
            y_max = max(y_max, float(np.nanmax(cc_base)))
        ax.plot(t_base, cc_base, color="tab:red", linewidth=_lw(
            2.0), linestyle="-", label="Fixed-rule", zorder=30, alpha=1.0,
            path_effects=_KEY_LINE_EFFECT)

        best_ep = iter_trajectories[best_idx]["episode"]
        t_best = np.array(best_ep["t_years"], dtype=float)
        cc_best = np.array(best_ep["cumulative_cost"], dtype=float)
        if cc_best.size:
            y_max = max(y_max, float(np.nanmax(cc_best)))
        ax.plot(t_best, cc_best, color="tab:green", linewidth=_lw(
            2.0), label="RL-optimized", zorder=31, alpha=1.0,
            path_effects=_KEY_LINE_EFFECT)

        ax.set_xlim(0.0, float(cfg.horizon_years))
        _apply_even_ylim(ax, 0.0, y_max, n_ticks=6, pad=0.01, anchor_zero=True)

        if _PLOT_TITLES:
            ax.set_title("Training trajectories: Cost", fontweight="bold")
        ax.set_ylabel("Cost")
        ax.set_xlabel("Time (years)")
        ax.yaxis.labelpad = 2
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", ncols=1, framealpha=0.9,
                  fontsize=_TEX_BODY_FONT_PT - 2.0, labelspacing=0.18, borderpad=0.25)

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

def _plot_lr_risk_over_time_by_iteration(
    cfg: LifecycleConfig,
    iter_trajectories: list[dict[str, Any]],
    out_dir: Path,
    *,
    plot_first_n: int | None = None,
    plot_interval: int = 1,
) -> None:
    with plt.rc_context(_tex_rc_params()):
        n = len(iter_trajectories)
        if n == 0:
            return

        plot_indices = _training_plot_indices(n, plot_first_n, plot_interval)
        best_idx = _selected_iter_index(iter_trajectories)

        def _plot_one(metric: str, title: str, y_label: str, out_path: Path) -> None:
            fig, ax = plt.subplots(
                1,
                1,
                figsize=_figsize_for_tex(_TEX_HALF_WIDTH_IN,
                                         _TEX_HALF_WIDTH_IN * 0.72),
            )

            y_max = 0.0
            for i in plot_indices:
                rec = iter_trajectories[i]
                ep = rec["episode"]
                pre_idx = int(rec["params"]["pre_index"])
                t, lr_cum, risk_cum = _cumulative_lr_and_risk(
                    cfg,
                    ep["t_years"],
                    ep["f"],
                    f_crit_eff=_effective_f_crit(cfg, pre_idx),
                )
                y = lr_cum if metric == "lr" else risk_cum
                if np.size(y):
                    y_max = max(y_max, float(np.nanmax(np.asarray(y, dtype=float))))
                _plot_training_trace(ax, t, y)

            compare_seed = int(iter_trajectories[0].get("compare_seed", 0))
            base_params = _baseline_policy_params()
            base_ep = simulate_episode(
                cfg, base_params, seed=compare_seed, record_hazard_steps=True)
            t0, lr0, risk0 = _cumulative_lr_and_risk(
                cfg,
                base_ep.t_years,
                base_ep.f,
                f_crit_eff=_effective_f_crit(cfg, int(base_params.pre_index)),
            )
            y0 = lr0 if metric == "lr" else risk0
            if np.size(y0):
                y_max = max(y_max, float(np.nanmax(np.asarray(y0, dtype=float))))
            ax.plot(t0, y0, color="tab:red", linewidth=_lw(
                2.0), linestyle="-", label="Fixed-rule", alpha=1.0, zorder=30,
                path_effects=_KEY_LINE_EFFECT)

            best = iter_trajectories[best_idx]
            tb, lrb, riskb = _cumulative_lr_and_risk(
                cfg,
                best["episode"]["t_years"],
                best["episode"]["f"],
                f_crit_eff=_effective_f_crit(
                    cfg, int(best["params"]["pre_index"])),
            )
            yb = lrb if metric == "lr" else riskb
            if np.size(yb):
                y_max = max(y_max, float(np.nanmax(np.asarray(yb, dtype=float))))
            ax.plot(tb, yb, color="tab:green", linewidth=_lw(
                2.0), label="RL-optimized", alpha=1.0, zorder=31,
                path_effects=_KEY_LINE_EFFECT)

            ax.set_xlim(0.0, float(cfg.horizon_years))
            if not np.isfinite(y_max) or y_max < 0.0:
                y_max = 0.0
            _apply_even_ylim(ax, 0.0, y_max, n_ticks=6, pad=0.08, anchor_zero=True)

            if _PLOT_TITLES:
                ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(y_label)
            ax.yaxis.labelpad = 2
            ax.tick_params(axis="y", pad=2)
            ax.tick_params(axis="x", pad=2)
            ax.grid(True, alpha=0.25)
            legend = ax.legend(loc="upper left", ncols=1, framealpha=0.9,
                               fontsize=_TEX_BODY_FONT_PT - 2.0, labelspacing=0.18, borderpad=0.25)
            legend.set_zorder(10)
            fig.tight_layout()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)

        _plot_one(
            "lr",
            "Resilience Loss over Time",
            "Resilience loss",
            out_dir / "lr_over_time.png",
        )
        _plot_one(
            "risk",
            "Risk over Time",
            "Risk",
            out_dir / "risk_over_time.png",
        )


def _coerce_lifecycle_config_dict(d: dict[str, Any]) -> dict[str, Any]:
    tuple_fields = {
        "hazard_intensity_probs",
        "hazard_intensities",
        "eq_intensities",
        "eq_intensity_probs",
        "fire_intensities",
        "fire_intensity_probs",
        "pre_cost_options",
        "pre_f0_options",
        "pre_fcrit_multipliers",
        "pre_hazard_damage_multipliers",
        "pre_deterioration_multipliers",
        "det_alpha_T_levels",
        "maint_costs",
        "maint_rate_multipliers",
        "repair_costs",
        "repair_recovery_deltas",
        "repair_durations_years",
        "hazard_transition_durations",
    }
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k in tuple_fields and isinstance(v, list):
            out[k] = tuple(v)
        else:
            out[k] = v

    if "hazard_prob_per_year" in out and "lambda_eq_per_year" not in out and "lambda_fire_per_year" not in out:
        out["lambda_eq_per_year"] = out["hazard_prob_per_year"]
        out["lambda_fire_per_year"] = 0.0
    out.pop("hazard_prob_per_year", None)

    if "repair_recovery_caps" in out and "repair_recovery_deltas" not in out:
        out["repair_recovery_deltas"] = (0.0, 0.15, 0.3)
    out.pop("repair_recovery_caps", None)
    out.pop("w_c3", None)

    allowed = set(LifecycleConfig.__dataclass_fields__.keys())
    out = {k: v for k, v in out.items() if k in allowed}
    return out


@dataclass(frozen=True)
class RunConfig:
    seed: int = 20260301
    compare_seed_offset: int = 4242


def _load_run_config(cfg_path: Path, root: Path) -> tuple[LifecycleConfig, RunConfig, dict[str, Path]]:
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be an object, got {type(raw)}")
    lifecycle_raw = raw.get("lifecycle", {})
    if not isinstance(lifecycle_raw, dict):
        raise ValueError("'lifecycle' must be an object")
    cfg = LifecycleConfig(**_coerce_lifecycle_config_dict(lifecycle_raw))
    run_raw = raw.get("run", raw.get("cem", {}))
    if not isinstance(run_raw, dict):
        run_raw = {}
    run = RunConfig(
        seed=int(run_raw.get("seed", 20260301)),
        compare_seed_offset=int(run_raw.get("compare_seed_offset", 4242)),
    )
    return cfg, run, {"root": Path(root)}
