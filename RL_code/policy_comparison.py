"""Paired holdout comparison of the fixed-rule and PPO policies.

Same 400 seeds in every scenario (base 21160301, stride 10007).
The exogenous hazard draws follow that seed; each policy then responds.
Metrics are resilience loss, risk, and discounted cost (NPV).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import lifecycle as tl
import ppo
import uncertainty as unc

CASES = [
    ("case1_baseline", "Case 1"),
    ("case2a_fire_dominant", "Case 2a"),
    ("case2b_eq_dominant", "Case 2b"),
    ("case3a_cost_oriented", "Case 3a"),
    ("case3b_risk_oriented", "Case 3b"),
    ("case3c_resilience_oriented", "Case 3c"),
]
HOLDOUT_SEED = 21160301
HOLDOUT_EPISODES = 400
METRICS = ("lr", "risk", "npv")
LABELS = {"lr": "Resilience loss", "risk": "Risk", "npv": "Discounted cost"}
DIGITS = {"lr": 3, "risk": 3, "npv": 2}


def _seeds() -> list[int]:
    return [int(HOLDOUT_SEED + i * 10007) for i in range(HOLDOUT_EPISODES)]


def _eval_fixed(payload: tuple[dict[str, Any], list[int]]) -> list[tuple[int, float, float, float]]:
    cfg_dict, seeds = payload
    cfg = tl.LifecycleConfig(**tl._coerce_lifecycle_config_dict(cfg_dict))
    params = tl._baseline_policy_params()
    rows = []
    for seed in seeds:
        ep = tl.simulate_episode(cfg, params, seed=int(seed))
        rows.append((int(seed), float(ep.lr), float(ep.risk), float(ep.npv)))
    return rows


def _eval_ppo(payload: tuple[dict[str, Any], list[list[float]], list[int]]) -> list[tuple[int, float, float, float]]:
    cfg_dict, weights, seeds = payload
    cfg = tl.LifecycleConfig(**tl._coerce_lifecycle_config_dict(cfg_dict))
    net = ppo.ActorCritic(np.random.default_rng(0))
    net.set_params([np.asarray(w, dtype=np.float64) for w in weights])
    rows = []
    for seed in seeds:
        ep, _tr = ppo.simulate_with_policy(cfg, net, int(seed), greedy=True, collect=False)
        rows.append((int(seed), float(ep.lr), float(ep.risk), float(ep.npv)))
    return rows


def _chunks(seeds: list[int], n: int) -> list[list[int]]:
    n = min(max(1, n), len(seeds))
    groups: list[list[int]] = [[] for _ in range(n)]
    for i, seed in enumerate(seeds):
        groups[i % n].append(int(seed))
    return [g for g in groups if g]


def _collect(kind: str, cfg_dict: dict[str, Any], weights: list[list[float]] | None, seeds: list[int], workers: int) -> dict[str, np.ndarray]:
    chunks = _chunks(seeds, workers)
    if kind == "fixed":
        jobs = [(cfg_dict, chunk) for chunk in chunks]
        fn = _eval_fixed
    else:
        jobs = [(cfg_dict, weights, chunk) for chunk in chunks]
        fn = _eval_ppo
    if workers <= 1:
        nested = [fn(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            nested = list(pool.map(fn, jobs))
    rows = [row for part in nested for row in part]
    rows.sort(key=lambda row: row[0])
    if [row[0] for row in rows] != list(seeds):
        raise RuntimeError(f"seed alignment failed for {kind}")
    arr = np.asarray([(row[1], row[2], row[3]) for row in rows], dtype=np.float64)
    return {key: arr[:, i] for i, key in enumerate(METRICS)}


def _pair(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    half = float(unc._ci_halfwidth(arr))
    return {"mean": mean, "ci": half, "lo": mean - half, "hi": mean + half}


def _fmt(metric: str, mean: float, half: float) -> str:
    d = DIGITS[metric]
    return f"{mean:.{d}f} ± {half:.{d}f}"


def _verdict(lo: float, hi: float) -> str:
    if hi < 0.0:
        return "PPO lower"
    if lo > 0.0:
        return "PPO higher"
    return "not separated"


def run(workers: int = 16) -> dict[str, Any]:
    seeds = _seeds()
    records = []
    for name, label in CASES:
        cfg, _cem, _paths = tl._load_run_config(ROOT / "configs" / f"{name}.json", ROOT)
        raw = json.loads((ROOT / "results" / name / "ppo_result.json").read_text(encoding="utf-8"))
        cfg_dict = asdict(cfg)
        fixed = _collect("fixed", cfg_dict, None, seeds, workers)
        learned = _collect("ppo", cfg_dict, raw["weights"], seeds, workers)
        metrics = {}
        for key in METRICS:
            diff = _pair(learned[key] - fixed[key])
            metrics[key] = {
                "fixed": _pair(fixed[key]),
                "ppo": _pair(learned[key]),
                "diff": diff,
                "verdict": _verdict(diff["lo"], diff["hi"]),
            }
        records.append({"name": name, "label": label, "metrics": metrics, "fixed": fixed, "ppo": learned})
        print(label, flush=True)
    return {"seed": HOLDOUT_SEED, "n": HOLDOUT_EPISODES, "stride": 10007, "records": records}


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "Paired holdout comparison of fixed-rule and PPO policies.",
        f"N={payload['n']}, base seed {payload['seed']}, stride {payload['stride']}.",
        "Each cell is the mean ± 95% CI half-width (two-sided t).",
        "Difference is PPO minus fixed-rule on the same seed. A negative difference is a lower loss, risk, or cost.",
        "PPO lower / PPO higher means the paired CI excludes zero.",
        "",
        "| Scenario | Policy | Resilience loss | Risk | Discounted cost |",
        "|---|---|---:|---:|---:|",
    ]
    for rec in payload["records"]:
        m = rec["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    rec["label"],
                    "Fixed-rule",
                    _fmt("lr", m["lr"]["fixed"]["mean"], m["lr"]["fixed"]["ci"]),
                    _fmt("risk", m["risk"]["fixed"]["mean"], m["risk"]["fixed"]["ci"]),
                    _fmt("npv", m["npv"]["fixed"]["mean"], m["npv"]["fixed"]["ci"]),
                ]
            )
            + " |"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    "",
                    "PPO",
                    _fmt("lr", m["lr"]["ppo"]["mean"], m["lr"]["ppo"]["ci"]),
                    _fmt("risk", m["risk"]["ppo"]["mean"], m["risk"]["ppo"]["ci"]),
                    _fmt("npv", m["npv"]["ppo"]["mean"], m["npv"]["ppo"]["ci"]),
                ]
            )
            + " |"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    "",
                    "Difference",
                    f"{_fmt('lr', m['lr']['diff']['mean'], m['lr']['diff']['ci'])} ({m['lr']['verdict']})",
                    f"{_fmt('risk', m['risk']['diff']['mean'], m['risk']['diff']['ci'])} ({m['risk']['verdict']})",
                    f"{_fmt('npv', m['npv']['diff']['mean'], m['npv']['diff']['ci'])} ({m['npv']['verdict']})",
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    payload = run(workers)
    out = ROOT / "results" / "policy_comparison"
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    slim = {
        "seed": payload["seed"],
        "n": payload["n"],
        "stride": payload["stride"],
        "records": [],
    }
    for rec in payload["records"]:
        slim["records"].append({"name": rec["name"], "label": rec["label"], "metrics": rec["metrics"]})
        for policy in ("fixed", "ppo"):
            for key in METRICS:
                arrays[f"{rec['name']}_{policy}_{key}"] = rec[policy][key]
    (out / "comparison.json").write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
    (out / "comparison_table.md").write_text(_markdown(payload), encoding="utf-8")
    np.savez_compressed(out / "samples.npz", **arrays)
    print((out / "comparison_table.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
