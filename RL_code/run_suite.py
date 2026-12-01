"""Train and compare the adopted sequential PPO policies.

Cases and ablations use PPO. The method comparison is fixed-rule, GA, PSO, and PPO.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import ablation as abl
import baselines as optb
import curves as plc
import lifecycle as tl
import ppo
import uncertainty as unc

CASES = [
    "case1_baseline",
    "case2a_fire_dominant",
    "case2b_eq_dominant",
    "case3a_cost_oriented",
    "case3b_risk_oriented",
    "case3c_resilience_oriented",
]
SHORT = {
    "case1_baseline": "case1",
    "case2a_fire_dominant": "case2a",
    "case2b_eq_dominant": "case2b",
    "case3a_cost_oriented": "case3a",
    "case3b_risk_oriented": "case3b",
    "case3c_resilience_oriented": "case3c",
}
HOLDOUT_SEED = 21160301
HOLDOUT_EPISODES = 400
TRAIN_EPISODES = 480_000
ROLLOUT_EPISODES = 256
SNAPSHOT_EVERY = 10


def _results() -> Path:
    return ROOT / "results"


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_case(name: str) -> tuple[tl.LifecycleConfig, int]:
    path = ROOT / "configs" / f"{name}.json"
    cfg, run_cfg, _paths = tl._load_run_config(path, ROOT)
    compare_seed = int(run_cfg.seed) + int(run_cfg.compare_seed_offset)
    return cfg, compare_seed


def _episode_dict(ep: tl.EpisodeResult) -> dict[str, Any]:
    return {
        "t_years": [float(x) for x in ep.t_years],
        "f": [float(x) for x in ep.f],
        "cumulative_cost": [float(x) for x in ep.cumulative_cost],
        "lr": float(ep.lr),
        "risk": float(ep.risk),
        "lcc": float(ep.lcc),
        "npv": float(ep.npv),
        "min_f": float(ep.min_f),
        "feasible": bool(ep.feasible),
        "return_value": float(ep.return_value),
    }


def _greedy_episode(cfg: tl.LifecycleConfig, net: ppo.ActorCritic, seed: int) -> dict[str, Any]:
    ep, _tr = ppo.simulate_with_policy(
        cfg, net, int(seed), greedy=True, collect=False, record_hazard_steps=True,
    )
    return _episode_dict(ep)


def _finished(path: Path, episodes: int) -> bool:
    if not path.exists():
        return False
    raw = json.loads(path.read_text(encoding="utf-8"))
    return int(raw.get("total_episodes", 0)) >= int(episodes) and bool(raw.get("weights"))


def _net_from_result(path: Path) -> ppo.ActorCritic:
    raw = json.loads(path.read_text(encoding="utf-8"))
    net = ppo.ActorCritic(np.random.default_rng(0))
    net.set_params([np.asarray(w, dtype=np.float64) for w in raw["weights"]])
    return net


def train_one(
    *,
    name: str,
    cfg: tl.LifecycleConfig,
    out_dir: Path,
    compare_seed: int,
    seed: int,
    episodes: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_path = out_dir / "ppo_result.json"
    logger = ppo._setup_logger(out_dir)
    trajectories: list[dict[str, Any]] = []
    plot_history: list[dict[str, Any]] = []
    best_metrics: dict[str, float] | None = None

    def _metrics(rec: dict[str, Any]) -> dict[str, float]:
        return {
            "return": float(rec["train_return"]),
            "lr": float(rec["lr"]),
            "risk": float(rec["risk"]),
            "npv": float(rec["npv"]),
            "lcc": float(rec.get("lcc", rec["npv"])),
            "min_f": float(rec["min_f"]),
        }

    def on_update(info: dict[str, Any]) -> None:
        nonlocal best_metrics
        rec = info["record"]
        elite = _metrics(rec)
        if best_metrics is None or elite["return"] >= best_metrics["return"]:
            best_metrics = dict(elite)
        plot_history.append(
            {
                "iteration": int(rec["update"]),
                "episodes": int(rec["episodes"]),
                "best_of_iter": dict(best_metrics),
                "elite_mean": elite,
            }
        )
        update_i = int(rec["update"])
        if update_i == 1 or update_i % SNAPSHOT_EVERY == 0:
            ep = _greedy_episode(cfg, info["net"], compare_seed)
            trajectories.append(
                {
                    "iteration": update_i,
                    "compare_seed": int(compare_seed),
                    "params": {"pre_index": 0},
                    "score": {"return": float(ep["return_value"])},
                    "episode": ep,
                }
            )
            _write(out_dir / "plot_history.json", plot_history)
            _write(out_dir / "iter_trajectories.json", trajectories)

    if not _finished(weight_path, episodes):
        ppo._self_check(cfg, logger)
        result = ppo.train_ppo(
            cfg,
            out_dir=out_dir,
            seed=int(seed),
            total_episodes=int(episodes),
            rollout_episodes=ROLLOUT_EPISODES,
            holdout_seed=HOLDOUT_SEED,
            holdout_episodes=HOLDOUT_EPISODES,
            logger=logger,
            on_update=on_update,
        )
    else:
        logger.info("Skip training | %s already has %d episodes", name, episodes)
        result = json.loads(weight_path.read_text(encoding="utf-8"))

    net = _net_from_result(weight_path)
    final_ep = _greedy_episode(cfg, net, compare_seed)
    if trajectories:
        for rec in trajectories:
            rec.pop("selected_final", None)
    trajectories.append(
        {
            "iteration": int(plot_history[-1]["iteration"]) + 1 if plot_history else 0,
            "compare_seed": int(compare_seed),
            "selected_final": True,
            "params": {"pre_index": 0},
            "score": {"return": float(final_ep["return_value"])},
            "episode": final_ep,
        }
    )
    summary = {
        "method": "PPO",
        "name": name,
        "compare_seed": int(compare_seed),
        "lifecycle_config": asdict(cfg),
        "history": plot_history,
        "holdout": result.get("holdout", {}),
        "total_episodes": int(result.get("total_episodes", episodes)),
        "best_train_return": result.get("best_train_return"),
    }
    _write(out_dir / "ppo_summary.json", summary)
    _write(out_dir / "iter_trajectories.json", trajectories)
    if plot_history:
        _write(out_dir / "plot_history.json", plot_history)
    return summary


def plot_case(name: str, cfg: tl.LifecycleConfig, out_dir: Path) -> None:
    traj_path = out_dir / "iter_trajectories.json"
    if not traj_path.exists():
        return
    trajectories = json.loads(traj_path.read_text(encoding="utf-8"))
    if not trajectories:
        return
    for rec in trajectories:
        rec.setdefault("params", {"pre_index": 0})
    short = SHORT.get(name, name)
    fig_dir = _results() / name / "fig" / short
    fig_dir.mkdir(parents=True, exist_ok=True)
    tl._plot_f_over_time_by_iteration(
        cfg, trajectories, fig_dir / "process_iterations.png",
        plot_first_n=None, plot_interval=8,
    )
    tl._plot_cost_over_time_by_iteration(
        cfg, trajectories, fig_dir / "cost_over_time.png",
        plot_first_n=None, plot_interval=8,
    )
    tl._plot_lr_risk_over_time_by_iteration(
        cfg, trajectories, fig_dir, plot_first_n=None, plot_interval=8,
    )


def run_cases(episodes: int) -> None:
    for i, name in enumerate(CASES):
        cfg, compare_seed = _load_case(name)
        out_dir = _results() / name
        print(f"=== PPO case {name} ===", flush=True)
        summary_path = out_dir / "ppo_summary.json"
        if not (summary_path.exists() and _finished(out_dir / "ppo_result.json", episodes)):
            train_one(
                name=name,
                cfg=cfg,
                out_dir=out_dir,
                compare_seed=compare_seed,
                seed=20260301 + i * 100,
                episodes=episodes,
            )
        elif not (out_dir / "iter_trajectories.json").exists():
            net = _net_from_result(out_dir / "ppo_result.json")
            ep = _greedy_episode(cfg, net, compare_seed)
            _write(out_dir / "iter_trajectories.json", [{
                "iteration": 1,
                "compare_seed": compare_seed,
                "selected_final": True,
                "params": {"pre_index": 0},
                "score": {"return": ep["return_value"]},
                "episode": ep,
            }])
        plot_case(name, cfg, out_dir)


def _ablation_cfgs() -> list[dict[str, Any]]:
    base, _seed = _load_case("case1_baseline")
    return abl._variants(base)


def run_ablations(episodes: int) -> None:
    case1 = _results() / "case1_baseline"
    for i, spec in enumerate(_ablation_cfgs()):
        name = str(spec["name"])
        cfg = spec["cfg"]
        out_dir = _results() / "ablation" / name
        print(f"=== PPO ablation {name} ===", flush=True)
        if name == "baseline_full" and _finished(case1 / "ppo_result.json", episodes):
            out_dir.mkdir(parents=True, exist_ok=True)
            if not (out_dir / "ppo_result.json").exists():
                (out_dir / "ppo_result.json").write_text(
                    (case1 / "ppo_result.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            if (case1 / "ppo_summary.json").exists() and not (out_dir / "ppo_summary.json").exists():
                (out_dir / "ppo_summary.json").write_text(
                    (case1 / "ppo_summary.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            continue
        if _finished(out_dir / "ppo_result.json", episodes) and (out_dir / "ppo_summary.json").exists():
            continue
        train_one(
            name=name,
            cfg=cfg,
            out_dir=out_dir,
            compare_seed=20264543,
            seed=30260301 + i * 100,
            episodes=episodes,
        )


def _holdout_record(name: str, summary: dict[str, Any], cfg: tl.LifecycleConfig) -> dict[str, Any]:
    h = dict(summary.get("holdout", {}))
    metrics = {
        "return": float(h.get("objective_return", float("nan"))),
        # Bar/bubble "Return" matches the previous normalized objective.
        "reported_return": float(h.get("objective_return", float("nan"))),
        "raw_reported_return": float(h.get("reported_return", float("nan"))),
        "lr": float(h.get("lr", float("nan"))),
        "risk": float(h.get("risk", float("nan"))),
        "npv": float(h.get("npv", float("nan"))),
        "min_f": float(h.get("min_f", float("nan"))),
        "objective_return_ci": float(h.get("objective_return_ci", 0.0)),
        "reported_return_ci": float(h.get("reported_return_ci", 0.0)),
        "lr_ci": float(h.get("lr_ci", 0.0)),
        "risk_ci": float(h.get("risk_ci", 0.0)),
        "npv_ci": float(h.get("npv_ci", 0.0)),
        "min_f_ci": float(h.get("min_f_ci", 0.0)),
    }
    return {
        "name": name,
        "cfg": asdict(cfg),
        "best_eval_holdout": metrics,
    }


def plot_ablation() -> None:
    records = []
    for spec in _ablation_cfgs():
        name = str(spec["name"])
        summary_path = _results() / "ablation" / name / "ppo_summary.json"
        if not summary_path.exists() and name == "baseline_full":
            summary_path = _results() / "case1_baseline" / "ppo_summary.json"
        if not summary_path.exists():
            print(f"ablation plot skipped, missing {name}", flush=True)
            return
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        records.append(_holdout_record(name, summary, spec["cfg"]))
    out_dir = _results() / "fig" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    abl._plot_metric_panels(records, out_dir)
    abl._plot_metric_grid(records, out_dir / "ablation_metrics.png")
    abl._plot_tradeoff_pair(records, out_dir / "ablation_tradeoff.png")
    lines = [
        "PPO ablation holdout (N=400, seed 21160301)",
        "Return is the training-normalized objective.",
        "",
        "Variant | Return | LR | Risk | Cost | Min F",
    ]
    for rec in records:
        m = rec["best_eval_holdout"]
        lines.append(
            f"{rec['name']} | {m['return']:.4f} ± {m['objective_return_ci']:.4f} | "
            f"{m['lr']:.3f} ± {m['lr_ci']:.3f} | {m['risk']:.3f} ± {m['risk_ci']:.3f} | "
            f"{m['npv']:.2f} ± {m['npv_ci']:.2f} | {m['min_f']:.3f} ± {m['min_f_ci']:.3f}"
        )
    (out_dir / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write(_results() / "ablation" / "ablation_records.json", records)


def plot_training_curves() -> None:
    histories: dict[str, list[dict[str, Any]]] = {}
    max_iter = 200
    for name in CASES:
        path = _results() / name / "plot_history.json"
        if not path.exists():
            summary = _results() / name / "ppo_summary.json"
            if not summary.exists():
                print(f"training curves skipped, missing {name}", flush=True)
                return
            raw_history = json.loads(summary.read_text(encoding="utf-8"))["history"]
        else:
            raw_history = json.loads(path.read_text(encoding="utf-8"))
        histories[name] = [
            row for row in raw_history if int(row["iteration"]) <= max_iter
        ]
    fig_dir = _results() / "fig"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plc.FIG_DIR = fig_dir
    plc._save_all_outputs(histories, prefix="rl_eval")


def run_optimizer_comparison() -> None:
    """Fixed-rule, GA, and PSO on the threshold policy; PPO from the case-1 holdout."""
    out_dir = _results() / "optimizer_baselines"
    config = ROOT / "configs" / "case1_baseline.json"
    if not (out_dir / "optimizer_baseline_results.json").exists():
        print("=== GA / PSO / fixed-rule ===", flush=True)
        optb.run_experiment(
            config_path=config,
            out_dir=out_dir,
            iterations=200,
            population=80,
            eval_episodes=30,
            holdout_episodes=HOLDOUT_EPISODES,
        )
    summary_path = _results() / "case1_baseline" / "ppo_summary.json"
    if not summary_path.exists():
        print("PPO case-1 summary missing; comparison table waits for it.", flush=True)
        return
    ppo_h = json.loads(summary_path.read_text(encoding="utf-8")).get("holdout", {})
    raw = json.loads((out_dir / "optimizer_baseline_results.json").read_text(encoding="utf-8"))
    rows = []
    label = {"Fixed heuristic": "Fixed-rule", "GA": "GA", "PSO": "PSO"}
    for rec in raw["records"]:
        method = str(rec["method"])
        h = rec.get("best_eval_holdout_common", {})
        unc_block = dict(h.get("uncertainty", {}))

        def _pair(key: str) -> tuple[float, float]:
            stats = unc_block.get(key, {})
            if isinstance(stats, dict) and "mean" in stats:
                return float(stats["mean"]), float(stats.get("ci_halfwidth", 0.0))
            return float(h.get(key, float("nan"))), 0.0

        obj, obj_ci = _pair("return")
        rep, rep_ci = _pair("reported_return")
        rows.append((label.get(method, method), obj, obj_ci, rep, rep_ci))
    rows.append((
        "PPO",
        float(ppo_h.get("objective_return", float("nan"))),
        float(ppo_h.get("objective_return_ci", 0.0)),
        float(ppo_h.get("reported_return", float("nan"))),
        float(ppo_h.get("reported_return_ci", 0.0)),
    ))
    lines = [
        "Method comparison on the common holdout (N=400, seed 21160301).",
        "Fixed-rule, GA, and PSO optimize the five-parameter threshold policy.",
        "PPO is the sequential MDP policy and the reported method.",
        "Objective return is the training-normalized objective. Reported return is the unnormalized weighted sum.",
        "",
        "Method | Objective return | Reported return",
    ]
    for method, obj, obj_ci, rep, rep_ci in rows:
        lines.append(f"{method} | {obj:.4f} ± {obj_ci:.4f} | {rep:.4f} ± {rep_ci:.4f}")
    text = "\n".join(lines) + "\n"
    (out_dir / "method_comparison.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else TRAIN_EPISODES
    if stage in {"all", "cases"}:
        run_cases(episodes)
        plot_training_curves()
    if stage in {"all", "ablation"}:
        run_ablations(episodes)
        plot_ablation()
    if stage in {"all", "compare"}:
        run_optimizer_comparison()
    if stage == "plot":
        for name in CASES:
            cfg, _seed = _load_case(name)
            plot_case(name, cfg, _results() / name)
        plot_training_curves()
        plot_ablation()
        run_optimizer_comparison()


if __name__ == "__main__":
    main()
