# Multi-hazard Lifecycle RL

Lifecycle intervention for infrastructure under progressive deterioration and recurrent earthquakes and fires. Offline numerical results supply the performance drops and intervention effects. The management problem is a finite-horizon Markov decision process, solved by sequential PPO.

PPO chooses pre-reinforcement, maintenance, and repair from the evolving lifecycle state. It is the reported policy for all six cases and for the ablations. Fixed-rule, GA, and PSO are comparison methods. GA and PSO search a five-parameter threshold policy under the same environment and objective.

## Adopted model

| Item | Adopted value |
|---|---|
| Pre-reinforcement | Costs `5 / 10 / 20`; hazard-damage multipliers `1.00 / 0.95 / 0.88`; initial functionality `F0 = 1` at every level |
| Earthquake / fire rates | Baseline `(0.025, 0.20)`; fire-dominant `(0.0125, 0.40)`; earthquake-dominant `(0.05, 0.10)` per year |
| Intensity mix | Low / medium / high = `0.60 / 0.30 / 0.10` |
| Earthquake functionality drop | `0.10 / 0.30 / 0.60` |
| Fire functionality drop | `0.10 / 0.20 / 0.30` |
| Weibull deterioration | `α_T = [0.80, 0.45, 0.20]` at maintenance levels 0 / 1 / 2; `τ = 55` years; `k = 2.2` |
| Maintenance | Costs `[0.0, 0.25, 0.6]` every 10 years |
| Repair | Recovery `0 / 0.15 / 0.30` over `0 / 1.0 / 1.5` years; cost `repair_costs[level] × (1 + 0.8 × intensity)` with base costs `[0, 3, 10]` |
| Risk thresholds | `F_crit / F1 / F2 = 0.70 / 0.50 / 0.30`; penalties `1 / 4 / 10`, plus an instantaneous term at a hazard drop |
| Discount | `0.03` on cost only. Resilience loss and risk are undiscounted |
| Objective | Weighted sum of reference-normalized resilience loss, risk, and discounted cost |
| PPO | `480000` episodes per policy, rollout `256`. Greedy actions are used for evaluation and figures |
| Threshold baselines | GA and PSO: `200` iterations, population `80`, `30` evaluation episodes. The fixed rule applies the strongest maintenance and repair once functionality falls below `0.70`, with no pre-reinforcement |
| Holdout | `N = 400` episodes from base seed `21160301`, stride `10007`, shared by every policy and case |

Case figures plot undiscounted lifecycle cost. Tables that report cost use discounted cost.

## Cases

| Case | Setting |
|---|---|
| Case 1 | Baseline rates and equal objective weights |
| Case 2a | Fire-dominant rates, equal weights |
| Case 2b | Earthquake-dominant rates, equal weights |
| Case 3a | Baseline rates, cost weight `0.70` |
| Case 3b | Baseline rates, risk weight `0.70` |
| Case 3c | Baseline rates, resilience-loss weight `0.70` |

Each case is trained separately. A policy is not transferred from Case 1 to the other cases.

The ablations start from the Case 1 environment and remove one objective term or one intervention: risk, resilience loss, cost, pre-reinforcement, maintenance, or repair.

## Layout

```
configs/                     six case files
code/lifecycle.py            environment, objective, and case-trajectory figures
code/ppo.py                  sequential PPO
code/ablation.py             ablation definitions and ablation figures
code/baselines.py            fixed-rule, GA, and PSO
code/curves.py               six-case training curves
code/uncertainty.py          holdout mean and 95% confidence interval
code/run_suite.py            cases, ablations, method comparison, and figures
code/policy_comparison.py    paired holdout table across the six cases
```

Training writes under `results/`. Those outputs are not included in this source tree.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/code"
export MPLCONFIGDIR="$PWD/.mplconfig"
```

## Run

```bash
# Full suite. This is long: six policies plus six ablations, then GA and PSO.
python code/run_suite.py all

# One stage: cases, ablation, compare, or plot
python code/run_suite.py cases

# Paired holdout table. Requires a finished PPO result in each case.
python code/policy_comparison.py
```

A finished `ppo_result.json` is not retrained. `plot` redraws figures from saved trajectories and holdout summaries.

## Reading the results

- Case trajectories show one shared hazard realization. They illustrate when interventions occur. They are not the expected performance.
- Expected performance is the holdout mean ± 95% confidence interval. The paired table compares PPO with the fixed rule on the same seeds within each case. A negative difference means PPO has the lower resilience loss, risk, or discounted cost.
- Returns use each case's own weights and reference values, so they are not ranked across Case 3.
- The method comparison on Case 1 reports fixed-rule, GA, PSO, and PPO on one holdout.
