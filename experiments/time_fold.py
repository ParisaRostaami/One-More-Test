"""Time one complete training/evaluation fold of the core experiment (feasibility check).

One fold of E1 on breast cancer = every baseline at rho in {1, 5} (including the
validation-chosen B3/B4) + 12 Maskable PPO agents (6 lambdas x 2 rhos), trained
from scratch (the result cache is bypassed) and evaluated on the held-out patients.
Everything runs in this process on one CPU core.

Output: results/timing.json
Run:    python -m experiments.time_fold
"""

from __future__ import annotations

import json
import os
import platform
import time

import torch

from onemoretest import config
from onemoretest.evaluation import compute_metrics
from onemoretest.ppo_agent import evaluate_agent, train_ppo
from onemoretest.utils import iter_folds

from .common import baseline_rows, load_named_task


def main():
    torch.set_num_threads(1)
    task = load_named_task("breast_cancer")
    fold = next(iter(iter_folds(task, seeds=(0,))))
    out = {"machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, no GPU",
           "python": platform.python_version(), "torch": torch.__version__}

    t0 = time.perf_counter()
    for rho in config.RHOS_FRONTIER:
        baseline_rows("breast_cancer", fold, rho)
    out["baselines_seconds"] = time.perf_counter() - t0

    agent_times = []
    for rho in config.RHOS_FRONTIER:
        for lam in config.LAMBDAS:
            t = time.perf_counter()
            agent = train_ppo(fold, lam, rho, seed=fold.seed * 10 + fold.fold)
            compute_metrics(evaluate_agent(agent, fold), lam, rho)
            agent_times.append(time.perf_counter() - t)
    out["ppo_agents"] = len(agent_times)
    out["ppo_seconds_per_agent"] = sum(agent_times) / len(agent_times)
    out["fold_total_seconds"] = out["baselines_seconds"] + sum(agent_times)
    n_folds = len(config.SEEDS) * config.N_FOLDS
    out["core_e1_estimate_hours_one_core"] = n_folds * out["fold_total_seconds"] / 3600
    with open(config.RESULTS_DIR / "timing.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
