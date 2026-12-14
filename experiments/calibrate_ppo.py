"""Choose the PPO regularisation before running the real experiments.

Why this exists
    A first PPO run scored much better on its validation patients than on
    held-out patients: with ~360 training patients a 64x64 network can
    memorise individuals. This script compares a few simple fixes on a
    *separate* cross-validation partition (seed 99, never used for reported
    results) and prints which one to put in ``config.PPO_OBS_NOISE``.

Run:  python -m experiments.calibrate_ppo
"""

from __future__ import annotations

import pandas as pd
from joblib import Parallel, delayed

from onemoretest import baselines as B
from onemoretest import config
from onemoretest.data import load_wdbc
from onemoretest.evaluation import compute_metrics
from onemoretest.ppo_agent import evaluate_agent, train_ppo
from onemoretest.utils import iter_folds, save_table

CALIBRATION_SEED = 99
FOLDS = (0, 1, 2)
LAM, RHO = config.DEFAULT_LAMBDA, config.DEFAULT_RHO
CANDIDATES = {
    "no noise, 64x64": dict(obs_noise=0.0),
    "noise 0.1, 64x64": dict(obs_noise=0.1),
    "noise 0.3, 64x64": dict(obs_noise=0.3),
    "noise 0.3, 32x32": dict(obs_noise=0.3, ppo_kwargs=dict(policy_kwargs=dict(net_arch=[32, 32]))),
}


def one_run(fold, name, kw):
    agent = train_ppo(fold, LAM, RHO, seed=fold.fold, **kw)
    m = compute_metrics(evaluate_agent(agent, fold), LAM, RHO)
    return {"config": name, "fold": fold.fold, "val_best": max(v for _, v in agent.val_curve), **m}


def main():
    task = load_wdbc()
    folds = [f for f in iter_folds(task, seeds=(CALIBRATION_SEED,)) if f.fold in FOLDS]
    rows = Parallel(n_jobs=config.N_JOBS)(delayed(one_run)(f, n, kw) for f in folds for n, kw in CANDIDATES.items())

    # Reference: the best confidence-stopping threshold on the same folds
    for f in folds:
        pm = B.PrefixModels(f, B.greedy_test_order(f))
        best = max((compute_metrics(r, LAM, RHO) for r in B.confidence_stopping(f, pm, RHO).values()),
                   key=lambda m: m["expected_return"])
        rows.append({"config": "B3 (best tau, reference)", "fold": f.fold, **best})

    df = pd.DataFrame(rows)
    save_table(df, "calibration_ppo")
    summary = df.groupby("config", sort=False)[["expected_return", "val_best", "sensitivity",
                                                "specificity", "mean_cost"]].mean()
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
