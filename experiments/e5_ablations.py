"""E5 - Ablations of two design choices (breast cancer, lambda = 0.1, rho = 1).

* PPO without action masking: illegal actions are allowed but cost a small
  penalty (and an episode that never diagnoses counts as a miss).
* PPO without the "which tests were ordered" flags in the observation: the
  agent only sees revealed values, so an average result (0 after
  standardisation) looks the same as "not ordered".

Compared with the full agent from E1 on the same 15 folds.

Output: results/e5_ablations.csv
Run:  python -m experiments.e5_ablations
"""

from __future__ import annotations

import pandas as pd
from joblib import Parallel, delayed

from onemoretest import config
from onemoretest.utils import iter_folds, save_table

from .common import load_named_task, ppo_job

NAME, LAM, RHO = "breast_cancer", config.DEFAULT_LAMBDA, config.DEFAULT_RHO
VARIANTS = {
    "PPO (full)": {},
    "PPO without action masking": dict(use_masking=False),
    "PPO without test flags": dict(env_kwargs=dict(include_test_mask=False)),
}


def main():
    config.ensure_dirs()
    folds = list(iter_folds(load_named_task(NAME)))
    jobs = [(f, v) for f in folds for v in VARIANTS]
    res = Parallel(n_jobs=config.N_JOBS, verbose=5)(
        delayed(ppo_job)(NAME, f, LAM, RHO, variant="PPO" if v == "PPO (full)" else v,
                         save_policy=(v == "PPO (full)"), **VARIANTS[v]) for f, v in jobs)
    rows = [{k: val for k, val in r.items() if k not in ("records", "val_curve", "policy")} | {"variant": v}
            for (f, v), r in zip(jobs, res)]
    df = pd.DataFrame(rows)
    save_table(df, "e5_ablations")
    print(df.groupby("variant")[["expected_return", "sensitivity", "specificity", "mean_tests",
                                 "forced_rate"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
