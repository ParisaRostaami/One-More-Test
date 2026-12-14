"""E1 - Cost vs. accuracy frontier (RQ1).

For every cross-validation fold:
  * train Maskable PPO for each lambda in config.LAMBDAS and rho in {1, 5}
  * run every baseline (B1-B5) at the same rho
and evaluate all of them on the fold's held-out patients.

Tasks
  breast_cancer            main task, 5 folds x 3 seeds, uniform (simulated) costs
  heart:cleveland          real Turney costs, 5 folds x 3 seeds within Cleveland
  breast_cancer:effort     cost-sensitivity check (rho = 1, one seed)
  breast_cancer:random     cost-sensitivity check (rho = 1, one seed)

Outputs (results/)
  e1_runs.csv              one row per (task, method, parameter, seed, fold)
  e1_ppo_records.csv.gz    per-patient PPO episodes (paths, costs, predictions)
  e1_baseline_records.csv.gz  per-patient baseline outcomes (incl. validation-chosen B3/B4)

Run:  python -m experiments.e1_frontier      (OMT_CORE=1: breast cancer only)
"""

from __future__ import annotations

import os

import pandas as pd
from joblib import Parallel, delayed

from onemoretest import config
from onemoretest.data import heart_zip_available
from onemoretest.utils import iter_folds, save_table, timer

from .common import baseline_rows, load_named_task, ppo_job

TASKS = {
    # name                  (seeds,            rhos)
    "breast_cancer":        (config.SEEDS,     config.RHOS_FRONTIER),
    "heart:cleveland":      (config.SEEDS,     config.RHOS_FRONTIER),
    "breast_cancer:effort": (config.SEEDS[:1], (1.0,)),
    "breast_cancer:random": (config.SEEDS[:1], (1.0,)),
}


def main():
    config.ensure_dirs()
    all_rows, all_records, base_records = [], [], []
    core_only = os.environ.get("OMT_CORE") == "1"        # run_all.py --core: breast cancer only
    for name, (seeds, rhos) in TASKS.items():
        if core_only and name != "breast_cancer":
            continue
        if name.startswith("heart") and not heart_zip_available():
            print(f"  skipping {name}: {config.HEART_ZIP} not found (see data/README.md)")
            continue
        task = load_named_task(name)
        print(task.summary())
        folds = list(iter_folds(task, seeds=seeds))

        with timer(f"{name}: baselines"):
            for fold in folds:
                for rho in rhos:
                    rows, recs = baseline_rows(name, fold, rho)
                    all_rows += rows
                    base_records.append(recs)

        jobs = [(fold, lam, rho) for fold in folds for rho in rhos for lam in config.LAMBDAS]
        with timer(f"{name}: {len(jobs)} PPO runs"):
            results = Parallel(n_jobs=config.N_JOBS, verbose=5)(
                delayed(ppo_job)(name, fold, lam, rho, save_policy=(lam == config.DEFAULT_LAMBDA))
                for fold, lam, rho in jobs)
        rows_of = {(f.seed, f.fold): f.test_rows for f in folds}
        for r in results:
            rec = pd.DataFrame(r["records"])
            rec[["task", "seed", "fold", "lam", "rho"]] = name, r["seed"], r["fold"], r["lam"], r["rho"]
            rec["pid"] = rows_of[(r["seed"], r["fold"])][rec["patient"].values]   # row in the full dataset
            all_records.append(rec)
            all_rows.append({k: v for k, v in r.items() if k not in ("records", "val_curve", "policy")}
                            | {"param": r["lam"], "val_best": max(v for _, v in r["val_curve"])})

    save_table(pd.DataFrame(all_rows), "e1_runs")
    records = pd.concat(all_records, ignore_index=True)
    records.to_csv(config.RESULTS_DIR / "e1_ppo_records.csv.gz", index=False)
    print(f"  saved results/e1_ppo_records.csv.gz  ({len(records)} rows)")
    brec = pd.concat(base_records, ignore_index=True)
    brec.to_csv(config.RESULTS_DIR / "e1_baseline_records.csv.gz", index=False)
    print(f"  saved results/e1_baseline_records.csv.gz  ({len(brec)} rows)")


if __name__ == "__main__":
    main()
