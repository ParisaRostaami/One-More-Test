"""E4 - Robustness to deployment shifts (RQ4).

(a) New hospitals   Heart Disease: train on Cleveland, evaluate on Hungary,
                    Switzerland and VA Long Beach without retraining. Tests
                    a hospital never recorded are unavailable actions.
(b) Prevalence      Breast cancer: the deployment population has 10% disease
                    instead of 37%. Compare the agent trained at the natural
                    prevalence with one retrained at 10%.
(c) Missing test    Breast cancer: at deployment one test at a time becomes
                    unavailable. The agent can re-route; a static tree must
                    impute the missing values.

Baseline operating points (tau for B3, depth for B4): in (a) they are chosen by
cross-validation on Cleveland (E1); in (c) per fold on the validation split of
the training fold (E1's "chosen on validation" rows). Run E1 first.

(c) PPO fallback: a withdrawn test is a masked action and the policy takes the
best remaining legal action (masked argmax). It was never trained without that
test, so (c) measures extrapolation, not training coverage. Exploratory.

Outputs (results/): e4a_cross_site.csv, e4a_test_usage.csv, e4b_prevalence.csv, e4c_missing_test.csv
Run:  python -m experiments.e4_robustness
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from onemoretest import baselines as B
from onemoretest import config
from onemoretest.data import heart_zip_available
from onemoretest.evaluation import EpisodeRecord, compute_metrics, rollout
from onemoretest.utils import fold_env, iter_folds, make_fold, save_table

from .common import load_named_task, load_policy, ppo_job

TARGET_PREVALENCE = 0.10
E4A_LAMBDAS = (config.DEFAULT_LAMBDA, 1.0)


def best_param(task: str, method: str, lam: float, rho: float):
    """Baseline knob with the best mean cross-validated return in E1 (at this lambda, rho)."""
    e1 = pd.read_csv(config.RESULTS_DIR / "e1_runs.csv")
    d = e1[(e1.task == task) & (e1.method == method) & (e1.rho == rho)].copy()
    d["ret"] = -(d["error_loss"] + lam * d["mean_cost"])
    return d.groupby("param")["ret"].mean().idxmax()


def prevalence_weights(y: np.ndarray, target: float) -> np.ndarray:
    """Importance weights that turn the empirical prevalence into ``target``."""
    prev = y.mean()
    return np.where(y == 1, target / prev, (1 - target) / (1 - prev))


# --------------------------------------------------------------------------
# (a) cross-site
# --------------------------------------------------------------------------

def part_a():
    if not heart_zip_available():
        print(f"  skipping E4a: {config.HEART_ZIP} not found (see data/README.md)")
        return
    task = load_named_task("heart")
    train_idx = np.flatnonzero(task.site == "cleveland")
    test_idx = np.flatnonzero(task.site != "cleveland")
    rows, usage = [], []
    for lam in E4A_LAMBDAS:
        rho = config.DEFAULT_RHO
        folds = [make_fold(task, train_idx, test_idx, seed, fold=0) for seed in config.SEEDS]
        results = Parallel(n_jobs=config.N_JOBS)(
            delayed(ppo_job)("heart:cross-site", f, lam, rho, save_policy=True) for f in folds)
        tau = best_param("heart:cleveland", "B3 confidence stopping", lam, rho)
        depth = int(best_param("heart:cleveland", "B4 decision tree", lam, rho))
        for f, res in zip(folds, results):
            env = fold_env(f, "test", lam, rho)
            methods = {"PPO": rollout(env, load_policy(res), range(env.n))}
            methods["B1 full panel (LR)"] = B.full_panel(f, rho)["B1 full panel (LR)"]
            prefix = B.PrefixModels(f, B.greedy_test_order(f, seed=f.seed))
            methods[f"B3 confidence stopping (tau={tau:g})"] = B.confidence_stopping(f, prefix, rho, taus=(tau,))[tau]
            methods[f"B4 decision tree (depth={depth})"] = B.decision_trees(f, rho, depths=(depth,))[depth]
            for site in ("hungary", "switzerland", "va"):
                in_site = f.test.site == site
                for name, recs in methods.items():
                    sel = [r for r in recs if in_site[r.patient]]
                    m = compute_metrics(sel, lam, rho)
                    rows.append(dict(site=site, method=name, lam=lam, seed=f.seed, **m,
                                     mean_dollars=m["mean_cost"] * task.dollar_costs.sum()))
                    if name == "PPO":
                        for k, t in enumerate(task.test_names):
                            usage.append(dict(site=site, lam=lam, seed=f.seed, test=t,
                                              ordered=np.mean([k in r.path for r in sel]),
                                              available=f.test.available[in_site, k].mean()))
    save_table(pd.DataFrame(rows), "e4a_cross_site")
    save_table(pd.DataFrame(usage), "e4a_test_usage")


# --------------------------------------------------------------------------
# (b) prevalence shift
# --------------------------------------------------------------------------

def part_b():
    name, lam, rho = "breast_cancer", config.DEFAULT_LAMBDA, 5.0
    folds = list(iter_folds(load_named_task(name)))

    def retrained(f):
        w_fit = prevalence_weights(f.train.y[f.fit_idx], TARGET_PREVALENCE)
        w_val = prevalence_weights(f.train.y[f.val_idx], TARGET_PREVALENCE)
        return ppo_job(name, f, lam, rho, variant="PPO retrained at 10%", save_policy=True,
                       sample_weights_fit=w_fit, val_weights=w_val)

    natural = Parallel(n_jobs=config.N_JOBS)(delayed(ppo_job)(name, f, lam, rho, save_policy=True) for f in folds)
    shifted = Parallel(n_jobs=config.N_JOBS)(delayed(retrained)(f) for f in folds)
    rows = []
    for f, nat, shi in zip(folds, natural, shifted):
        w = prevalence_weights(f.test.y, TARGET_PREVALENCE)
        env = fold_env(f, "test", lam, rho)
        for label, res in (("PPO trained at natural prevalence (37%)", nat), ("PPO retrained at 10%", shi)):
            recs = rollout(env, load_policy(res), range(env.n))
            rows.append(dict(method=label, seed=f.seed, fold=f.fold, **compute_metrics(recs, lam, rho, weights=w)))
        # Reference: full-panel LR with and without a prior-shift correction of its probabilities
        all_tests = list(range(f.task.n_tests))
        Ztr = np.nan_to_num(f.X_train)
        Zte = np.nan_to_num(f.X_test)
        p = B._lr().fit(Ztr, f.train.y).predict_proba(Zte)[:, 1]
        pi, pi2 = f.train.y.mean(), TARGET_PREVALENCE
        p_adj = p * pi2 / pi / (p * pi2 / pi + (1 - p) * (1 - pi2) / (1 - pi))
        for label, prob in (("B1 LR, natural-prevalence threshold", p), ("B1 LR, prior-corrected threshold", p_adj)):
            pred = B.bayes_decision(prob, rho)
            recs = [EpisodeRecord(i, int(f.test.y[i]), int(pred[i]), tuple(all_tests), 1.0, len(all_tests))
                    for i in range(f.test.n_patients)]
            rows.append(dict(method=label, seed=f.seed, fold=f.fold, **compute_metrics(recs, lam, rho, weights=w)))
    save_table(pd.DataFrame(rows), "e4b_prevalence")


# --------------------------------------------------------------------------
# (c) a test becomes unavailable
# --------------------------------------------------------------------------

def part_c():
    name, lam, rho = "breast_cancer", config.DEFAULT_LAMBDA, config.DEFAULT_RHO
    task = load_named_task(name)
    folds = list(iter_folds(task))
    results = Parallel(n_jobs=config.N_JOBS)(delayed(ppo_job)(name, f, lam, rho, save_policy=True) for f in folds)
    # knobs frozen inside each training fold (validation split), as in E1
    e1 = pd.read_csv(config.RESULTS_DIR / "e1_runs.csv")
    e1 = e1[(e1.task == name) & (e1.lam == lam) & (e1.rho == rho)]
    knob = {(m, r.seed, r.fold): r.param for m in ("B3 (tau chosen on validation)", "B4 (depth chosen on validation)")
            for r in e1[e1.method == m].itertuples()}
    rows = []
    for f, res in zip(folds, results):
        tau = float(knob[("B3 (tau chosen on validation)", f.seed, f.fold)])
        depth = int(knob[("B4 (depth chosen on validation)", f.seed, f.fold)])
        # Explicit fallback for PPO when a test is withdrawn: the action is masked and the
        # policy takes the best remaining legal action (masked argmax). The agent was never
        # trained with that test missing, so this is extrapolation, not training coverage.
        policy = load_policy(res)
        prefix = B.PrefixModels(f, B.greedy_test_order(f, seed=f.seed))
        for removed in [None] + list(range(task.n_tests)):
            avail = f.test.available.copy()
            X_test = f.X_test.copy()
            if removed is not None:
                avail[:, removed] = False
                X_test[:, task.groups[removed]] = np.nan          # the tree must impute it
            g = replace(f, X_test=X_test, test=replace(f.test, available=avail))
            env = fold_env(g, "test", lam, rho)
            methods = {
                "PPO (re-routes)": rollout(env, policy, range(env.n)),
                "B3 confidence stopping (tau from validation)": B.confidence_stopping(g, prefix, rho, taus=(tau,))[tau],
                "B4 decision tree (depth from validation, imputes)": B.decision_trees(g, rho, depths=(depth,))[depth],
            }
            for mname, recs in methods.items():
                rows.append(dict(method=mname, seed=f.seed, fold=f.fold,
                                 removed="none" if removed is None else task.test_names[removed],
                                 **compute_metrics(recs, lam, rho)))
    save_table(pd.DataFrame(rows), "e4c_missing_test")


def main():
    config.ensure_dirs()
    part_c()
    part_b()
    part_a()


if __name__ == "__main__":
    main()
