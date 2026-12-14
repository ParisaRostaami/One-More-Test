"""E3 - Adaptive caution: does a higher price on missed disease change *which
patients get more tests*, or only the final threshold? (RQ3)

Part A - Maskable PPO on breast cancer (lambda = 0.1, rho in {1, 5, 20})
    * ambiguity of each held-out patient = |p - 0.5|, where p comes from a
      full-panel logistic regression trained on the same fold (small = hard case)
    * mean number of tests per ambiguity bin, for each rho
    * threshold-only control: keep the rho = 1 agent's test paths, but
      re-decide the final diagnosis with the Bayes rule for the new rho
      (probability from the masked classifier). If PPO(rho) beats this control
      at the same rho, the extra evidence it gathers is doing real work.

Part B - the same analysis for the EXACT optimal policy of the reduced
    problem (no learning noise at all).

Outputs (results/): e3_ppo_by_ambiguity.csv, e3_control.csv,
                    e3_exact_by_ambiguity.csv, e3_exact_control.csv,
                    e3_patient_records.csv.gz   (Part A, one row per patient x seed x method)
                    e3_exact_patient.csv        (Part B, one row per held-out patient x seed x rho)
Run:  python -m experiments.e3_adaptive_caution
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from onemoretest import baselines as B
from onemoretest import config
from onemoretest import tabular as T
from onemoretest.evaluation import EpisodeRecord, compute_metrics
from onemoretest.utils import iter_folds, save_table

from .common import load_named_task, ppo_job, reduced_problem

TASK = "breast_cancer"
LAM = config.DEFAULT_LAMBDA
RHOS = config.RHOS_CAUTION
BINS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5001])
BIN_LABELS = ["0-0.1 (hardest)", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5 (clearest)"]


def ambiguity_bin(p: np.ndarray) -> np.ndarray:
    return np.digitize(np.abs(np.asarray(p) - 0.5), BINS[1:-1])


def full_panel_proba(X_train, y_train, X_test) -> np.ndarray:
    clf = LogisticRegression(max_iter=5000).fit(np.nan_to_num(X_train), y_train)
    return clf.predict_proba(np.nan_to_num(X_test))[:, 1]


def records_from(result: dict) -> list[EpisodeRecord]:
    r = result["records"]
    return [EpisodeRecord(r["patient"][i], r["y"][i], r["pred"][i],
                          tuple(int(t) for t in str(r["path"][i]).split("-") if t not in ("", "nan")),
                          r["cost"][i], r["n_tests"][i]) for i in range(len(r["y"]))]


# --------------------------------------------------------------------------
# Part A - PPO
# --------------------------------------------------------------------------

def part_a():
    task = load_named_task(TASK)
    folds = list(iter_folds(task))
    jobs = [(f, rho) for f in folds for rho in RHOS]
    results = Parallel(n_jobs=config.N_JOBS, verbose=5)(
        delayed(ppo_job)(TASK, f, LAM, rho, save_policy=True) for f, rho in jobs)
    by_key = {(r["seed"], r["fold"], r["rho"]): r for r in results}

    amb_rows, ctrl_rows, patient_rows = [], [], []

    def keep(f, rho, method, recs, p_ref):
        patient_rows.extend(dict(pid=int(f.test_rows[r.patient]), seed=f.seed, fold=f.fold, rho=rho,
                                 method=method, y=r.y, pred=r.pred, cost=r.cost, n_tests=r.n_tests,
                                 path="-".join(map(str, r.path)), p_ref=float(p_ref[r.patient]))
                            for r in recs)

    for f in folds:
        p_ref = full_panel_proba(f.X_train, f.train.y, f.X_test)
        bins = ambiguity_bin(p_ref)
        masked = B.MaskedClassifier(f, seed=f.seed)
        base = records_from(by_key[(f.seed, f.fold, 1.0)])
        for rho in RHOS:
            recs = records_from(by_key[(f.seed, f.fold, rho)])
            ntests = np.array([r.n_tests for r in recs])
            for b in range(len(BIN_LABELS)):
                m = bins == b
                if m.any():
                    amb_rows.append(dict(seed=f.seed, fold=f.fold, rho=rho, bin=b, bin_label=BIN_LABELS[b],
                                         n=int(m.sum()), mean_tests=ntests[m].mean()))
            ctrl_rows.append(dict(seed=f.seed, fold=f.fold, rho=rho, method=f"PPO trained at rho={rho:g}",
                                  **compute_metrics(recs, LAM, rho)))
            keep(f, rho, "PPO", recs, p_ref)
            # threshold-only control: rho = 1 paths, decision re-made for this rho
            ctrl = []
            for r in base:
                ordered = np.zeros(task.n_tests, bool)
                ordered[list(r.path)] = True
                p = masked.proba(f.X_test[r.patient], ordered)
                ctrl.append(EpisodeRecord(r.patient, r.y, int(B.bayes_decision(p, rho)), r.path, r.cost, r.n_tests))
            ctrl_rows.append(dict(seed=f.seed, fold=f.fold, rho=rho, method="threshold-only control",
                                  **compute_metrics(ctrl, LAM, rho)))
            keep(f, rho, "threshold-only control", ctrl, p_ref)
    save_table(pd.DataFrame(amb_rows), "e3_ppo_by_ambiguity")
    save_table(pd.DataFrame(ctrl_rows), "e3_control")
    pd.DataFrame(patient_rows).to_csv(config.RESULTS_DIR / "e3_patient_records.csv.gz", index=False)


# --------------------------------------------------------------------------
# Part B - exact optimum of the reduced problem
# --------------------------------------------------------------------------

def part_b():
    amb_rows, ctrl_rows, patient_rows = [], [], []
    for seed in config.TABULAR_SEEDS:
        P1 = reduced_problem(seed, LAM, 1.0)
        task, tr, te = P1["task"], P1["train_idx"], P1["test_idx"]
        # ambiguity: full-panel LR (all 30 features); out-of-fold for training patients
        Xtr, Xte = task.X[tr], task.X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        p_te = full_panel_proba((Xtr - mu) / sd, task.y[tr], (Xte - mu) / sd)
        p_tr = cross_val_predict(LogisticRegression(max_iter=5000), (Xtr - mu) / sd, task.y[tr],
                                 cv=5, method="predict_proba")[:, 1]
        sol1 = T.ExactSolver(P1["mdp"], P1["Btr"], P1["ytr"])
        for rho in RHOS:
            P = reduced_problem(seed, LAM, rho)
            mdp = P["mdp"]
            sol = T.ExactSolver(mdp, P["Btr"], P["ytr"])
            for part, Bm, y, p in (("train", P["Btr"], P["ytr"], p_tr), ("held-out", P["Bte"], P["yte"], p_te)):
                v, nt, _ = T.evaluate_policy(mdp, *T.exact_policy_fns(sol), Bm, y)
                bins = ambiguity_bin(p)
                for b in range(len(BIN_LABELS)):
                    m = bins == b
                    if m.any():
                        amb_rows.append(dict(seed=seed, part=part, rho=rho, bin=b, bin_label=BIN_LABELS[b],
                                             n=int(m.sum()), mean_tests=nt[m].mean()))
                # control: rho = 1 optimal test paths, Bayes decision for this rho at the stopping state
                choose1, known1, _ = T.exact_policy_fns(sol1)

                def ctrl_choose(s, _c=choose1):
                    a = _c(s)
                    if a < mdp.K:
                        return a
                    p1 = sol1.p1[s]
                    return mdp.DIAG1 if rho * p1 > 1 - p1 else mdp.DIAG0

                def ctrl_fallback(s):
                    p1 = sol1.p1[s]
                    return mdp.DIAG1 if rho * p1 > 1 - p1 else mdp.DIAG0

                v_c, nt_c, _ = T.evaluate_policy(mdp, ctrl_choose, known1, ctrl_fallback, Bm, y)
                if part == "held-out":
                    r_opt, _, _ = T.evaluate_policy(mdp, *T.exact_policy_fns(sol), Bm, y, per_patient=True)
                    r_ctl, _, _ = T.evaluate_policy(mdp, ctrl_choose, known1, ctrl_fallback, Bm, y,
                                                    per_patient=True)
                    patient_rows.extend(dict(seed=seed, rho=rho, pid=int(i), p_ref=float(pp), n_tests=int(a),
                                             n_tests_control=int(c), ret=float(ro), ret_control=float(rc))
                                        for i, pp, a, c, ro, rc in zip(te, p, nt, nt_c, r_opt, r_ctl))
                ctrl_rows.append(dict(seed=seed, part=part, rho=rho, optimal_return=v, control_return=v_c,
                                      optimal_tests=nt.mean(), control_tests=nt_c.mean()))
    save_table(pd.DataFrame(amb_rows), "e3_exact_by_ambiguity")
    save_table(pd.DataFrame(ctrl_rows), "e3_exact_control")
    save_table(pd.DataFrame(patient_rows), "e3_exact_patient")


def main():
    config.ensure_dirs()
    part_b()
    part_a()


if __name__ == "__main__":
    main()
