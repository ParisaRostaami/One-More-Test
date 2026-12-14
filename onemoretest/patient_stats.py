"""Patient-level statistics.

Repeated cross-validation seeds re-use the same patients, so the 15 runs of a
method (3 seeds x 5 folds) are *not* 15 independent samples. Everything here
therefore works with one number per patient:

1. ``patient_table``   average each patient's outcome over the seeds
                       (every patient is held out once per seed);
2. ``bootstrap``       resample patients (stratified by diagnosis, so the
                       number of patients with disease stays fixed);
3. ``sign_flip_p``     paired permutation test on per-patient differences.

The unit of uncertainty is the patient, which is the unit we would deploy on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 2000
N_PERM = 10000


def error_loss(y, pred, rho: float) -> np.ndarray:
    """Per-episode error penalty: rho for a missed disease, 1 for a false alarm."""
    y, pred = np.asarray(y), np.asarray(pred)
    return np.where(pred == y, 0.0, np.where(y == 1, rho, 1.0))


def patient_table(records: pd.DataFrame, lam: float, rho: float) -> pd.DataFrame:
    """One row per patient: outcomes averaged over the seeds.

    ``records`` needs columns pid, y, pred, cost, n_tests (one row per patient
    per seed). Returns pid, y, cost, n_tests, correct, fn, fp, ret, n_runs.
    """
    r = records.copy()
    r["correct"] = (r["pred"] == r["y"]).astype(float)
    r["fn"] = ((r["y"] == 1) & (r["pred"] == 0)).astype(float)
    r["fp"] = ((r["y"] == 0) & (r["pred"] == 1)).astype(float)
    r["ret"] = -(lam * r["cost"] + error_loss(r["y"], r["pred"], rho))
    out = r.groupby("pid").agg(y=("y", "first"), cost=("cost", "mean"), n_tests=("n_tests", "mean"),
                               correct=("correct", "mean"), fn=("fn", "mean"), fp=("fp", "mean"),
                               ret=("ret", "mean"), n_runs=("y", "size"))
    return out.reset_index()


def point_metrics(t: pd.DataFrame) -> dict:
    """Sensitivity, specificity, cost, tests and return of a patient table."""
    pos, neg = t["y"].values == 1, t["y"].values == 0
    return dict(sensitivity=t["correct"].values[pos].mean(), specificity=t["correct"].values[neg].mean(),
                mean_cost=t["cost"].mean(), mean_tests=t["n_tests"].mean(), expected_return=t["ret"].mean(),
                accuracy=t["correct"].mean())


def bootstrap_indices(y: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Stratified patient bootstrap: yields index arrays (same class counts as y)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def metrics_with_ci(t: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """point_metrics plus 95% percentile intervals from the patient bootstrap."""
    est = point_metrics(t)
    boots = [point_metrics(t.iloc[idx]) for idx in bootstrap_indices(t["y"].values, n_boot, seed)]
    out = {}
    for k, v in est.items():
        lo, hi = np.percentile([b[k] for b in boots], [2.5, 97.5])
        out |= {k: v, f"{k}_lo": lo, f"{k}_hi": hi}
    return out


def sign_flip_p(d: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> float:
    """Two-sided paired permutation p-value for mean(d) = 0 (random sign flips)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Method A minus method B on the same patients.

    Differences in cost, tests and return use all patients; the sensitivity
    difference uses patients with disease, the specificity difference those
    without. Each gets a stratified bootstrap 95% CI and a sign-flip p-value.
    """
    m = a.merge(b, on=["pid", "y"], suffixes=("_a", "_b"))
    y = m["y"].values
    pos, neg = y == 1, y == 0
    diffs = {"d_cost": (m["cost_a"] - m["cost_b"]).values,
             "d_tests": (m["n_tests_a"] - m["n_tests_b"]).values,
             "d_return": (m["ret_a"] - m["ret_b"]).values,
             "d_correct": (m["correct_a"] - m["correct_b"]).values}
    est = {"d_cost": diffs["d_cost"].mean(), "d_tests": diffs["d_tests"].mean(),
           "d_return": diffs["d_return"].mean(),
           "d_sensitivity": diffs["d_correct"][pos].mean(), "d_specificity": diffs["d_correct"][neg].mean()}
    boots = {k: [] for k in est}
    for idx in bootstrap_indices(y, n_boot, seed):
        yy = y[idx]
        for k in ("d_cost", "d_tests", "d_return"):
            boots[k].append(diffs[k][idx].mean())
        dc = diffs["d_correct"][idx]
        boots["d_sensitivity"].append(dc[yy == 1].mean())
        boots["d_specificity"].append(dc[yy == 0].mean())
    pvals = {"d_cost": sign_flip_p(diffs["d_cost"]), "d_tests": sign_flip_p(diffs["d_tests"]),
             "d_return": sign_flip_p(diffs["d_return"]),
             "d_sensitivity": sign_flip_p(diffs["d_correct"][pos]),
             "d_specificity": sign_flip_p(diffs["d_correct"][neg])}
    out = {"n_patients": len(m)}
    for k, v in est.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out |= {k: v, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_p": pvals[k]}
    return out


def mean_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-patient values with a plain (unstratified) bootstrap 95% CI."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def slope_ci(x: np.ndarray, d: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Least-squares slope of d on x with a patient-bootstrap 95% CI."""
    x, d = np.asarray(x, float), np.asarray(d, float)
    slope = lambda xx, dd: np.polyfit(xx, dd, 1)[0]  # noqa: E731
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        boots.append(slope(x[i], d[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(slope(x, d)), float(lo), float(hi)
