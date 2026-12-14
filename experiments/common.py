"""Shared machinery for the experiment scripts.

* ``load_named_task``   'breast_cancer', 'breast_cancer:effort', 'heart:cleveland', ...
* ``ppo_job``           train + evaluate one PPO agent; results are cached on
                        disk so an interrupted run resumes where it stopped
* ``baseline_rows``     all baselines (B1-B5) on one fold, as table rows
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from onemoretest import baselines as B
from onemoretest import config
from onemoretest.data import load_heart, load_wdbc
from onemoretest.evaluation import compute_metrics, records_frame
from onemoretest.ppo_agent import evaluate_agent, train_ppo

CACHE_DIR = config.RESULTS_DIR / "cache"
METRICS = ["accuracy", "sensitivity", "specificity", "balanced_accuracy", "ppv",
           "mean_cost", "mean_tests", "error_loss", "expected_return"]


def load_named_task(name: str):
    """'breast_cancer[:scheme]' or 'heart[:site]'."""
    base, _, option = name.partition(":")
    if base == "breast_cancer":
        return load_wdbc(option or "uniform")
    if base == "heart":
        task = load_heart()
        if option:
            task = task.subset(np.flatnonzero(task.site == option))
            task.name = f"heart:{option}"
        return task
    raise ValueError(name)


# --------------------------------------------------------------------------
# PPO runs with an on-disk cache
# --------------------------------------------------------------------------

def _cache_path(key: dict):
    settings = {"ppo": config.PPO_KWARGS, "steps": config.PPO_TIMESTEPS, "noise": config.PPO_OBS_NOISE,
                "every": config.PPO_EVAL_EVERY, "envs": config.PPO_N_ENVS, "quick": config.QUICK}
    blob = json.dumps({**key, **settings}, sort_keys=True, default=str)
    return CACHE_DIR / f"{hashlib.md5(blob.encode()).hexdigest()}.json"


def ppo_job(task_name: str, fold, lam: float, rho: float, variant: str = "PPO",
            save_policy: bool = False, **train_kwargs) -> dict:
    """Train one agent on ``fold`` and evaluate it on the fold's held-out patients.

    ``variant`` is a label ('PPO', 'PPO no masking', ...) and ``train_kwargs``
    go to ``train_ppo`` (e.g. use_masking=False). Returns a dict with the
    metrics, the per-patient records and the validation curve.
    """
    key = dict(task=task_name, seed=fold.seed, fold=fold.fold, lam=lam, rho=rho, variant=variant,
               kw={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in train_kwargs.items()})
    path = _cache_path(key)
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    eval_kw = {k: train_kwargs[k] for k in ("use_masking", "env_kwargs") if k in train_kwargs}
    agent = train_ppo(fold, lam, rho, seed=fold.seed * 10 + fold.fold, **train_kwargs)
    recs = evaluate_agent(agent, fold, **eval_kw)
    out = {
        **{k: v for k, v in key.items() if k != "kw"},
        "method": variant,
        **compute_metrics(recs, lam, rho),
        "best_step": agent.best_step,
        "train_seconds": agent.train_seconds,
        "val_curve": agent.val_curve,
        "records": records_frame(recs).to_dict(orient="list"),
    }
    if save_policy:
        out["policy"] = agent.policy.to_json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, default=float)
    return out


def load_policy(result: dict):
    """Rebuild a NumpyPolicy from a cached result that was saved with save_policy=True."""
    from onemoretest.ppo_agent import NumpyPolicy
    w = result["policy"]
    return NumpyPolicy([np.array(w[k]) for k in ("W1", "b1", "W2", "b2", "Wout", "bout")])


# --------------------------------------------------------------------------
# Baselines on one fold
# --------------------------------------------------------------------------

def _records_frame(recs, split, /, **keys) -> pd.DataFrame:
    """Per-patient outcomes with the patient's row number in the full dataset."""
    df = pd.DataFrame({"pid": split.test_rows[[r.patient for r in recs]],
                       "y": [r.y for r in recs], "pred": [r.pred for r in recs],
                       "cost": [r.cost for r in recs], "n_tests": [r.n_tests for r in recs],
                       "path": ["-".join(map(str, r.path)) for r in recs]})
    for k, v in keys.items():
        df[k] = v
    return df


def _pick_on_validation(candidates: dict, lam: float, rho: float):
    """Knob with the best validation expected return (ties -> the cheaper one)."""
    scored = []
    for knob, recs in candidates.items():
        m = compute_metrics(recs, lam, rho)
        scored.append((m["expected_return"], -m["mean_cost"], knob))
    return max(scored)[2]


def baseline_rows(task_name: str, fold, rho: float, lambdas=config.LAMBDAS,
                  lam_for_return: float = config.DEFAULT_LAMBDA):
    """Every baseline on one fold at one rho.

    Returns (rows, records):
      rows     one metrics row per (method, knob): the held-out frontier
      records  per-patient outcomes for every row (patient-level statistics)

    Frontier rows sweep the knob (k, tau or depth) over the held-out patients,
    which is descriptive only. For head-to-head comparisons at a given lambda,
    'B3 (tau chosen on validation)' and 'B4 (depth chosen on validation)' pick
    their knob on the validation split of the training fold (models fit on the
    fit patients, scored on the validation patients); the chosen knob is then
    applied with the models trained on the whole training fold.
    """
    from onemoretest.utils import inner_fold

    rows, recs_all = [], []
    base = dict(task=task_name, seed=fold.seed, fold=fold.fold, rho=rho)

    def add(method, param, recs, lam=lam_for_return):
        rows.append({**base, "lam": lam, "method": method, "param": param, **compute_metrics(recs, lam, rho)})
        recs_all.append(_records_frame(recs, fold, **base, lam=lam, method=method, param=param))

    for name, recs in B.full_panel(fold, rho).items():
        add(name, None, recs)
    order = B.greedy_test_order(fold, seed=fold.seed)
    prefix = B.PrefixModels(fold, order)
    for k, recs in B.static_panel(fold, prefix, rho).items():
        add("B2 static panel", k, recs)
    b3 = B.confidence_stopping(fold, prefix, rho)
    for tau, recs in b3.items():
        add("B3 confidence stopping", tau, recs)
    b4 = B.decision_trees(fold, rho)
    for depth, recs in b4.items():
        add("B4 decision tree", depth, recs)
    masked = B.MaskedClassifier(fold, seed=fold.seed)
    for tau, recs in B.random_order_stopping(fold, masked, rho, seed=fold.seed).items():
        add("B5 random order", tau, recs)

    # ---- knobs frozen inside the training fold (validation split) ----------
    inner = inner_fold(fold)
    inner_prefix = B.PrefixModels(inner, B.greedy_test_order(inner, seed=fold.seed))
    b3_val = B.confidence_stopping(inner, inner_prefix, rho)
    b4_val = B.decision_trees(inner, rho)
    for lam in lambdas:
        tau = _pick_on_validation(b3_val, lam, rho)
        add("B3 (tau chosen on validation)", tau, b3[tau], lam=lam)
        depth = _pick_on_validation(b4_val, lam, rho)
        add("B4 (depth chosen on validation)", depth, b4[depth], lam=lam)
    return rows, pd.concat(recs_all, ignore_index=True)


# --------------------------------------------------------------------------
# The reduced (tabular) problem shared by E2 and E3
# --------------------------------------------------------------------------

def select_tests_in_split(X: np.ndarray, y: np.ndarray, columns: list[int], k: int, seed: int) -> list[int]:
    """Greedy forward choice of k tests using only the training split.

    Each candidate test contributes one column (its "worst" value). At every
    step the test that most lowers the 5-fold cross-validated log-loss of a
    logistic regression (on the training patients only) is added.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    def logloss(sel):
        Z = X[:, [columns[t] for t in sel]]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), Z, y,
                              cv=cv, method="predict_proba")[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    chosen: list[int] = []
    while len(chosen) < k:
        best = min((t for t in range(len(columns)) if t not in chosen), key=lambda t: logloss(chosen + [t]))
        chosen.append(best)
    return chosen


def reduced_problem(seed: int, lam: float, rho: float):
    """Breast cancer reduced to 5 tests x 3 bins, split 400 train / 169 held out.

    Every data-dependent choice is made on the 400 training patients only:
    which 5 tests to keep (greedy, cross-validated within the training split)
    and the tertile bin edges. The held-out 169 patients are used only for
    evaluation.

    Returns a dict with the discretised bins, labels, the ReducedMDP and the
    raw train/test indices (so other code can compute e.g. ambiguity scores).
    """
    from onemoretest import tabular as T

    task = load_wdbc("uniform")
    idx = np.random.default_rng(seed).permutation(task.n_patients)
    tr, te = idx[:config.TABULAR_TRAIN_SIZE], idx[config.TABULAR_TRAIN_SIZE:]
    tests = select_tests_in_split(task.X[tr], task.y[tr], task.representative, config.TABULAR_N_TESTS, seed)
    cols = [task.representative[k] for k in tests]
    disc = T.Discretizer(cols, config.TABULAR_BINS).fit(task.X[tr])
    costs = task.costs[tests] / task.costs[tests].sum()
    mdp = T.ReducedMDP(len(tests), costs, lam, rho, config.TABULAR_BINS)
    return dict(task=task, tests=tests, train_idx=tr, test_idx=te,
                Btr=disc.transform(task.X[tr]), ytr=task.y[tr],
                Bte=disc.transform(task.X[te]), yte=task.y[te], mdp=mdp, costs=costs)
