"""Episode records, metrics and confidence intervals.

Every method (RL agent or baseline) produces a list of ``EpisodeRecord``s --
one per held-out patient -- and every number in the report is computed from
those records by ``compute_metrics``. Keeping one metric function for all
methods is what makes the comparisons fair.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .env import DiagnosisEnv

# A policy maps (observation, legal-action mask) -> action id.
Policy = Callable[[np.ndarray, np.ndarray], int]


@dataclass
class EpisodeRecord:
    patient: int          # row index inside the evaluated subset
    y: int                # true label
    pred: int             # diagnosis given
    path: tuple           # tests ordered, in order
    cost: float           # total (normalised) test cost paid
    n_tests: int
    forced: bool = False  # episode cut off without a diagnosis (ablation only)


def rollout(env: DiagnosisEnv, policy: Policy, patients) -> list[EpisodeRecord]:
    """Run ``policy`` once on each patient in ``patients`` (deterministic)."""
    records = []
    for i in patients:
        obs, info = env.reset(options={"patient": int(i)})
        done = False
        while not done:
            action = policy(obs, env.action_masks())
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        records.append(EpisodeRecord(
            patient=int(i), y=info["y"], pred=int(info["pred"]), path=tuple(info["path"]),
            cost=info["cost"], n_tests=info["n_tests"], forced=bool(info.get("forced", False))))
    return records


def compute_metrics(records: list[EpisodeRecord], lam: float, rho: float,
                    weights: np.ndarray | None = None) -> dict:
    """Diagnostic quality, testing cost and expected return of a set of episodes.

    ``weights`` (optional, one per record) re-weights patients, e.g. to
    evaluate at a different disease prevalence (experiment E4b).
    """
    y = np.array([r.y for r in records])
    pred = np.array([r.pred for r in records])
    cost = np.array([r.cost for r in records])
    ntest = np.array([r.n_tests for r in records])
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()

    tp = w[(y == 1) & (pred == 1)].sum()
    fn = w[(y == 1) & (pred == 0)].sum()
    tn = w[(y == 0) & (pred == 0)].sum()
    fp = w[(y == 0) & (pred == 1)].sum()
    sens = tp / (tp + fn) if tp + fn > 0 else np.nan
    spec = tn / (tn + fp) if tn + fp > 0 else np.nan
    error_loss = fp * 1.0 + fn * rho                       # expected misdiagnosis loss
    mean_cost = float((w * cost).sum())
    return {
        "n": len(y),
        "accuracy": tp + tn,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": np.nanmean([sens, spec]),
        "ppv": tp / (tp + fp) if tp + fp > 0 else np.nan,
        "mean_cost": mean_cost,
        "mean_tests": float((w * ntest).sum()),
        "error_loss": error_loss,
        "expected_return": -(error_loss + lam * mean_cost),
        "forced_rate": float((w * np.array([r.forced for r in records])).sum()),
    }


def records_frame(records: list[EpisodeRecord], **extra) -> pd.DataFrame:
    """Per-patient records as a DataFrame (``extra`` columns are broadcast)."""
    df = pd.DataFrame([asdict(r) for r in records])
    df["path"] = df["path"].apply(lambda p: "-".join(map(str, p)))
    for k, v in extra.items():
        df[k] = v
    return df


# --------------------------------------------------------------------------
# Aggregation over runs (folds x seeds)
# --------------------------------------------------------------------------

def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Mean and percentile-bootstrap (1 - alpha) CI of the run-level values."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    if len(v) == 1:
        return v[0], v[0], v[0]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return v.mean(), lo, hi


def aggregate(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean and 95% bootstrap CI of each metric, grouped by ``by``.

    ``df`` has one row per run (e.g. one fold of one seed); the CI therefore
    reflects variation across folds and seeds.
    """
    rows = []
    for key, g in df.groupby(by, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["runs"] = len(g)
        for m in metrics:
            mean, lo, hi = bootstrap_ci(g[m].values)
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)
