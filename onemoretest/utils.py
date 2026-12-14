"""Small helpers shared by the experiments: seeding, splits, folds, saving."""

from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config
from .data import DiagnosisTask, Standardizer


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def cv_splits(y: np.ndarray, seed: int, n_folds: int = config.N_FOLDS):
    """Stratified K-fold splits; returns a list of (train_idx, test_idx)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


@dataclass
class Fold:
    """Everything a method needs for one train/test split.

    ``X_*`` are standardised with training statistics (NaN = missing).
    ``fit_idx`` / ``val_idx`` split the training part further; the
    validation part is used for every choice a method makes (PPO early
    stopping, baseline thresholds), so held-out patients never influence one.
    ``train_rows`` / ``test_rows`` are the patients' row numbers in the full
    dataset: the patient is the unit of every split and of all statistics.
    """

    task: DiagnosisTask
    train: DiagnosisTask
    test: DiagnosisTask
    X_train: np.ndarray
    X_test: np.ndarray
    fit_idx: np.ndarray
    val_idx: np.ndarray
    seed: int
    fold: int
    train_rows: np.ndarray | None = None
    test_rows: np.ndarray | None = None


def make_fold(task: DiagnosisTask, train_idx, test_idx, seed: int, fold: int) -> Fold:
    train, test = task.subset(train_idx), task.subset(test_idx)
    scaler = Standardizer().fit(train.X)
    fit_idx, val_idx = train_test_split(
        np.arange(train.n_patients), test_size=config.VAL_FRACTION,
        stratify=train.y, random_state=seed)
    return Fold(task, train, test, scaler.transform(train.X), scaler.transform(test.X),
                np.sort(fit_idx), np.sort(val_idx), seed, fold,
                np.asarray(train_idx), np.asarray(test_idx))


def inner_fold(fold: Fold) -> Fold:
    """The validation split of a fold's training part, shaped like a Fold.

    'train' = the fit patients, 'test' = the validation patients. Used to
    choose a baseline's knob without looking at the fold's held-out patients.
    """
    fit, val = fold.fit_idx, fold.val_idx
    return Fold(fold.task, fold.train.subset(fit), fold.train.subset(val),
                fold.X_train[fit], fold.X_train[val], fit, val, fold.seed, fold.fold,
                fold.train_rows[fit] if fold.train_rows is not None else None,
                fold.train_rows[val] if fold.train_rows is not None else None)


def iter_folds(task: DiagnosisTask, seeds=config.SEEDS):
    """Yield a ``Fold`` for every (seed, fold) of the cross-validation protocol."""
    for seed in seeds:
        for f, (tr, te) in enumerate(cv_splits(task.y, seed)):
            yield make_fold(task, tr, te, seed, f)


def save_table(df: pd.DataFrame, name: str) -> None:
    """Save a results table as CSV under ``results/``."""
    config.ensure_dirs()
    path = config.RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"  saved {path.relative_to(config.ROOT)}  ({len(df)} rows)")


def save_json(obj, name: str, folder=None) -> None:
    folder = folder or config.RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / name, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


@contextmanager
def timer(label: str):
    t0 = time.time()
    yield
    print(f"  [{label}] {time.time() - t0:.1f}s")


def fold_env(fold: Fold, part: str, lam: float, rho: float, **kwargs):
    """Build a ``DiagnosisEnv`` over one part of a fold.

    part = 'fit'   training patients minus the validation split (PPO trains here)
           'val'   validation split (early stopping)
           'train' the whole training part (baselines, tabular methods)
           'test'  held-out patients (all reported numbers)
    """
    from .env import DiagnosisEnv

    if part == "test":
        X, y, avail = fold.X_test, fold.test.y, fold.test.available
    else:
        idx = {"fit": fold.fit_idx, "val": fold.val_idx,
               "train": np.arange(fold.train.n_patients)}[part]
        X, y, avail = fold.X_train[idx], fold.train.y[idx], fold.train.available[idx]
    return DiagnosisEnv(X, y, fold.task.groups, fold.task.costs, lam, rho,
                        free_features=fold.task.free_features, available=avail, **kwargs)
