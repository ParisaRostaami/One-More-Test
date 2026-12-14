"""Non-RL baselines (B1-B5) and the probability models they rely on.

B1  Full panel           every available test, then a classifier decides
B2  Static panel         the same first-k tests for every patient (sweep k)
B3  Confidence stopping  fixed test order, stop as soon as the expected
                         misdiagnosis loss is below a threshold tau (sweep tau)
B4  Decision tree        a tree is itself a test-ordering policy: a patient
                         pays for the tests on its root-to-leaf path (sweep depth)
B5  Random order         like B3 but tests come in a random order (sanity floor)

All baselines use the same decision rule as the RL reward: predict disease
when rho * p > 1 - p, i.e. when p > 1 / (1 + rho). That is the Bayes-optimal
decision for a false-negative cost rho and a false-positive cost 1.

Every function returns ``EpisodeRecord``s, so baselines are scored by the
same ``compute_metrics`` as the agents.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from .evaluation import EpisodeRecord
from .utils import Fold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# tau up to 1.0: with rho = 5 the loss of guessing can exceed 0.5, and tau = 1 means "never test"
TAU_GRID = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0)
TREE_DEPTHS = (1, 2, 3, 4, 5, 6, 8)


# --------------------------------------------------------------------------
# Small building blocks
# --------------------------------------------------------------------------

def bayes_decision(p: np.ndarray, rho: float) -> np.ndarray:
    """Predict 1 when the expected loss of saying 0 (rho * p) exceeds that of saying 1 (1 - p)."""
    return (np.asarray(p) > 1.0 / (1.0 + rho)).astype(int)


def decision_loss(p: np.ndarray, rho: float) -> np.ndarray:
    """Expected misdiagnosis loss of the best diagnosis given probability p."""
    p = np.asarray(p)
    return np.minimum(rho * p, 1.0 - p)


def _lr() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=5000)


def _clean(X: np.ndarray) -> np.ndarray:
    """Missing / hidden values -> 0 (= training mean after standardisation)."""
    return np.nan_to_num(X, nan=0.0)


class PriorModel:
    """'Classifier' with no features: always predicts the training prevalence."""

    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


def _cols(fold: Fold, tests) -> list[int]:
    cols = list(fold.task.free_features)
    for k in tests:
        cols += fold.task.groups[k]
    return cols


def _masked_X(fold: Fold, X: np.ndarray, avail: np.ndarray, tests) -> np.ndarray:
    """Features of ``tests`` (+ free features); unavailable tests read as 0."""
    Z = _clean(X[:, _cols(fold, tests)]).copy()
    col = len(fold.task.free_features)
    for k in tests:
        width = len(fold.task.groups[k])
        Z[~avail[:, k], col:col + width] = 0.0
        col += width
    return Z


def _fit(X, y):
    return PriorModel().fit(X, y) if X.shape[1] == 0 else _lr().fit(X, y)


def _record(i, y, pred, tests, avail_row, costs) -> EpisodeRecord:
    path = tuple(int(k) for k in tests if avail_row[k])
    return EpisodeRecord(int(i), int(y), int(pred), path, float(costs[list(path)].sum()), len(path))


# --------------------------------------------------------------------------
# Test ordering: greedy, cost-aware, chosen on training data only
# --------------------------------------------------------------------------

def greedy_test_order(fold: Fold, seed: int = 0) -> list[int]:
    """Order tests by (drop in cross-validated log-loss) / (test cost).

    Uses only the training part of the fold, with an inner 5-fold CV, so the
    order never peeks at held-out patients.
    """
    X, y, avail = fold.X_train, fold.train.y, fold.train.available
    costs = np.maximum(fold.task.costs, 1e-3)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)

    def cv_logloss(tests):
        Z = _masked_X(fold, X, avail, tests)
        if Z.shape[1] == 0:
            p = np.full(len(y), y.mean())
        else:
            p = cross_val_predict(_lr(), Z, y, cv=inner, method="predict_proba")[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    order, remaining = [], list(range(fold.task.n_tests))
    current = cv_logloss(order)
    while remaining:
        scores = {k: (current - cv_logloss(order + [k])) / costs[k] for k in remaining}
        best = max(scores, key=scores.get)
        order.append(best)
        remaining.remove(best)
        current = cv_logloss(order)
    return order


# --------------------------------------------------------------------------
# Masked classifier: one logistic regression that accepts ANY subset of tests
# --------------------------------------------------------------------------

class MaskedClassifier:
    """Logistic regression on [revealed values, which-tests-ordered flags].

    Trained on randomly masked copies of the training patients, so it gives
    a probability for any subset of ordered tests. Used by B5, by the
    threshold-only control in E3 and by the web demo's evidence meter.
    """

    def __init__(self, fold: Fold, n_masks: int = 20, seed: int = 0):
        self.fold = fold
        self.K = fold.task.n_tests
        rng = np.random.default_rng(seed)
        X, y, avail = fold.X_train, fold.train.y, fold.train.available
        rows, labels = [], []
        for _ in range(n_masks):
            size = rng.integers(0, self.K + 1, size=len(y))
            for i in range(len(y)):
                tests = rng.permutation(self.K)[: size[i]]
                ordered = np.zeros(self.K, bool)
                ordered[tests] = True
                rows.append(self.features(X[i], ordered & avail[i]))
                labels.append(y[i])
        self.model = _lr().fit(np.array(rows), np.array(labels))

    def features(self, x_row: np.ndarray, ordered: np.ndarray) -> np.ndarray:
        values = np.zeros(x_row.shape[0])
        cols = _cols(self.fold, np.flatnonzero(ordered))
        values[cols] = np.nan_to_num(x_row[cols], nan=0.0)
        return np.concatenate([values, ordered.astype(float)])

    def proba(self, x_row: np.ndarray, ordered: np.ndarray) -> float:
        return float(self.model.predict_proba(self.features(x_row, ordered)[None])[0, 1])

    def proba_from_obs(self, obs: np.ndarray) -> float:
        """Same as ``proba`` but reads an environment observation directly."""
        d = self.fold.X_train.shape[1]
        return float(self.model.predict_proba(obs[None, : d + self.K].astype(float))[0, 1])


# --------------------------------------------------------------------------
# B1 - full panel
# --------------------------------------------------------------------------

def full_panel(fold: Fold, rho: float) -> dict[str, list[EpisodeRecord]]:
    """Logistic regression and gradient-boosted trees on every available test."""
    all_tests = list(range(fold.task.n_tests))
    Ztr = _masked_X(fold, fold.X_train, fold.train.available, all_tests)
    Zte = _masked_X(fold, fold.X_test, fold.test.available, all_tests)
    out = {}
    models = {"B1 full panel (LR)": _lr(),
              "B1 full panel (GBT)": HistGradientBoostingClassifier(random_state=fold.seed)}
    for name, model in models.items():
        p = model.fit(Ztr, fold.train.y).predict_proba(Zte)[:, 1]
        pred = bayes_decision(p, rho)
        out[name] = [_record(i, fold.test.y[i], pred[i], all_tests, fold.test.available[i], fold.task.costs)
                     for i in range(fold.test.n_patients)]
    return out


# --------------------------------------------------------------------------
# B2 / B3 - fixed order with one classifier per prefix
# --------------------------------------------------------------------------

class PrefixModels:
    """``models[k]`` sees the free features plus the first k tests in ``order``."""

    def __init__(self, fold: Fold, order: list[int]):
        self.fold, self.order = fold, order
        self.models = [_fit(_masked_X(fold, fold.X_train, fold.train.available, order[:k]), fold.train.y)
                       for k in range(len(order) + 1)]

    def test_probas(self) -> np.ndarray:
        """(n_test, K+1) probability after each prefix length."""
        f = self.fold
        return np.column_stack([
            self.models[k].predict_proba(_masked_X(f, f.X_test, f.test.available, self.order[:k]))[:, 1]
            for k in range(len(self.order) + 1)])


def static_panel(fold: Fold, prefix: PrefixModels, rho: float) -> dict[int, list[EpisodeRecord]]:
    """B2: every patient receives the first k tests of the fixed order."""
    P = prefix.test_probas()
    out = {}
    for k in range(P.shape[1]):
        pred = bayes_decision(P[:, k], rho)
        out[k] = [_record(i, fold.test.y[i], pred[i], prefix.order[:k], fold.test.available[i], fold.task.costs)
                  for i in range(fold.test.n_patients)]
    return out


def confidence_stopping(fold: Fold, prefix: PrefixModels, rho: float,
                        taus=TAU_GRID) -> dict[float, list[EpisodeRecord]]:
    """B3: walk down the fixed order and stop once decision_loss(p) <= tau."""
    P = prefix.test_probas()
    K = P.shape[1] - 1
    out = {}
    for tau in taus:
        recs = []
        for i in range(fold.test.n_patients):
            k = next((k for k in range(K + 1) if decision_loss(P[i, k], rho) <= tau), K)
            pred = bayes_decision(P[i, k], rho)
            recs.append(_record(i, fold.test.y[i], pred, prefix.order[:k], fold.test.available[i], fold.task.costs))
        out[tau] = recs
    return out


# --------------------------------------------------------------------------
# B4 - decision tree
# --------------------------------------------------------------------------

def decision_trees(fold: Fold, rho: float, depths=TREE_DEPTHS) -> dict[int, list[EpisodeRecord]]:
    """B4: a cost-sensitive tree (class weight rho on disease) per depth.

    Missing values are mean-imputed (0), which is what a static tree must do
    when a test is unavailable.
    """
    col_to_test = {c: k for k, cols in enumerate(fold.task.groups) for c in cols}
    Xtr, Xte = _clean(fold.X_train), _clean(fold.X_test)
    out = {}
    for depth in depths:
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5,
                                      class_weight={0: 1.0, 1: rho}, random_state=fold.seed)
        tree.fit(Xtr, fold.train.y)
        pred = tree.predict(Xte)
        node_paths = tree.decision_path(Xte)
        feat = tree.tree_.feature
        recs = []
        for i in range(fold.test.n_patients):
            nodes = node_paths.indices[node_paths.indptr[i]:node_paths.indptr[i + 1]]
            tests = []
            for node in nodes:
                c = feat[node]
                if c >= 0 and c in col_to_test and col_to_test[c] not in tests:
                    tests.append(col_to_test[c])
            recs.append(_record(i, fold.test.y[i], pred[i], tests, fold.test.available[i], fold.task.costs))
        out[depth] = recs
    return out


# --------------------------------------------------------------------------
# B5 - random order + confidence stopping
# --------------------------------------------------------------------------

def random_order_stopping(fold: Fold, masked: MaskedClassifier, rho: float,
                          taus=TAU_GRID, seed: int = 0) -> dict[float, list[EpisodeRecord]]:
    """B5: a fresh random test order per patient; same stopping rule as B3.

    The probability after each prefix of a patient's random order does not
    depend on tau, so it is computed once and every tau just picks a
    different stopping point along the same sequence.
    """
    K = fold.task.n_tests
    rng = np.random.default_rng(seed)
    sequences = []                                  # (available tests in order, probs after each prefix)
    for i in range(fold.test.n_patients):
        avail = fold.test.available[i]
        order = [int(k) for k in rng.permutation(K) if avail[k]]
        ordered = np.zeros(K, bool)
        probs = [masked.proba(fold.X_test[i], ordered)]
        for k in order:
            ordered[k] = True
            probs.append(masked.proba(fold.X_test[i], ordered))
        sequences.append((order, np.array(probs)))

    out = {}
    for tau in taus:
        recs = []
        for i, (order, probs) in enumerate(sequences):
            stop = next((j for j in range(len(probs)) if decision_loss(probs[j], rho) <= tau), len(probs) - 1)
            recs.append(_record(i, fold.test.y[i], bayes_decision(probs[stop], rho), order[:stop],
                                fold.test.available[i], fold.task.costs))
        out[tau] = recs
    return out
