"""Tests for the exact solver, Q-learning and the baseline decision rules."""

import numpy as np
import pytest

from onemoretest import baselines as B
from onemoretest import tabular as T
from onemoretest.data import load_wdbc
from onemoretest.evaluation import compute_metrics
from onemoretest.utils import iter_folds


# ---------------------------------------------------------------- tabular

def test_one_perfect_test_is_worth_buying():
    """One test that reveals the label exactly: optimal = buy it, then diagnose correctly."""
    Bm = np.array([[0], [1]])
    y = np.array([0, 1])
    mdp = T.ReducedMDP(1, costs=np.array([1.0]), lam=0.1, rho=1.0, n_bins=2)
    sol = T.ExactSolver(mdp, Bm, y)
    assert sol.V[mdp.root] == pytest.approx(-0.1)
    assert sol.policy(mdp.root) == 0                     # order the test


def test_expensive_test_is_skipped():
    Bm = np.array([[0], [1]])
    y = np.array([0, 1])
    mdp = T.ReducedMDP(1, costs=np.array([1.0]), lam=10.0, rho=1.0, n_bins=2)
    sol = T.ExactSolver(mdp, Bm, y)
    assert sol.V[mdp.root] == pytest.approx(-0.5)      # guess: wrong half the time
    assert sol.policy(mdp.root) in (mdp.DIAG0, mdp.DIAG1)


def test_exact_value_matches_policy_evaluation_and_q_learning_converges():
    rng = np.random.default_rng(0)
    Bm = rng.integers(0, 3, size=(60, 2))
    y = (Bm.sum(1) + rng.integers(0, 2, 60) > 2).astype(int)
    mdp = T.ReducedMDP(2, costs=np.array([0.5, 0.5]), lam=0.1, rho=2.0)
    sol = T.ExactSolver(mdp, Bm, y)
    v_eval, _, _ = T.evaluate_policy(mdp, *T.exact_policy_fns(sol), Bm, y)
    assert v_eval == pytest.approx(sol.V[mdp.root])
    q = T.QLearner(mdp, schedule="glie", eps_min=0.01, decay_episodes=2_000, seed=0)
    q.train(Bm, y, 60_000)
    v_q, _, _ = T.evaluate_policy(mdp, *T.q_policy_fns(q), Bm, y)
    assert v_q >= sol.V[mdp.root] - 0.02                 # within 0.02 of optimal
    assert v_q <= sol.V[mdp.root] + 1e-9                 # can never beat the optimum


def test_discretizer_makes_tertiles():
    X = np.arange(30, dtype=float)[:, None]
    bins = T.Discretizer([0]).fit(X).transform(X)[:, 0]
    assert np.bincount(bins).tolist() == [10, 10, 10]


# ---------------------------------------------------------------- baselines

def test_bayes_decision_threshold():
    assert B.bayes_decision([0.49, 0.51], rho=1.0).tolist() == [0, 1]
    assert B.bayes_decision([0.2], rho=5.0).tolist() == [1]          # threshold 1/6
    assert B.decision_loss([0.2], rho=5.0)[0] == pytest.approx(0.8)  # min(1.0, 0.8)


@pytest.fixture(scope="module")
def fold():
    return next(iter_folds(load_wdbc(), seeds=(0,)))


def test_full_panel_pays_full_cost(fold):
    for recs in B.full_panel(fold, rho=1.0).values():
        m = compute_metrics(recs, lam=0.1, rho=1.0)
        assert m["mean_cost"] == pytest.approx(1.0)
        assert m["accuracy"] > 0.9


def test_confidence_stopping_extremes(fold):
    order = list(range(10))
    pm = B.PrefixModels(fold, order)
    out = B.confidence_stopping(fold, pm, rho=1.0, taus=(0.0, 0.5))
    assert compute_metrics(out[0.5], 0.1, 1.0)["mean_cost"] == 0.0   # stops immediately
    assert compute_metrics(out[0.0], 0.1, 1.0)["mean_cost"] > 0.9    # (almost) never confident enough
