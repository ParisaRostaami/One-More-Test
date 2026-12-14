"""Unit tests for the diagnosis environment and the metric function.

Run from the repository root:  python -m pytest -q
"""

import numpy as np
import pytest

from onemoretest.env import DiagnosisEnv
from onemoretest.evaluation import EpisodeRecord, compute_metrics, rollout


def tiny_env(**kw):
    """3 patients, 4 features, 2 tests (columns 0-1 and 2-3); patient 1 lacks test 1."""
    X = np.array([[1.0, 2.0, 3.0, 4.0],
                  [-1.0, -2.0, np.nan, np.nan],   # patient 1: test 1 never recorded
                  [0.5, 0.5, 0.5, 0.5]])
    y = np.array([1, 0, 1])
    groups = [[0, 1], [2, 3]]
    costs = np.array([0.25, 0.75])
    avail = np.array([[1, 1], [1, 0], [1, 1]], dtype=bool)
    params = dict(lam=2.0, rho=5.0, available=avail)
    params.update(kw)
    return DiagnosisEnv(X, y, groups, costs, **params)


def test_reset_hides_everything():
    env = tiny_env()
    obs, info = env.reset(options={"patient": 0})
    assert obs.shape == (4 + 2,)
    assert np.all(obs == 0)
    assert env.action_masks().tolist() == [True, True, True, True]


def test_order_reveals_group_and_charges_cost():
    env = tiny_env()
    env.reset(options={"patient": 0})
    obs, r, term, trunc, info = env.step(1)          # order test 1 (cols 2, 3)
    assert r == pytest.approx(-2.0 * 0.75)
    assert obs[:4].tolist() == [0, 0, 3.0, 4.0]
    assert obs[4:].tolist() == [0, 1]                  # test-ordered flags
    assert not term and not trunc
    assert env.action_masks().tolist() == [True, False, True, True]
    assert info["path"] == [1] and info["cost"] == pytest.approx(0.75)


@pytest.mark.parametrize("patient,action,expected", [
    (0, 3, 0.0),     # disease, diagnose 1 -> correct
    (0, 2, -5.0),    # disease, diagnose 0 -> false negative (-rho)
    (1, 3, -1.0),    # healthy, diagnose 1 -> false positive
    (1, 2, 0.0),     # healthy, diagnose 0 -> correct
])
def test_diagnosis_rewards(patient, action, expected):
    env = tiny_env()
    env.reset(options={"patient": patient})
    _, r, term, _, info = env.step(action)
    assert term and r == expected and info["pred"] == action - 2


def test_unavailable_test_is_masked():
    env = tiny_env()
    env.reset(options={"patient": 1})
    assert env.action_masks().tolist() == [True, False, True, True]


def test_random_masked_policy_is_bounded_and_returns_add_up():
    env = tiny_env()
    rng = np.random.default_rng(0)
    for _ in range(200):
        env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            legal = np.flatnonzero(env.action_masks())
            _, r, term, trunc, info = env.step(rng.choice(legal))
            total += r
            steps += 1
            done = term or trunc
        assert steps <= env.K + 1
        err = 0.0 if info["pred"] == info["y"] else (5.0 if info["y"] == 1 else 1.0)
        assert total == pytest.approx(-(2.0 * info["cost"] + err))


def test_no_mask_invalid_action_is_penalised_then_truncated():
    env = tiny_env(invalid_penalty=0.1)
    env.reset(options={"patient": 0})
    env.step(0)
    _, r, term, trunc, _ = env.step(0)                # re-order the same test
    assert r == pytest.approx(-0.1) and not term
    for _ in range(env.max_steps):
        _, r, term, trunc, info = env.step(0)
        if trunc:
            break
    assert trunc and info["forced"] and info["pred"] == 0   # counted as a miss


def test_free_features_visible_and_mask_can_be_hidden():
    env = tiny_env(free_features=[0], include_test_mask=False)
    obs, _ = env.reset(options={"patient": 2})
    assert obs.shape == (4,) and obs[0] == 0.5 and np.all(obs[1:] == 0)


def test_sample_weights_change_prevalence():
    env = tiny_env(sample_weights=np.array([0.0, 1.0, 0.0]))
    for _ in range(20):
        env.reset()
        assert env.patient == 1


def test_rollout_and_metrics():
    env = tiny_env()
    always_test_then_positive = lambda obs, mask: 0 if mask[0] else 3
    recs = rollout(env, always_test_then_positive, [0, 1, 2])
    assert [r.path for r in recs] == [(0,), (0,), (0,)]
    m = compute_metrics(recs, lam=2.0, rho=5.0)
    assert m["sensitivity"] == 1.0 and m["specificity"] == 0.0
    assert m["mean_cost"] == pytest.approx(0.25)
    assert m["expected_return"] == pytest.approx(-(1 / 3 + 2.0 * 0.25))


def test_weighted_metrics():
    recs = [EpisodeRecord(0, 1, 1, (), 0.0, 0), EpisodeRecord(1, 0, 1, (), 0.0, 0)]
    m = compute_metrics(recs, lam=0.0, rho=1.0, weights=[0.1, 0.9])
    assert m["ppv"] == pytest.approx(0.1)
    assert m["error_loss"] == pytest.approx(0.9)
