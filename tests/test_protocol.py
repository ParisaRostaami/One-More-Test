"""Checks for the revised evaluation protocol.

* patient-level statistics treat the patient, not the run, as the unit
* knobs chosen "on validation" never look at the held-out patients
* the reduced problem chooses its tests from the training split only
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from onemoretest import patient_stats as S
from onemoretest.utils import inner_fold, iter_folds


def test_patient_table_averages_over_seeds():
    recs = pd.DataFrame({"pid": [7, 7, 7, 9, 9, 9], "y": [1, 1, 1, 0, 0, 0],
                         "pred": [1, 0, 1, 0, 0, 1], "cost": [0.2, 0.4, 0.3, 0.1, 0.1, 0.1],
                         "n_tests": [2, 4, 3, 1, 1, 1]})
    t = S.patient_table(recs, lam=0.1, rho=5.0).set_index("pid")
    assert len(t) == 2                                    # one row per patient, not per run
    assert np.isclose(t.loc[7, "correct"], 2 / 3)
    assert np.isclose(t.loc[7, "cost"], 0.3)
    # return of patient 7: mean of -(0.1*cost + error), error = 5 for the one missed disease
    assert np.isclose(t.loc[7, "ret"], -(0.1 * 0.3 + 5 / 3))
    m = S.point_metrics(t)
    assert np.isclose(m["sensitivity"], 2 / 3) and np.isclose(m["specificity"], 2 / 3)


def test_bootstrap_keeps_class_counts():
    y = np.array([1] * 30 + [0] * 70)
    for idx in S.bootstrap_indices(y, n_boot=20, seed=1):
        assert (y[idx] == 1).sum() == 30 and len(idx) == 100


def test_sign_flip_p():
    rng = np.random.default_rng(0)
    assert S.sign_flip_p(rng.normal(0.5, 1, 200), n_perm=2000) < 0.01
    assert S.sign_flip_p(rng.normal(0.0, 1, 200), n_perm=2000) > 0.05
    assert S.sign_flip_p(np.zeros(50)) == 1.0


def test_inner_fold_is_inside_the_training_fold():
    from experiments.common import load_named_task
    fold = next(iter(iter_folds(load_named_task("breast_cancer"), seeds=(0,))))
    inner = inner_fold(fold)
    held_out = set(fold.test_rows)
    assert held_out.isdisjoint(inner.train_rows) and held_out.isdisjoint(inner.test_rows)
    assert set(inner.train_rows).isdisjoint(inner.test_rows)


def test_validation_choice_ignores_held_out_labels():
    """Scrambling the held-out labels must not change the tau / depth chosen on validation."""
    from experiments.common import baseline_rows, load_named_task
    fold = next(iter(iter_folds(load_named_task("breast_cancer"), seeds=(0,))))
    rng = np.random.default_rng(0)
    scrambled = replace(fold, test=replace(fold.test, y=rng.permutation(fold.test.y)))

    def chosen(f):
        rows, _ = baseline_rows("breast_cancer", f, 1.0, lambdas=(0.1, 1.0))
        return [(r["method"], r["lam"], r["param"]) for r in rows if "validation" in r["method"]]
    assert chosen(fold) == chosen(scrambled)


def test_reduced_problem_selects_tests_on_training_split():
    from experiments.common import reduced_problem, select_tests_in_split
    from onemoretest import config
    P = reduced_problem(0, 0.1, 5.0)
    task, tr = P["task"], P["train_idx"]
    again = select_tests_in_split(task.X[tr], task.y[tr], task.representative, config.TABULAR_N_TESTS, 0)
    assert again == P["tests"] and len(set(tr) & set(P["test_idx"])) == 0
