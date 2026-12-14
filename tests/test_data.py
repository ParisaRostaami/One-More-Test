"""Checks on the two dataset loaders."""

import numpy as np
import pytest

from onemoretest.data import WDBC_COST_SCHEMES, heart_zip_available, load_heart, load_wdbc
from onemoretest.heart_tests import parse_expense, procedure_cost


@pytest.mark.parametrize("scheme", WDBC_COST_SCHEMES)
def test_breast_cancer_shape_and_costs(scheme):
    t = load_wdbc(scheme)
    assert t.X.shape == (569, 30) and t.y.sum() == 212
    assert t.n_tests == 10 and all(len(g) == 3 for g in t.groups)
    assert t.costs.sum() == pytest.approx(1.0) and np.all(t.costs > 0)
    assert t.available.all()


def test_turney_group_discount():
    expense = parse_expense("chol:\t7.27,\t5.17\nfbs:\t5.20,\t3.10\n")
    # first test of the group at full price, the second at its discount price
    assert procedure_cost(["chol", "fbs"], expense) == pytest.approx(7.27 + 3.10)


@pytest.mark.skipif(not heart_zip_available(), reason="heart+disease.zip not downloaded")
def test_heart_disease_sites_costs_and_availability():
    t = load_heart()
    counts = {s: int((t.site == s).sum()) for s in ("cleveland", "hungary", "switzerland", "va")}
    assert counts == {"cleveland": 303, "hungary": 294, "switzerland": 123, "va": 200}
    assert dict(zip(t.test_names, np.round(t.dollar_costs, 2))) == {
        "blood test": 10.37, "resting ECG": 15.5, "exercise ECG": 89.3, "thallium scan": 103.9, "fluoroscopy": 100.9}
    assert t.costs.sum() == pytest.approx(1.0)
    chol = t.feature_names.index("chol")
    assert np.all(np.isnan(t.X[t.site == "switzerland", chol]))       # cholesterol 0 -> not measured
    fluoro = t.test_names.index("fluoroscopy")
    assert t.available[t.site == "cleveland", fluoro].mean() > 0.95
    assert t.available[t.site == "hungary", fluoro].mean() < 0.05
