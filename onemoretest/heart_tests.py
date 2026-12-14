"""Turn the UCI Heart Disease files into a ``DiagnosisTask`` with real test costs.

Test costs come from Peter Turney's cost files shipped in the UCI zip
(``costs/heart-disease.expense`` and ``costs/heart-disease.group``; Canadian
dollars from the Ontario Health Insurance fee schedule). Turney groups
measurements that come from the same *procedure*: once the first
measurement of a group is paid in full, the others are charged a discount.

We therefore define one RL "test" per procedure:

    intake (free)    age, sex, chest-pain type, resting blood pressure ($1 each,
                     available immediately; visible from the first step for
                     every method, so they cancel out of all comparisons)
    blood test       cholesterol, fasting blood sugar            (group A)
    resting ECG      resting electrocardiogram
    exercise ECG     exercise angina, ST depression, ST slope    (group C)
    thallium scan    thallium defect, max heart rate             (group B)
    fluoroscopy      number of major vessels coloured

A procedure's cost is computed from the files (first measurement at full
price, the rest at the discount price), not typed in by hand.

Data cleaning
    * '?' is missing (NaN).
    * Cholesterol = 0 is physiologically impossible; the Switzerland and VA
      files use it for "not measured", so it becomes NaN.
    * Categorical codes (chest pain, resting ECG, slope, thal) are one-hot
      encoded; a missing categorical value makes all its one-hot columns NaN.
    * Label: angiographic disease, num > 0.
A procedure whose measurements are all missing for a patient is marked
unavailable, so the agent cannot order it (experiment E4c).
"""

from __future__ import annotations

import re

import numpy as np

from .data import HEART_COLUMNS, DiagnosisTask

INTAKE = ["age", "sex", "cp", "trestbps"]
PROCEDURE_NAMES = {"A": "blood test", "B": "thallium scan", "C": "exercise ECG",
                   "restecg": "resting ECG", "ca": "fluoroscopy"}
CATEGORICAL = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2], "slope": [1, 2, 3], "thal": [3, 6, 7]}


def parse_expense(text: str) -> dict[str, tuple[float, float]]:
    """'<test>: <full>, <discount>' -> {test: (full, discount)}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\w+):\s*([\d.]+),\s*([\d.]+)", line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out


def parse_groups(text: str) -> dict[str, str]:
    """'<test>: <group>.' -> {test: group} (the first line only lists the groups)."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\w+):\s*(\w+)\.", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def procedure_cost(members: list[str], expense: dict) -> float:
    """First measurement at full price, the others at their discount price.

    The cheapest valid ordering is used (it only matters if full - discount
    differs between members; for Turney's files every ordering is equal).
    """
    discounts = sum(expense[m][1] for m in members)
    return discounts + min(expense[m][0] - expense[m][1] for m in members)


def build_heart_task(data: np.ndarray, sites: np.ndarray, cost_text: dict[str, str]) -> DiagnosisTask:
    raw = {c: data[:, i].astype(float) for i, c in enumerate(HEART_COLUMNS)}
    raw["chol"] = np.where(raw["chol"] == 0, np.nan, raw["chol"])     # 0 = not measured
    y = (raw["num"] > 0).astype(int)

    # ---- feature matrix with one-hot categoricals -----------------------
    columns, names, source = [], [], []          # source = original measurement of each column
    for c in HEART_COLUMNS[:-1]:
        if c in CATEGORICAL:
            for level in CATEGORICAL[c]:
                col = np.where(np.isnan(raw[c]), np.nan, (raw[c] == level).astype(float))
                columns.append(col)
                names.append(f"{c}={level:g}")
                source.append(c)
        else:
            columns.append(raw[c])
            names.append(c)
            source.append(c)
    X = np.column_stack(columns)

    # ---- procedures (tests) and their costs from Turney's files ---------
    expense = parse_expense(cost_text["expense"])
    group_of = parse_groups(cost_text["group"])
    members: dict[str, list[str]] = {}
    for m in HEART_COLUMNS[:-1]:
        if m in INTAKE:
            continue
        members.setdefault(group_of.get(m, m), []).append(m)
    order = ["A", "restecg", "C", "B", "ca"]          # cheap -> expensive, for readability
    assert sorted(order) == sorted(members), members

    groups = [[j for j, s in enumerate(source) if s in members[key]] for key in order]
    dollars = np.array([procedure_cost(members[key], expense) for key in order])
    free = [j for j, s in enumerate(source) if s in INTAKE]

    task = DiagnosisTask(
        name="heart",
        X=X,
        y=y,
        feature_names=names,
        test_names=[PROCEDURE_NAMES[k] for k in order],
        groups=groups,
        costs=dollars / dollars.sum(),
        free_features=free,
        site=np.asarray(sites),
        cost_scheme="turney",
        dollar_costs=dollars,                        # kept for tables in the report
        test_members=[members[k] for k in order],
    )
    return task
