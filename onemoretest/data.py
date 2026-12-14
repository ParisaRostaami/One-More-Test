"""Dataset loaders.

Both datasets are turned into the same container, ``DiagnosisTask``, which
describes a sequential-diagnosis problem:

* ``X`` / ``y``   - one row per patient (NaN marks a value that was never recorded)
* ``groups``      - which feature columns a *test* reveals when it is ordered
* ``costs``       - the price of each test, normalised so the full panel costs 1
* ``available``   - whether each test can be ordered for each patient
                    (False when all of its values are missing, e.g. a test
                    that a hospital never performed)

Breast Cancer Wisconsin (Diagnostic)
    Loaded from scikit-learn's bundled copy (no download needed). The 30
    features are 10 nuclear characteristics x {mean, SE, worst}; each
    characteristic is one test. All ten come from one biopsy image, so test
    costs are *simulated* (three schemes, see ``WDBC_COST_SCHEMES``).

UCI Heart Disease
    Needs ``data/raw/heart/heart+disease.zip`` from the UCI repository.
    Four hospitals (Cleveland, Hungary, Switzerland, VA Long Beach) and real
    per-test costs donated by Peter Turney. See ``load_heart``.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field, replace

import numpy as np

from . import config

# --------------------------------------------------------------------------
# Container
# --------------------------------------------------------------------------


@dataclass
class DiagnosisTask:
    """A sequential diagnosis problem (see module docstring)."""

    name: str
    X: np.ndarray                      # (n, d) raw feature values, NaN = missing
    y: np.ndarray                      # (n,) 0 = healthy / benign, 1 = disease
    feature_names: list[str]
    test_names: list[str]              # K test names
    groups: list[list[int]]            # K lists of feature columns
    costs: np.ndarray                  # (K,) normalised, sums to 1
    free_features: list[int] = field(default_factory=list)   # visible from the start
    site: np.ndarray | None = None     # (n,) hospital of each patient
    available: np.ndarray | None = None  # (n, K) bool
    representative: list[int] | None = None  # one column per test (tabular study)
    cost_scheme: str = "uniform"
    dollar_costs: np.ndarray | None = None     # real prices (heart disease only)
    test_members: list | None = None           # measurements inside each test (heart disease only)

    def __post_init__(self) -> None:
        if self.available is None:
            self.available = compute_availability(self.X, self.groups)
        if self.site is None:
            self.site = np.array([self.name] * len(self.y))
        self.costs = np.asarray(self.costs, dtype=float)

    # Convenience ---------------------------------------------------------
    @property
    def n_tests(self) -> int:
        return len(self.groups)

    @property
    def n_patients(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "DiagnosisTask":
        """Return a copy restricted to the patients in ``idx``."""
        idx = np.asarray(idx)
        return replace(
            self,
            X=self.X[idx],
            y=self.y[idx],
            site=self.site[idx],
            available=self.available[idx],
        )

    def summary(self) -> str:
        pos = int(self.y.sum())
        return (f"{self.name}: {self.n_patients} patients ({pos} with disease, "
                f"{100 * pos / self.n_patients:.1f}%), {self.X.shape[1]} features, "
                f"{self.n_tests} tests, cost scheme '{self.cost_scheme}'")


def compute_availability(X: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """A test is available for a patient unless *all* of its values are missing."""
    avail = np.ones((X.shape[0], len(groups)), dtype=bool)
    for k, cols in enumerate(groups):
        avail[:, k] = ~np.all(np.isnan(X[:, cols]), axis=1)
    return avail


class Standardizer:
    """Z-score features using statistics from the training rows only.

    Missing values (NaN) are ignored when fitting and stay NaN after
    ``transform``; the environment and the baselines replace them by 0,
    i.e. by the training mean.
    """

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# --------------------------------------------------------------------------
# Breast Cancer Wisconsin (Diagnostic)
# --------------------------------------------------------------------------

WDBC_TESTS = ["radius", "texture", "perimeter", "area", "smoothness",
              "compactness", "concavity", "concave points", "symmetry",
              "fractal dimension"]

# Relative "measurement effort" used by the 'effort' scheme (simulated):
# size features come straight from the nucleus outline (cheap), texture-type
# features need grey-level analysis, and shape descriptors need contour
# fitting (most expensive).
_EFFORT = {"radius": 1, "perimeter": 1, "area": 1,
           "texture": 2, "smoothness": 2, "symmetry": 2,
           "compactness": 3, "concavity": 3, "concave points": 3,
           "fractal dimension": 3}

WDBC_COST_SCHEMES = ("uniform", "effort", "random")


def wdbc_costs(scheme: str) -> np.ndarray:
    """Test costs for the breast cancer task under a named (simulated) scheme."""
    if scheme == "uniform":
        c = np.ones(len(WDBC_TESTS))
    elif scheme == "effort":
        c = np.array([_EFFORT[t] for t in WDBC_TESTS], dtype=float)
    elif scheme == "random":
        # A fixed random draw, used only to show conclusions don't hinge on
        # one hand-picked cost vector.
        c = np.random.default_rng(2026).dirichlet(np.ones(len(WDBC_TESTS)))
    else:
        raise ValueError(f"unknown cost scheme {scheme!r}; choose from {WDBC_COST_SCHEMES}")
    return c / c.sum()


def load_wdbc(cost_scheme: str = "uniform") -> DiagnosisTask:
    """Breast Cancer Wisconsin (Diagnostic): 569 patients, 10 tests."""
    from sklearn.datasets import load_breast_cancer

    raw = load_breast_cancer()
    X = raw.data.astype(float)
    y = (raw.target == 0).astype(int)          # scikit-learn codes malignant as 0
    # Columns 0-9 are the means, 10-19 the standard errors, 20-29 the "worst".
    groups = [[g, g + 10, g + 20] for g in range(10)]
    return DiagnosisTask(
        name="breast_cancer",
        X=X,
        y=y,
        feature_names=list(raw.feature_names),
        test_names=list(WDBC_TESTS),
        groups=groups,
        costs=wdbc_costs(cost_scheme),
        representative=[g + 20 for g in range(10)],   # the "worst" value of each test
        cost_scheme=cost_scheme,
    )


# --------------------------------------------------------------------------
# UCI Heart Disease (Cleveland, Hungary, Switzerland, VA Long Beach)
# --------------------------------------------------------------------------

HEART_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
HEART_SITES = {
    "cleveland": "processed.cleveland.data",
    "hungary": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def _read_zip_member(zf: zipfile.ZipFile, suffix: str) -> str:
    """Read the zip member whose path ends with ``suffix`` (zips differ in folder layout)."""
    for name in zf.namelist():
        if name.replace("\\", "/").endswith(suffix):
            return zf.read(name).decode("latin-1")
    raise FileNotFoundError(f"'{suffix}' not found inside {config.HEART_ZIP.name}")


def heart_zip_available() -> bool:
    return config.HEART_ZIP.exists()


def load_heart(sites=("cleveland", "hungary", "switzerland", "va")) -> DiagnosisTask:
    """UCI Heart Disease with Turney's test costs (implemented in ``heart_tests``)."""
    if not heart_zip_available():
        raise FileNotFoundError(
            f"Heart Disease data not found at {config.HEART_ZIP}.\n"
            "Download 'heart+disease.zip' from https://archive.ics.uci.edu/dataset/45/heart+disease "
            "and place it there (no need to unzip).")
    from .heart_tests import build_heart_task  # kept separate: it encodes the cost files

    with zipfile.ZipFile(config.HEART_ZIP) as outer:
        frames, labels = [], []
        for site in sites:
            text = _read_zip_member(outer, HEART_SITES[site])
            rows = [r.split(",") for r in text.strip().splitlines() if r.strip()]
            arr = np.array([[np.nan if v.strip() == "?" else float(v) for v in r] for r in rows])
            frames.append(arr)
            labels += [site] * len(arr)
        data = np.vstack(frames)
        cost_text = {k: _read_zip_member(outer, f"costs/heart-disease.{k}")
                     for k in ("expense", "group")}
    return build_heart_task(data, np.array(labels), cost_text)


def load_task(name: str, cost_scheme: str = "uniform") -> DiagnosisTask:
    """Load a task by name: 'breast_cancer' or 'heart'."""
    if name == "breast_cancer":
        return load_wdbc(cost_scheme)
    if name == "heart":
        return load_heart()
    raise ValueError(name)
