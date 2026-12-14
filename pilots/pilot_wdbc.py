"""Pilot feasibility check for "One More Test?" (Breast Cancer Wisconsin Diagnostic).

Question: how much accuracy do we keep if a classifier sees only the first k
"tests" (feature groups), where the group order is chosen greedily on the
training folds only? If a few groups already get close to the full panel,
there is room for an RL agent to save test cost.

Each of the 10 nuclear characteristics (radius, texture, ...) is one "test";
ordering a test reveals its mean, standard error and worst value (3 features).
Runs in a few seconds on a laptop: python pilot_wdbc.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X = data.data
y = (data.target == 0).astype(int)  # sklearn: 0 = malignant -> relabel malignant = 1
names = [n.replace("mean ", "") for n in data.feature_names[:10]]
groups = [[g, g + 10, g + 20] for g in range(10)]  # mean, SE, worst

print(f"patients={len(y)}  malignant={y.sum()}  benign={(1 - y).sum()}  features={X.shape[1]}")


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def cols(group_ids):
    return [c for g in group_ids for c in groups[g]]


def inner_cv_acc(Xtr, ytr, group_ids, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = cross_val_predict(model(), Xtr[:, cols(group_ids)], ytr, cv=skf)
    return (pred == ytr).mean()


def greedy_order(Xtr, ytr, seed, k_max=4):
    chosen = []
    for _ in range(k_max):
        best = max((g for g in range(10) if g not in chosen),
                   key=lambda g: inner_cv_acc(Xtr, ytr, chosen + [g], seed))
        chosen.append(best)
    return chosen


results = {k: [] for k in [1, 2, 3, 4, 10]}
sens = {k: [] for k in results}
first_tests = []
for seed in range(3):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + seed)
    for tr, te in outer.split(X, y):
        order = greedy_order(X[tr], y[tr], seed)
        first_tests.append(names[order[0]])
        for k in results:
            g = list(range(10)) if k == 10 else order[:k]
            m = model().fit(X[tr][:, cols(g)], y[tr])
            p = m.predict(X[te][:, cols(g)])
            results[k].append((p == y[te]).mean())
            sens[k].append(p[y[te] == 1].mean())

print("\nHeld-out accuracy / sensitivity (3 seeds x 5 outer folds, group order chosen on train folds only)")
for k in results:
    label = "all 10 tests" if k == 10 else f"first {k} test(s)"
    a, s = np.array(results[k]), np.array(sens[k])
    print(f"  {label:<16} acc = {a.mean():.3f} +/- {a.std():.3f}   sensitivity = {s.mean():.3f} +/- {s.std():.3f}")

vals, counts = np.unique(first_tests, return_counts=True)
print("\nMost common first test picked by greedy selection:", dict(zip(vals, counts)))

# Size of the reduced tabular problem used for exact dynamic programming (RQ2)
K, B = 5, 3
print(f"\nReduced tabular MDP: {K} tests x {B} bins -> {(B + 1) ** K} observation states, {K + 2} actions")
