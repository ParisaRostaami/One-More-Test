"""Pilot for RQ2: exact dynamic programming vs. tabular Q-learning on a reduced,
discretized version of the diagnosis MDP (Breast Cancer Wisconsin Diagnostic).

Reduced problem: 5 tests, each revealing one discretized value (low/mid/high
tertile of that characteristic's "worst" feature). A patient is drawn uniformly
from the training set, so the MDP is exactly the empirical data distribution
and its optimal value can be computed by backward induction.
Run: python pilot_tabular.py [seed]   (about 40 seconds on a laptop CPU)
The proposal reports seeds 0, 1 and 2.
"""
import sys
import numpy as np
from collections import defaultdict
from sklearn.datasets import load_breast_cancer

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(SEED)            # also sets the 400 / 169 train split
d = load_breast_cancer()
y_all = (d.target == 0).astype(int)                      # 1 = malignant
names = [n.replace("mean ", "") for n in d.feature_names[:10]]
TESTS = [7, 0, 1, 6, 4]                                   # concave points, radius, texture, concavity, smoothness
X = d.data[:, [20 + t for t in TESTS]]                    # the "worst" value of each characteristic
idx = rng.permutation(len(y_all)); tr = idx[:400]
edges = [np.quantile(X[tr, j], [1 / 3, 2 / 3]) for j in range(len(TESTS))]
B = np.stack([np.digitize(X[:, j], edges[j]) for j in range(len(TESTS))], 1)  # bins 0..2
Btr, ytr = B[tr], y_all[tr]

K = len(TESTS); COST = 0.02; C_FP = 1.0; C_FN = 5.0     # reward: -COST per test, -C_FP / -C_FN for errors
DIAG0, DIAG1 = K, K + 1                                   # actions: 0..K-1 order test, K "benign", K+1 "malignant"


def consistent(state):
    m = np.ones(len(ytr), bool)
    for j, v in enumerate(state):
        if v >= 0:
            m &= Btr[:, j] == v
    return m


memo = {}
def V(state):                                             # exact optimal value by backward induction
    if state in memo:
        return memo[state]
    m = consistent(state); n = m.sum(); p1 = ytr[m].mean()
    q = {DIAG0: -C_FN * p1, DIAG1: -C_FP * (1 - p1)}
    for k in range(K):
        if state[k] < 0:
            total = 0.0
            for b in range(3):
                nb = (m & (Btr[:, k] == b)).sum()
                if nb:
                    s2 = list(state); s2[k] = b
                    total += nb / n * V(tuple(s2))[0]
            q[k] = -COST + total
    best = max(q, key=q.get)
    memo[state] = (q[best], best)
    return memo[state]


root = tuple([-1] * K)
v_star = V(root)[0]
print(f"optimal expected return V*(root) = {v_star:.4f}   reachable states solved: {len(memo)}")


def evaluate(policy):                                     # exact expected return of a deterministic policy
    total = 0.0
    for b, yy in zip(Btr, ytr):
        s = list(root); r = 0.0
        while True:
            a = policy(tuple(s))
            if a >= K:
                r += -C_FN if (a == DIAG0 and yy == 1) else (-C_FP if (a == DIAG1 and yy == 0) else 0.0)
                break
            r -= COST; s[a] = b[a]
        total += r
    return total / len(ytr)


Q = defaultdict(lambda: np.zeros(K + 2)); N = defaultdict(lambda: np.zeros(K + 2))
def legal(s):
    return [k for k in range(K) if s[k] < 0] + [DIAG0, DIAG1]

checkpoints = [10_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]
ep = 0
for target in checkpoints:
    while ep < target:
        i = rng.integers(len(ytr)); s = list(root); ep += 1
        eps = max(0.1, 1.0 - ep / 100_000)
        while True:
            acts = legal(s); st = tuple(s)
            a = rng.choice(acts) if rng.random() < eps else max(acts, key=lambda x: Q[st][x])
            N[st][a] += 1; alpha = 1.0 / N[st][a]
            if a >= K:
                r = -C_FN if (a == DIAG0 and ytr[i] == 1) else (-C_FP if (a == DIAG1 and ytr[i] == 0) else 0.0)
                Q[st][a] += alpha * (r - Q[st][a]); break
            s[a] = Btr[i, a]; s2 = tuple(s)
            Q[st][a] += alpha * (-COST + max(Q[s2][x] for x in legal(s)) - Q[st][a])
    greedy = lambda st: max(legal(list(st)), key=lambda x: Q[st][x])
    v_q = evaluate(greedy)
    print(f"episodes={ep:>7}  Q-learning greedy return = {v_q:.4f}   expected cost is {100 * (v_star - v_q) / abs(v_star):6.3f}% above optimal")

opt = lambda st: V(st)[1]
print(f"sanity: evaluating the DP policy by simulation gives {evaluate(opt):.4f}")
