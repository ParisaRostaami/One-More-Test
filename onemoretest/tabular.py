"""The reduced, discretised problem used to compare learning with the exact optimum (RQ2).

Set-up
------
* 5 tests; ordering a test reveals ONE value (the "worst" measurement of
  that nuclear characteristic), binned into low / mid / high using tertiles
  of the training patients.
* A state is a tuple with one entry per test: -1 = not ordered yet,
  0/1/2 = the bin that was observed. At most 4^5 = 1,024 states.
* Actions: 0..4 order a test, 5 = diagnose healthy, 6 = diagnose disease.
* A training episode draws a patient uniformly from the training set.

Because the patient is drawn from the (finite) training set, the transition
probabilities are exactly the empirical frequencies. The MDP that
Q-learning interacts with can therefore be solved *exactly* by backward
induction (``ExactSolver``), giving the true optimum to compare against.

Unseen states
-------------
A held-out patient can reach a combination of bins that no training patient
had (or, for Q-learning, that it never visited). The policy then stops and
diagnoses using what it knew at the last familiar state: the empirical
posterior for the exact policy, the two diagnosis Q-values for Q-learning.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

UNKNOWN = -1


# --------------------------------------------------------------------------
# Discretisation
# --------------------------------------------------------------------------

@dataclass
class Discretizer:
    """Tertile bins for one representative column per test, fitted on training rows."""

    columns: list[int]
    n_bins: int = 3

    def fit(self, X: np.ndarray) -> "Discretizer":
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.quantile(X[:, c], qs) for c in self.columns]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.stack([np.digitize(X[:, c], e) for c, e in zip(self.columns, self.edges_)], axis=1)


# --------------------------------------------------------------------------
# The reduced MDP
# --------------------------------------------------------------------------

class ReducedMDP:
    """Reward model of the reduced problem (shared by the solver and the learner)."""

    def __init__(self, n_tests: int, costs: np.ndarray, lam: float, rho: float, n_bins: int = 3):
        self.K, self.n_bins = n_tests, n_bins
        self.costs = np.asarray(costs, float)
        self.lam, self.rho = lam, rho
        self.DIAG0, self.DIAG1 = n_tests, n_tests + 1
        self.root = tuple([UNKNOWN] * n_tests)

    def legal(self, state) -> list[int]:
        return [k for k in range(self.K) if state[k] == UNKNOWN] + [self.DIAG0, self.DIAG1]

    def test_reward(self, k: int) -> float:
        return -self.lam * self.costs[k]

    def diagnosis_reward(self, pred: int, y: int) -> float:
        if pred == y:
            return 0.0
        return -self.rho if y == 1 else -1.0

    @staticmethod
    def reveal(state, k: int, value: int):
        s = list(state)
        s[k] = int(value)
        return tuple(s)


# --------------------------------------------------------------------------
# Exact solution by backward induction
# --------------------------------------------------------------------------

class ExactSolver:
    """Optimal values and policy of the empirical MDP defined by (B_train, y_train)."""

    def __init__(self, mdp: ReducedMDP, B: np.ndarray, y: np.ndarray):
        self.mdp, self.B, self.y = mdp, np.asarray(B), np.asarray(y)
        self.V: dict = {}          # state -> optimal value
        self.pi: dict = {}         # state -> optimal action
        self.p1: dict = {}         # state -> empirical P(disease | state)
        self.value(mdp.root)       # solves every state reachable from the root

    def _consistent(self, state) -> np.ndarray:
        m = np.ones(len(self.y), bool)
        for k, v in enumerate(state):
            if v != UNKNOWN:
                m &= self.B[:, k] == v
        return m

    def value(self, state) -> float:
        if state in self.V:
            return self.V[state]
        mdp = self.mdp
        m = self._consistent(state)
        n, p1 = m.sum(), self.y[m].mean()
        self.p1[state] = p1
        q = {mdp.DIAG0: -mdp.rho * p1,          # say "healthy": wrong with prob p1
             mdp.DIAG1: -(1.0 - p1)}            # say "disease": wrong with prob 1 - p1
        for k in range(mdp.K):
            if state[k] != UNKNOWN:
                continue
            future = 0.0
            for b in range(mdp.n_bins):
                nb = (m & (self.B[:, k] == b)).sum()
                if nb:
                    future += nb / n * self.value(mdp.reveal(state, k, b))
            q[k] = mdp.test_reward(k) + future
        best = max(q, key=q.get)
        self.V[state], self.pi[state] = q[best], best
        return q[best]

    def policy(self, state) -> int | None:
        return self.pi.get(state)


# --------------------------------------------------------------------------
# Q-learning
# --------------------------------------------------------------------------

class QLearner:
    """Tabular Q-learning with epsilon-greedy exploration and step size 1 / N(s, a).

    epsilon schedule
        'floor'  : 1 -> eps_min linearly over ``decay_episodes``, then constant
        'glie'   : eps_t = max(eps_min, 1 / (1 + t / decay_episodes)), which keeps
                   decaying (Greedy in the Limit with Infinite Exploration)
    """

    def __init__(self, mdp: ReducedMDP, schedule: str = "floor", eps_min: float = 0.1,
                 decay_episodes: int = 100_000, seed: int = 0):
        self.mdp = mdp
        self.schedule, self.eps_min, self.decay = schedule, eps_min, decay_episodes
        self.Q = defaultdict(lambda: np.zeros(mdp.K + 2))
        self.N = defaultdict(lambda: np.zeros(mdp.K + 2))
        self.rng = np.random.default_rng(seed)
        self.episodes = 0
        self.steps = 0          # environment steps (tests ordered + diagnoses)

    def epsilon(self) -> float:
        t = self.episodes
        if self.schedule == "floor":
            return max(self.eps_min, 1.0 - t / self.decay)
        return max(self.eps_min, 1.0 / (1.0 + t / self.decay))

    def greedy(self, state) -> int:
        q = self.Q[state]
        legal = self.mdp.legal(state)
        return max(legal, key=lambda a: q[a])

    def train(self, B: np.ndarray, y: np.ndarray, n_episodes: int) -> None:
        """Run ``n_episodes`` more episodes on patients drawn uniformly from (B, y)."""
        mdp, rng = self.mdp, self.rng
        patients = rng.integers(len(y), size=n_episodes)
        explore = rng.random((n_episodes, mdp.K + 1))
        for e, i in enumerate(patients):
            eps = self.epsilon()
            s, t = mdp.root, 0
            while True:
                self.steps += 1
                legal = mdp.legal(s)
                if explore[e, t] < eps:
                    a = legal[rng.integers(len(legal))]
                else:
                    a = self.greedy(s)
                self.N[s][a] += 1
                alpha = 1.0 / self.N[s][a]
                if a >= mdp.K:                                   # diagnosis: terminal
                    target = mdp.diagnosis_reward(a - mdp.K, y[i])
                    self.Q[s][a] += alpha * (target - self.Q[s][a])
                    break
                s2 = mdp.reveal(s, a, B[i, a])
                target = mdp.test_reward(a) + max(self.Q[s2][b] for b in mdp.legal(s2))
                self.Q[s][a] += alpha * (target - self.Q[s][a])
                s, t = s2, t + 1
            self.episodes += 1

    def known(self, state) -> bool:
        return state in self.N and self.N[state].sum() > 0


# --------------------------------------------------------------------------
# Exact evaluation of any deterministic policy on a set of patients
# --------------------------------------------------------------------------

def evaluate_policy(mdp: ReducedMDP, choose, known, fallback, B: np.ndarray, y: np.ndarray,
                    per_patient: bool = False):
    """Average return and per-patient outcomes of a deterministic policy.

    choose(state)          -> action at a state the policy knows
    known(state)           -> whether the policy has information about this state
    fallback(last_known)   -> diagnosis action used when an unseen state is reached
    Returns (mean return, number of tests per patient, predictions); with
    per_patient=True the first element is the array of per-patient returns.
    """
    returns, n_tests, preds = [], [], []
    for b, yy in zip(B, y):
        s, last_known, r, t = mdp.root, mdp.root, 0.0, 0
        while True:
            if known(s):
                last_known = s
                a = choose(s)
            else:  # unseen combination of bins: stop and diagnose
                a = fallback(last_known)
            if a >= mdp.K:
                r += mdp.diagnosis_reward(a - mdp.K, yy)
                preds.append(a - mdp.K)
                break
            r += mdp.test_reward(a)
            s, t = mdp.reveal(s, a, b[a]), t + 1
        returns.append(r)
        n_tests.append(t)
    if per_patient:
        return np.array(returns), np.array(n_tests), np.array(preds)
    return float(np.mean(returns)), np.array(n_tests), np.array(preds)


def exact_policy_fns(solver: ExactSolver):
    """(choose, known, fallback) for the exact optimal policy.

    Fallback = Bayes decision with the empirical posterior of the last known state.
    """
    mdp = solver.mdp

    def fallback(state):
        p = solver.p1[state]
        return mdp.DIAG1 if mdp.rho * p > 1 - p else mdp.DIAG0
    return solver.policy, (lambda s: s in solver.pi), fallback


def q_policy_fns(learner: QLearner):
    """(choose, known, fallback) for a greedy Q-learning policy.

    Fallback = the better of the two diagnosis actions by the learned Q-values
    of the last known state (model-free: no counts are used).
    """
    mdp = learner.mdp

    def fallback(state):
        q = learner.Q[state]
        return mdp.DIAG1 if q[mdp.DIAG1] > q[mdp.DIAG0] else mdp.DIAG0
    return learner.greedy, learner.known, fallback
