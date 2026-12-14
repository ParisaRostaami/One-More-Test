"""The sequential-diagnosis environment.

One episode = one patient. At every step the agent either

* orders test k   (action ``k``, 0 <= k < K)   -> pays ``lambda * c_k``, sees the result
* diagnoses 0     (action ``K``)               -> episode ends
* diagnoses 1     (action ``K + 1``)           -> episode ends

Rewards
    order test k      : -lambda * c_k
    correct diagnosis :  0
    false positive    : -1
    false negative    : -rho

Observation (a flat float32 vector)
    [ revealed feature values (d) | which tests were ordered (K, 0/1) ]
    Unrevealed and missing values are 0, which after standardisation equals
    the training mean. The 0/1 part lets the agent tell "not ordered" from
    "ordered and exactly average". It can be switched off for the ablation.

Action masking
    ``action_masks()`` returns which actions are legal: a test that was
    already ordered, or that is unavailable for this patient, is masked.
    Diagnosing is always legal. sb3-contrib's MaskablePPO calls this method
    automatically. When masking is disabled (ablation), an illegal action
    costs ``invalid_penalty`` and changes nothing; if the agent keeps doing
    that, the episode is cut after ``2K + 2`` steps and counted as a wrong
    diagnosis.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DiagnosisEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: list[list[int]],
        costs: np.ndarray,
        lam: float,
        rho: float,
        free_features: list[int] | tuple = (),
        available: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
        include_test_mask: bool = True,
        invalid_penalty: float = 0.1,
        reward_scale: float = 1.0,
        obs_noise: float = 0.0,
        seed: int | None = None,
    ):
        """
        Parameters
        ----------
        X, y           standardised features (NaN allowed) and 0/1 labels of the
                       patients this environment can draw from.
        groups, costs  test definitions (see ``DiagnosisTask``).
        lam, rho       reward parameters (see module docstring).
        free_features  columns visible from the first step (e.g. age, sex).
        available      (n, K) bool; unavailable tests are masked.
        sample_weights optional per-patient sampling weights, used to train at a
                       different disease prevalence (experiment E4b).
        obs_noise      std of Gaussian noise added to revealed values (training
                       only): a simple regulariser so a small network cannot
                       memorise the few hundred training patients.
        reward_scale   multiplies every reward (PPO trains with 1 / rho so rewards
                       stay in [-1, 0]; a positive rescaling never changes which
                       policy is optimal). Evaluation never uses rewards directly.
        """
        super().__init__()
        self.X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        self.y = np.asarray(y, dtype=int)
        self.groups = [list(g) for g in groups]
        self.costs = np.asarray(costs, dtype=float)
        self.lam, self.rho = float(lam), float(rho)
        self.free = list(free_features)
        self.n, self.d = self.X.shape
        self.K = len(self.groups)
        self.available = (np.ones((self.n, self.K), bool) if available is None
                          else np.asarray(available, dtype=bool))
        if sample_weights is None:
            self.p = None
        else:
            w = np.asarray(sample_weights, dtype=float)
            self.p = w / w.sum()
        self.include_test_mask = include_test_mask
        self.invalid_penalty = invalid_penalty
        self.reward_scale = float(reward_scale)
        self.obs_noise = float(obs_noise)
        self.max_steps = 2 * self.K + 2

        # Action ids for the two diagnoses
        self.DIAG_NEG, self.DIAG_POS = self.K, self.K + 1
        self.action_space = spaces.Discrete(self.K + 2)
        obs_dim = self.d + (self.K if include_test_mask else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.patient = 0
        self.ordered = np.zeros(self.K, dtype=bool)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "patient" in options:          # evaluation: a chosen patient
            self.patient = int(options["patient"])
        else:                                         # training: draw a patient
            self.patient = int(self._rng.choice(self.n, p=self.p))
        self.ordered[:] = False
        self.steps = 0
        self.path: list[int] = []
        self.cost_paid = 0.0
        return self._obs(), self._info()

    def step(self, action: int):
        action = int(action)
        self.steps += 1
        terminated = False
        reward = 0.0
        info_extra = {}

        if action < self.K:                                   # order a test
            if self.ordered[action] or not self.available[self.patient, action]:
                reward = -self.invalid_penalty                # only reachable without masking
            else:
                self.ordered[action] = True
                self.path.append(action)
                self.cost_paid += self.costs[action]
                reward = -self.lam * self.costs[action]
        else:                                                 # diagnose
            pred = action - self.K
            reward = self._diagnosis_reward(pred)
            terminated = True
            info_extra = {"pred": pred}

        truncated = False
        if not terminated and self.steps >= self.max_steps:
            # Never reached with masking (at most K tests + 1 diagnosis).
            # Treat "never decided" as the worse of the two errors.
            reward += -(self.rho if self.y[self.patient] == 1 else 1.0)
            truncated = True
            info_extra = {"pred": 1 - self.y[self.patient], "forced": True}

        info = self._info()
        info.update(info_extra)
        return self._obs(), float(reward * self.reward_scale), terminated, truncated, info

    # ------------------------------------------------------------------
    # Masking (used by MaskablePPO and by every evaluation rollout)
    # ------------------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        mask = np.ones(self.K + 2, dtype=bool)
        mask[: self.K] = (~self.ordered) & self.available[self.patient]
        return mask

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _diagnosis_reward(self, pred: int) -> float:
        truth = self.y[self.patient]
        if pred == truth:
            return 0.0
        return -self.rho if truth == 1 else -1.0

    def revealed_columns(self) -> list[int]:
        cols = list(self.free)
        for k in np.flatnonzero(self.ordered):
            cols += self.groups[k]
        return cols

    def _obs(self) -> np.ndarray:
        values = np.zeros(self.d, dtype=np.float32)
        cols = self.revealed_columns()
        values[cols] = self.X[self.patient, cols]
        if self.obs_noise > 0 and cols:
            values[cols] += self._rng.normal(0.0, self.obs_noise, size=len(cols)).astype(np.float32)
        if not self.include_test_mask:
            return values
        return np.concatenate([values, self.ordered.astype(np.float32)])

    def _info(self) -> dict:
        return {
            "patient": self.patient,
            "y": int(self.y[self.patient]),
            "path": list(self.path),
            "cost": float(self.cost_paid),
            "n_tests": len(self.path),
        }
