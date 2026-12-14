"""Maskable PPO for the diagnosis environment.

Training
    * MaskablePPO from sb3-contrib (PPO that never samples masked actions).
    * 4 parallel copies of the environment over the *fit* patients.
    * Early stopping: every ``PPO_EVAL_EVERY`` steps the current greedy policy
      is run on the *validation* patients; the best one is kept.
    * Rewards are divided by max(1, rho) during training only.

Evaluation
    The trained network is copied into a tiny NumPy policy (``NumpyPolicy``):
    two tanh layers and a linear output, with illegal actions set to -inf
    before the argmax. It gives exactly the same actions as
    ``model.predict(..., deterministic=True)`` (checked in the tests), is much
    faster for rollouts, and is what the web demo runs in the browser.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import config
from .evaluation import compute_metrics, rollout
from .utils import Fold, fold_env, set_seed


@dataclass
class NumpyPolicy:
    """Greedy policy of an SB3 MLP actor, in plain NumPy."""

    weights: list[np.ndarray]          # [W1, b1, W2, b2, W_out, b_out] (W as out x in)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2, Wo, bo = self.weights
        h = np.tanh(W1 @ obs + b1)
        h = np.tanh(W2 @ h + b2)
        return Wo @ h + bo

    def __call__(self, obs: np.ndarray, mask: np.ndarray) -> int:
        z = self.logits(np.asarray(obs, dtype=np.float64))
        z = np.where(mask, z, -np.inf)
        return int(np.argmax(z))

    def to_json(self) -> dict:
        names = ["W1", "b1", "W2", "b2", "Wout", "bout"]
        return {n: w.tolist() for n, w in zip(names, self.weights)}


def numpy_policy_from_model(model) -> NumpyPolicy:
    """Copy the actor of a MaskablePPO MlpPolicy (net_arch [64, 64], tanh) into NumPy."""
    pol = model.policy
    layers = [m for m in pol.mlp_extractor.policy_net if hasattr(m, "weight")]
    ws = []
    for lin in layers + [pol.action_net]:
        ws += [lin.weight.detach().cpu().numpy().astype(np.float64),
               lin.bias.detach().cpu().numpy().astype(np.float64)]
    return NumpyPolicy(ws)


@dataclass
class TrainedAgent:
    policy: NumpyPolicy
    lam: float
    rho: float
    seed: int
    best_step: int
    val_curve: list = field(default_factory=list)   # (timesteps, validation expected return)
    train_seconds: float = 0.0


def train_ppo(fold: Fold, lam: float, rho: float, seed: int,
              timesteps: int | None = None, use_masking: bool = True,
              env_kwargs: dict | None = None, sample_weights_fit: np.ndarray | None = None,
              val_weights: np.ndarray | None = None, obs_noise: float | None = None,
              ppo_kwargs: dict | None = None) -> TrainedAgent:
    """Train one Maskable PPO agent on a fold and return its best (validation) policy.

    use_masking=False    ablation: the agent sees all K+2 actions and illegal
                         ones only cost a small penalty.
    env_kwargs           extra DiagnosisEnv arguments (e.g. include_test_mask=False).
    sample_weights_fit   per-patient sampling weights over the fit patients (E4b).
    val_weights          weights used when scoring the validation patients (E4b).
    obs_noise            training-time observation noise (default: config.PPO_OBS_NOISE).
    ppo_kwargs           overrides for config.PPO_KWARGS (used by the calibration script).
    """
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(1)
    set_seed(seed)
    timesteps = timesteps or config.PPO_TIMESTEPS
    env_kwargs = dict(env_kwargs or {})
    scale = 1.0 / max(1.0, rho)
    noise = config.PPO_OBS_NOISE if obs_noise is None else obs_noise
    kwargs = {**config.PPO_KWARGS, **(ppo_kwargs or {})}

    def make(i):
        return lambda: fold_env(fold, "fit", lam, rho, reward_scale=scale, seed=seed * 100 + i,
                                sample_weights=sample_weights_fit, obs_noise=noise, **env_kwargs)

    vec = DummyVecEnv([make(i) for i in range(config.PPO_N_ENVS)])
    model = MaskablePPO("MlpPolicy", vec, seed=seed, verbose=0, device="cpu", **kwargs)

    val_env = fold_env(fold, "val", lam, rho, **env_kwargs)
    val_patients = range(val_env.n)

    class EarlyStopping(BaseCallback):
        """Score the greedy policy on validation patients; remember the best."""

        def __init__(self):
            super().__init__()
            self.best, self.best_policy, self.best_step, self.curve = -np.inf, None, 0, []
            self.next_eval = config.PPO_EVAL_EVERY

        def _evaluate(self):
            pol = numpy_policy_from_model(self.model)
            act = pol if use_masking else (lambda o, m: pol(o, np.ones_like(m)))
            recs = rollout(val_env, act, val_patients)
            score = compute_metrics(recs, lam, rho, weights=None if val_weights is None else val_weights)["expected_return"]
            self.curve.append((self.num_timesteps, score))
            if score > self.best:
                self.best, self.best_policy, self.best_step = score, pol, self.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self._evaluate()
                self.next_eval += config.PPO_EVAL_EVERY
            return True

        def _on_training_end(self) -> None:
            self._evaluate()

    cb = EarlyStopping()
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=cb, use_masking=use_masking)
    return TrainedAgent(cb.best_policy, lam, rho, seed, cb.best_step, cb.curve, time.time() - t0)


def evaluate_agent(agent: TrainedAgent, fold: Fold, part: str = "test", use_masking: bool = True,
                   env_kwargs: dict | None = None, available_override: np.ndarray | None = None):
    """Greedy rollouts of a trained agent on held-out (or other) patients.

    available_override replaces the test-availability matrix (experiment E4c).
    """
    env = fold_env(fold, part, agent.lam, agent.rho, **(env_kwargs or {}))
    if available_override is not None:
        env.available = np.asarray(available_override, bool)
    act = agent.policy if use_masking else (lambda o, m: agent.policy(o, np.ones_like(m)))
    return rollout(env, act, range(env.n))
