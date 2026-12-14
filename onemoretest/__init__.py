"""One More Test? -- reinforcement learning for cost-aware sequential diagnosis.

The package is organised around one idea: a diagnosis is a short episode in
which an agent either orders another test (paying its cost) or stops and
gives a diagnosis. Every method in this project -- the RL agents and the
non-RL baselines -- is evaluated on exactly the same episodes with exactly
the same metrics, so their numbers are directly comparable.

Modules
-------
config      paths, seeds and experiment grids (edit settings here)
data        dataset loaders and the ``DiagnosisTask`` container
env         the Gymnasium environment ``DiagnosisEnv`` (with action masking)
evaluation  episode records, metrics and confidence intervals
baselines   non-RL baselines B1-B5 and the probability models they use
tabular     reduced discretised MDP: exact dynamic programming + Q-learning
ppo_agent   Maskable PPO training / evaluation (Stable-Baselines3 contrib)
plotting    shared figure style
utils       small helpers (seeding, saving results, timing)
"""

__version__ = "1.0.0"
