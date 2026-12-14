"""Project-wide settings.

Everything an experiment might want to change lives here: folder paths,
random seeds, the lambda / rho grids and the PPO hyper-parameters. The
experiment scripts import these values instead of hard-coding numbers, so a
single edit here changes the whole study consistently.

Quick mode
----------
Set the environment variable ``OMT_QUICK=1`` (or pass ``--quick`` to
``run_all.py``) to shrink every experiment to a smoke test that finishes in a
few minutes. Quick-mode numbers are NOT meant for the report.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the repository root, so the project runs anywhere)
# --------------------------------------------------------------------------
QUICK = os.environ.get("OMT_QUICK", "0") == "1"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
HEART_ZIP = RAW_DIR / "heart" / "heart+disease.zip"
# Quick mode writes to separate folders so a smoke test never overwrites real results.
RESULTS_DIR = ROOT / ("results_quick" if QUICK else "results")
FIGURES_DIR = ROOT / ("figures_quick" if QUICK else "figures")
DEMO_DIR = (RESULTS_DIR / "demo_preview") if QUICK else (ROOT / "docs")   # GitHub Pages serves /docs
MODELS_DIR = RESULTS_DIR / "models"

# --------------------------------------------------------------------------
# Evaluation protocol
# --------------------------------------------------------------------------
SEEDS = (0,) if QUICK else (0, 1, 2)      # each seed = a different CV shuffle + training seed
N_FOLDS = 5                               # stratified K-fold cross-validation
VAL_FRACTION = 0.2                        # part of each training fold used for early stopping

# --------------------------------------------------------------------------
# Reward parameters
#   per test:        r = -lambda * c_k        (costs are normalised: full panel = 1)
#   false positive:  r = -1
#   false negative:  r = -rho                 (rho >= 1 prices a missed disease)
# --------------------------------------------------------------------------
LAMBDAS = (0.03, 0.3) if QUICK else (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
RHOS_FRONTIER = (1.0, 5.0)                # E1
RHOS_CAUTION = (1.0, 5.0, 20.0)           # E3
DEFAULT_LAMBDA = 0.1                      # the "operating point" used by E3-E5
DEFAULT_RHO = 1.0

# --------------------------------------------------------------------------
# Maskable PPO (sb3-contrib). Small on purpose: the task has <= 14 steps per
# episode and a few hundred patients, so a 2 x 64 MLP is plenty.
# --------------------------------------------------------------------------
PPO_KWARGS = dict(
    learning_rate=3e-4,
    n_steps=512,            # per environment; 4 envs -> 2048 transitions per update
    batch_size=256,
    n_epochs=10,
    gamma=1.0,              # undiscounted: episodes are short and bounded
    gae_lambda=0.95,
    ent_coef=0.01,          # a little entropy keeps early exploration alive
    clip_range=0.2,
    policy_kwargs=dict(net_arch=[64, 64]),
)
PPO_N_ENVS = 4
PPO_OBS_NOISE = 0.0       # calibrate_ppo.py: noise did not help on the calibration split
PPO_TIMESTEPS = 20_000 if QUICK else 100_000
PPO_EVAL_EVERY = 10_000   # validation check for early stopping (in timesteps)

# --------------------------------------------------------------------------
# Tabular study (E2): reduced problem with 5 tests x 3 bins
# --------------------------------------------------------------------------
TABULAR_N_TESTS = 5                       # chosen inside each training split (see reduced_problem)
TABULAR_BINS = 3
TABULAR_TRAIN_SIZE = 400                  # the rest (169 patients) is held out
TABULAR_SEEDS = (0,) if QUICK else (0, 1, 2, 3, 4)
TABULAR_EPISODES = 50_000 if QUICK else 3_000_000
TABULAR_CHECKPOINTS = 25                  # points on each learning curve
TABULAR_RHO = 5.0                         # E2 uses rho = 5 (same as the proposal pilot)
TABULAR_PPO_TIMESTEPS = 30_000 if QUICK else 300_000

# Parallel workers for independent runs (joblib). Keep 1 on low-memory laptops.
N_JOBS = int(os.environ.get("OMT_JOBS", "2"))


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet."""
    for d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR, DEMO_DIR):
        d.mkdir(parents=True, exist_ok=True)
