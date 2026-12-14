"""Animated replay of the agent diagnosing three held-out patients.

One clear benign case, one clear malignant case and one ambiguous case where
the agent keeps testing. Each frame shows the ten tests (grey = not ordered),
the evidence meter P(malignant | tests so far) and the running test cost.

Output: figures/agent_replay.gif
Run after E1:  python -m experiments.make_gif
"""

from __future__ import annotations

import io

import imageio.v2 as imageio
import numpy as np

from onemoretest import baselines as B
from onemoretest import config
from onemoretest.evaluation import rollout
from onemoretest.plotting import INK, INK_2, plt, setup
from onemoretest.utils import fold_env, iter_folds

from .common import load_named_task, load_policy, ppo_job

TASK, LAM, RHO = "breast_cancer", config.DEFAULT_LAMBDA, config.DEFAULT_RHO
HEMA, BENIGN, MALIGNANT, EMPTY = "#3d4494", "#2d7a67", "#b0442f", "#ecedf2"


def pick_patients(recs, probs):
    """A clear benign, a clear malignant and the longest correct path."""
    correct = [r for r in recs if r.pred == r.y]
    benign = min((r for r in correct if r.y == 0), key=lambda r: (r.n_tests, probs[r.patient]))
    malignant = min((r for r in correct if r.y == 1), key=lambda r: (r.n_tests, -probs[r.patient]))
    ambiguous = max(correct, key=lambda r: (r.n_tests, -abs(probs[r.patient] - 0.5)))
    return [("clear benign", benign), ("clear malignant", malignant), ("ambiguous", ambiguous)]


def frame(task, fold, masked, title, rec, step, final):
    ordered = np.zeros(task.n_tests, bool)
    ordered[list(rec.path[:step])] = True
    p = masked.proba(fold.X_test[rec.patient], ordered)
    worst = [task.groups[k][2] for k in range(task.n_tests)]
    lo, hi = np.nanpercentile(fold.train.X[:, worst], [5, 95], axis=0)

    fig = plt.figure(figsize=(8.4, 4.0))
    ax = fig.add_axes([0.03, 0.26, 0.64, 0.58])
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for k, name in enumerate(task.test_names):
        x, y = k % 5, 1 - k // 5
        on = ordered[k]
        ax.add_patch(plt.Rectangle((x + 0.05, y + 0.08), 0.9, 0.84, color=HEMA if on else EMPTY,
                                   alpha=0.9 if on else 1.0, lw=0))
        ax.text(x + 0.5, y + 0.66, name, ha="center", va="center", fontsize=8.5,
                color="white" if on else INK_2)
        if on:
            v = fold.test.X[rec.patient, worst[k]]
            rel = np.clip((v - lo[k]) / (hi[k] - lo[k]), 0, 1)
            ax.text(x + 0.5, y + 0.42, f"worst {v:.3g}", ha="center", va="center", fontsize=8, color="white")
            ax.add_patch(plt.Rectangle((x + 0.15, y + 0.18), 0.7, 0.06, color="white", alpha=0.35, lw=0))
            ax.add_patch(plt.Rectangle((x + 0.15 + 0.7 * rel - 0.015, y + 0.14), 0.03, 0.14, color="white", lw=0))
            ax.text(x + 0.88, y + 0.84, str(list(rec.path).index(k) + 1), ha="right", va="top",
                    fontsize=8, color="white", fontweight="bold")
        else:
            ax.text(x + 0.5, y + 0.38, "?", ha="center", va="center", fontsize=16, color="#b5b7c4")

    fig.text(0.03, 0.93, f"Held-out patient ({title})", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.03, 0.87, "PPO agent: each test costs 0.01, a wrong diagnosis costs 1",
             fontsize=8.5, color=INK_2)

    mx = fig.add_axes([0.72, 0.62, 0.25, 0.08])
    mx.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=plt.matplotlib.colors.LinearSegmentedColormap
              .from_list("ev", [BENIGN, "#e6e6ea", MALIGNANT]), extent=(0, 1, 0, 1))
    mx.axvline(p, color=INK, lw=3)
    mx.set_yticks([])
    mx.set_xticks([0, 0.5, 1], ["benign", "0.5", "malignant"], fontsize=8)
    fig.text(0.72, 0.76, f"P(malignant) = {p:.2f}", fontsize=10, color=INK)

    cost = sum(task.costs[k] for k in rec.path[:step])
    fig.text(0.72, 0.45, f"tests ordered: {step}", fontsize=10, color=INK)
    fig.text(0.72, 0.39, f"cost so far: {cost:.2f} of 1.00", fontsize=10, color=INK)
    if final:
        dx = "malignant" if rec.pred == 1 else "benign"
        truth = "malignant" if rec.y == 1 else "benign"
        fig.text(0.72, 0.26, f"Diagnosis: {dx}", fontsize=12, fontweight="bold",
                 color=MALIGNANT if rec.pred == 1 else BENIGN)
        fig.text(0.72, 0.19, f"Truth: {truth} ({'correct' if rec.pred == rec.y else 'wrong'})",
                 fontsize=10, color=INK)
    else:
        fig.text(0.72, 0.26, "deciding...", fontsize=11, color=INK_2, style="italic")
    fig.text(0.03, 0.08, "Breast Cancer Wisconsin (Diagnostic) - one of 114 patients the agent never saw in training.",
             fontsize=8, color=INK_2)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return imageio.imread(buf)


def main():
    setup()
    task = load_named_task(TASK)
    fold = next(iter_folds(task, seeds=(0,)))
    policy = load_policy(ppo_job(TASK, fold, LAM, RHO, save_policy=True))
    env = fold_env(fold, "test", LAM, RHO)
    recs = rollout(env, policy, range(env.n))
    lr = B._lr().fit(np.nan_to_num(fold.X_train), fold.train.y)
    probs = lr.predict_proba(np.nan_to_num(fold.X_test))[:, 1]
    masked = B.MaskedClassifier(fold, seed=fold.seed)

    frames, durations = [], []
    for title, rec in pick_patients(recs, probs):
        for step in range(len(rec.path) + 1):
            frames.append(frame(task, fold, masked, title, rec, step, final=False))
            durations.append(0.9)
        frames.append(frame(task, fold, masked, title, rec, len(rec.path), final=True))
        durations.append(2.6)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES_DIR / "agent_replay.gif"
    imageio.mimsave(out, frames, duration=durations, loop=0)
    print(f"  saved {out.relative_to(config.ROOT)}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
