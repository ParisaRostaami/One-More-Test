"""Build the web demo: one self-contained HTML file, docs/index.html.

The demo runs the trained agent *in the browser*: the PPO actor is a tiny
2 x 64 tanh network, so its weights are exported and re-implemented in a
few lines of JavaScript. The patients are the held-out patients of one fold
(seed 0, fold 0), which the agent never saw. The "Results" view shows the
study's patient-level results (from results/core_*.csv and friends).

docs/src/demo.html is the hand-written page; this script inlines the data
(window.DEMO) into it, so docs/index.html works when opened straight from
disk, attached to an e-mail, or served by GitHub Pages.

Run after E1-E3 and the patient analysis:
    python -m experiments.export_demo
    python -m experiments.export_demo --artifact out.html   # also a body-only copy for hosted pages
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from onemoretest import baselines as B
from onemoretest import config
from onemoretest.data import Standardizer
from onemoretest.evaluation import aggregate, compute_metrics, rollout
from onemoretest.utils import cv_splits, fold_env, iter_folds

from .common import load_named_task, load_policy, ppo_job

TASK, LAM, RHO = "breast_cancer", config.DEFAULT_LAMBDA, config.DEFAULT_RHO
STAT_NAMES = ["mean", "SE", "worst"]


def headline() -> dict | None:
    """Cross-validated numbers shown on the page (from E1); None until E1 has run."""
    path = config.RESULTS_DIR / "e1_runs.csv"
    if not path.exists():
        return None
    e1 = pd.read_csv(path)
    d = e1[(e1.task == TASK) & (e1.rho == RHO)]
    if d[(d.method == "PPO") & (d.lam == LAM)].empty:      # e.g. quick mode uses other lambdas
        return None
    ppo = aggregate(d[(d.method == "PPO") & (d.lam == LAM)].assign(k=1), ["k"],
                    ["sensitivity", "specificity", "mean_tests", "mean_cost"]).iloc[0]
    full = aggregate(d[d.method == "B1 full panel (LR)"].assign(k=1), ["k"],
                     ["sensitivity", "specificity"]).iloc[0]
    return {"runs": int(ppo["runs"]),
            "ppo": {k: float(ppo[k]) for k in ("sensitivity", "specificity", "mean_tests", "mean_cost")},
            "full_panel": {k: float(full[k]) for k in ("sensitivity", "specificity")}}


R = config.RESULTS_DIR
B3V, B4V, B1 = "B3 (tau chosen on validation)", "B4 (depth chosen on validation)", "B1 full panel (LR)"


def _r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def study_results() -> dict | None:
    """Patient-level numbers for the Results view; None until the patient analysis has run."""
    need = ["core_operating_points.csv", "core_paired.csv", "e3_patient_level.csv", "e3_patient_control.csv",
            "e2_summary.csv", "e2_paired_heldout.csv", "core_failed_cases.csv", "e1_runs.csv"]
    if not all((R / n).exists() for n in need):
        return None
    ops = pd.read_csv(R / "core_operating_points.csv")
    cols = ["mean_cost", "sensitivity", "specificity", "expected_return"]
    op_rows = []
    for r in ops[ops.method.isin(["PPO", B3V, B4V, B1])].itertuples():
        row = {"rho": r.rho, "lam": r.lam, "method": r.method, "tests": _r(r.mean_tests, 3)}
        for c in cols:
            row[c] = [_r(getattr(r, c)), _r(getattr(r, f"{c}_lo")), _r(getattr(r, f"{c}_hi"))]
        op_rows.append(row)
    # descriptive knob sweeps of the simple baselines (means over runs)
    e1 = pd.read_csv(R / "e1_runs.csv")
    e1 = e1[e1.task == TASK]
    sweeps = []
    for (m, rho, param), g in e1[e1.method.isin(["B2 static panel", "B3 confidence stopping", "B5 random order"])
                                 ].groupby(["method", "rho", "param"]):
        sweeps.append({"method": m, "rho": rho, "param": param, "mean_cost": _r(g.mean_cost.mean()),
                       "sensitivity": _r(g.sensitivity.mean()), "specificity": _r(g.specificity.mean())})
    pair = pd.read_csv(R / "core_paired.csv")
    pairs = []
    for r in pair[(pair.a == "PPO") & (pair.lam < 3)].itertuples():
        pairs.append({"rho": r.rho, "lam": r.lam, "b": r.b,
                      "d_cost": [_r(r.d_cost), _r(r.d_cost_lo), _r(r.d_cost_hi)],
                      "d_expected_cost": [_r(-r.d_return), _r(-r.d_return_hi), _r(-r.d_return_lo)],
                      "p": _r(r.d_return_p, 3), "p_sensitivity": _r(r.d_sensitivity_p, 3),
                      "p_specificity": _r(r.d_specificity_p, 3),
                      "d_sensitivity": [_r(r.d_sensitivity), _r(r.d_sensitivity_lo), _r(r.d_sensitivity_hi)],
                      "d_specificity": [_r(r.d_specificity), _r(r.d_specificity_lo), _r(r.d_specificity_hi)]})
    lev = pd.read_csv(R / "e3_patient_level.csv")
    q2 = [{"source": "PPO" if r.source.startswith("PPO") else "Exact optimum",
           "rho": float(r.comparison.split("=")[1].split()[0]), "all": _r(r.mean_delta_tests, 3),
           "q": [[_r(getattr(r, f"q{k}_delta"), 3), _r(getattr(r, f"q{k}_lo"), 3), _r(getattr(r, f"q{k}_hi"), 3)]
                 for k in range(1, 6)],
           "gap": [_r(r.q1_minus_q5, 3), _r(r.q1_minus_q5_lo, 3), _r(r.q1_minus_q5_hi, 3)]}
          for r in lev.itertuples()]
    ctl = pd.read_csv(R / "e3_patient_control.csv")
    control = [{"source": r.source, "rho": r.rho,
                "d_expected_cost": [_r(-r.d_return), _r(-r.d_return_hi), _r(-r.d_return_lo)], "p": _r(r.d_return_p, 3)}
               for r in ctl[ctl.rho > 1].itertuples()]
    s = pd.read_csv(R / "e2_summary.csv")
    ex = s.drop_duplicates("seed").sort_values("seed")
    ref = [{"method": "Exact optimum", "train": [_r(-v) for v in ex.opt_train], "held_out": [_r(-v) for v in ex.opt_test]}]
    for m, label in (("Q-learning (eps floor 0.1)", "Q-learning, \u03b5 floor"),
                     ("Q-learning (GLIE, eps -> 0.01)", "Q-learning, GLIE"), ("Maskable PPO", "Maskable PPO")):
        g = s[s.method == m].sort_values("seed")
        ref.append({"method": label, "train": [_r(-v) for v in g.train_return],
                    "held_out": [_r(-v) for v in g.test_return]})
    hp = pd.read_csv(R / "e2_paired_heldout.csv")
    h = hp[(hp.method == "Maskable PPO") & (hp.split == "all (patient means)")].iloc[0]
    fc = pd.read_csv(R / "core_failed_cases.csv")
    fc = fc[fc.rho == 1.0]
    return {"ops": op_rows, "sweeps": sweeps, "pairs": pairs, "q2": q2, "control": control, "ref": ref,
            "ref_ppo_vs_exact": {"d_expected_cost": [_r(-h["diff"]), _r(-h.diff_hi), _r(-h.diff_lo)], "p": _r(h.p, 3)},
            "failed": {"n": int(len(fc)), "fn": int((fc.y == 1).sum()), "fp": int((fc.y == 0).sum()),
                       "fn_also_b3": int(fc[fc.y == 1].b3_also_wrong.sum()),
                       "fn_also_full": int(fc[fc.y == 1].full_panel_also_wrong.sum()),
                       "fn_tests": _r(fc[fc.y == 1].mean_tests.mean(), 2)},
            "n_patients": 569, "n_seeds": 3}


def body_only(html: str) -> str:
    """The page without its document skeleton (for hosts that add their own <html>/<head>/<body>)."""
    head = html[html.index("<head>") + 6: html.index("</head>")]
    head = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*', "", head)
    body = html[html.index("<body>") + 6: html.rindex("</body>")]
    return head.strip() + "\n" + body.strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="", help="also write a body-only copy of the page here")
    args = ap.parse_args()
    task = load_named_task(TASK)
    fold = next(iter_folds(task, seeds=(0,)))
    result = ppo_job(TASK, fold, LAM, RHO, save_policy=True)     # cached from E1
    policy = load_policy(result)
    scaler = Standardizer().fit(fold.train.X)
    masked = B.MaskedClassifier(fold, seed=fold.seed)

    env = fold_env(fold, "test", LAM, RHO)
    recs = rollout(env, policy, range(env.n))
    lr = B._lr().fit(np.nan_to_num(fold.X_train), fold.train.y)
    p_full = lr.predict_proba(np.nan_to_num(fold.X_test))[:, 1]

    # Typical ranges (10th-90th percentile) of each feature in training patients, per class
    ranges = {}
    for label, name in ((0, "benign"), (1, "malignant")):
        Xc = fold.train.X[fold.train.y == label]
        ranges[name] = np.percentile(Xc, [10, 90], axis=0).T.round(4).tolist()

    tests = []
    for k, name in enumerate(task.test_names):
        tests.append({"name": name, "cost": float(task.costs[k]),
                      "features": [{"col": int(c), "label": f"{name} ({STAT_NAMES[j]})"}
                                   for j, c in enumerate(task.groups[k])]})

    original_rows = cv_splits(task.y, seed=0)[0][1]      # dataset row of each held-out patient
    patients = []
    for i, r in enumerate(recs):
        patients.append({"id": int(original_rows[i]), "y": int(r.y),
                         "raw": fold.test.X[i].round(5).tolist(),
                         "agent_path": list(r.path), "agent_pred": int(r.pred),
                         "p_full": round(float(p_full[i]), 4)})

    demo = {
        "task": "Breast Cancer Wisconsin (Diagnostic)", "lam": LAM, "rho": RHO,
        "tests": tests,
        "mean": scaler.mean_.round(6).tolist(), "std": scaler.std_.round(6).tolist(),
        "policy": {k: np.round(np.array(v), 6).tolist() for k, v in policy.to_json().items()},
        "masked_lr": {"coef": masked.model.coef_[0].round(6).tolist(),
                      "intercept": float(masked.model.intercept_[0])},
        "ranges": ranges,
        "patients": patients,
        "fold_metrics": compute_metrics(recs, LAM, RHO),
        "headline": headline(),
        "results": study_results(),
    }
    data = json.dumps(demo, separators=(",", ":"), default=float)
    template = (config.ROOT / "docs" / "src" / "demo.html").read_text(encoding="utf-8")
    marker = "<!-- DEMO DATA -->"
    assert marker in template, "docs/src/demo.html needs the <!-- DEMO DATA --> marker"
    page = template.replace(marker, "<script>\n// Generated by experiments/export_demo.py from results/ - "
                                    "do not edit by hand.\nwindow.DEMO = " + data + ";\n</script>")
    out = config.DEMO_DIR / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"  saved {out.relative_to(config.ROOT)}  ({len(patients)} held-out patients, "
          f"{len(page) / 1024:.0f} KB, self-contained)")
    if args.artifact:
        with open(args.artifact, "w", encoding="utf-8") as fh:
            fh.write(body_only(page))
        print(f"  saved {args.artifact}")


if __name__ == "__main__":
    main()
