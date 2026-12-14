"""Build the revised document set (LaTeX -> PDF, and Word) from the result files.

Documents (report/out/):
    One_More_Test_Progress_Report          status, feasibility, protocol and results so far
    One_More_Test_Final_Report             the revised final report (Q1, Q2, exact reference)
    One_More_Test_Response_to_Feedback     point-by-point response to the proposal feedback
    One_More_Test_Supplementary_Results    exploratory results (heart disease, robustness, ablations, demo)

Every number and table is computed here from results/*.csv, so the documents
cannot drift from the experiments. The prose lives in report/templates/*.tex;
tokens <<NUM:name>> and <<TABLE:name>> are filled in, <<PREAMBLE:label>> pulls
in the shared preamble.

Run from the repository root (after run_all.py):
    python report/build_documents.py              # all four documents, PDF + Word
    python report/build_documents.py --only progress --no-docx

Needs a LaTeX installation with latexmk (PDF) and pandoc (Word).
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import build_report as old  # noqa: E402  (table helpers, data/hyper-parameter/E4/E5 tables)
from onemoretest import config  # noqa: E402
from onemoretest.data import WDBC_TESTS, load_heart  # noqa: E402

R = ROOT / "results"
OUT = HERE / "out"
NUM, TAB = old.NUM, old.TAB
f, pct, esc, fmt_p = old.f, old.pct, old.esc, old.fmt_p
MINUS = re.compile(r"(?<![-\w$\\{])-(?=\d)")      # a hyphen before a number -> a real minus sign


def minus(text: str) -> str:
    return MINUS.sub("$-$", text)


def table(rows, *args, **kwargs):
    return old.table([[minus(c) for c in r] for r in rows], *args, **kwargs)


def pv(p) -> str:
    """Compact p-value for use inside a table cell."""
    return "$p{<}0.001$" if p < 0.001 else f"$p{{=}}{p:.2f}$" if p >= 0.01 else f"$p{{=}}{p:.3f}$"
B1, B3V, B4V = "B1 full panel (LR)", "B3 (tau chosen on validation)", "B4 (depth chosen on validation)"
SHORT = {"PPO": "PPO", B3V: "B3 (val.\\ $\\tau$)", B4V: "B4 (val.\\ depth)", B1: "Full panel (LR)",
         "B1 full panel (GBT)": "Full panel (GBT)"}

DOCS = {
    "progress":   ("One_More_Test_Progress_Report", "Progress Report", "progress.tex", False),
    "final":      ("One_More_Test_Final_Report", "Final Report (revised)", "final.tex", True),
    "response":   ("One_More_Test_Response_to_Feedback", "Response to Feedback", "response.tex", False),
    "supplement": ("One_More_Test_Supplementary_Results", "Supplementary Results", "supplement.tex", True),
    "course":     ("One_More_Test_CS898BG_Final_Report", "CS 898BG Final Report", "course.tex", True),
}
NO_DOCX = {"course"}          # the course report carries the code appendix: PDF only
WSU_ID = "B474f246"
CODE_FILES = [
    ("Setup and entry point", ["requirements.txt", "environment.yml", "run_all.py"]),
    ("The onemoretest package", ["onemoretest/__init__.py", "onemoretest/config.py", "onemoretest/data.py",
                                 "onemoretest/heart_tests.py", "onemoretest/env.py", "onemoretest/evaluation.py",
                                 "onemoretest/baselines.py", "onemoretest/tabular.py", "onemoretest/ppo_agent.py",
                                 "onemoretest/patient_stats.py", "onemoretest/utils.py", "onemoretest/plotting.py"]),
    ("Experiment and analysis scripts", ["experiments/common.py", "experiments/calibrate_ppo.py",
                                         "experiments/e1_frontier.py", "experiments/e2_exact_vs_learned.py",
                                         "experiments/e3_adaptive_caution.py", "experiments/patient_analysis.py",
                                         "experiments/time_fold.py", "experiments/e4_robustness.py",
                                         "experiments/e5_ablations.py", "experiments/make_figures.py",
                                         "experiments/summarize.py"]),
]


def code_appendix() -> str:
    """The listed source files as lstlisting blocks (real, selectable text in the PDF)."""
    parts, total = [], 0
    for group, files in CODE_FILES:
        parts.append(f"\\subsection{{{group}}}")
        for rel in files:
            path = ROOT / rel
            if not path.exists():
                continue
            code = path.read_text(encoding="utf-8").rstrip("\n")
            assert "\\end{lstlisting}" not in code
            total += code.count("\n") + 1
            lang = "Python" if rel.endswith(".py") else "{}"
            title = rel.replace("_", "\\_")
            parts.append(f"\\par\\medskip\\noindent{{\\small\\bfseries\\color{{accent}}\\texttt{{{title}}}}}\\par\\nopagebreak\n"
                         f"\\begin{{lstlisting}}[language={lang}]\n{code}\n\\end{{lstlisting}}")
    NUM["code_lines"] = f"{total:,}".replace(",", "{,}")
    return "\n\n".join(parts)



# --------------------------------------------------------------------------
# small formatting helpers
# --------------------------------------------------------------------------

def ci(m, lo, hi, d=3):
    return f"{m:.{d}f} ({lo:.{d}f}--{hi:.{d}f})"


def sci(m, lo, hi, d=3):
    """Signed estimate with CI (for differences)."""
    return f"{m:+.{d}f} ({lo:+.{d}f}, {hi:+.{d}f})"


def neg_ci(m, lo, hi, d=3):
    """Expected cost = -return: flip the sign and the interval."""
    return ci(-m, -hi, -lo, d)


def neg_sci(m, lo, hi, d=3):
    return sci(-m, -hi, -lo, d)


def pts(x, d=1):
    """A proportion difference in percentage points."""
    return f"{100 * x:+.{d}f}"


def knob_label(family: str, knob: str) -> str:
    if not isinstance(knob, str):
        return "--"
    parts = [p.strip() for p in knob.split(",")]
    rho = parts[0].replace("rho=", "$\\rho{=}") + "$"
    if len(parts) == 1:
        return rho
    name = {"PPO": "\\lambda", "B3 confidence stopping": "\\tau", "B5 random order": "\\tau",
            "B2 static panel": "k", "B4 decision tree": "\\text{depth}"}.get(family, "")
    return f"{rho}, ${name}{{=}}{parts[1]}$"


# --------------------------------------------------------------------------
# Q1: operating points, paired comparisons, matched sensitivity, failures
# --------------------------------------------------------------------------

def q1_tables(prefix="core", key="core", task_label="Breast cancer", dollars=None):
    ops = pd.read_csv(R / f"{prefix}_operating_points.csv")
    pair = pd.read_csv(R / f"{prefix}_paired.csv")
    unit = (lambda c: f"\\${c * dollars:.0f}") if dollars else (lambda c: f"{c:.3f}")

    def op_rows(rho, lams, methods):
        rows = []
        for lam in lams:
            for m in methods:
                r = ops[(ops.rho == rho) & (ops.lam == lam) & (ops.method == m)].iloc[0]
                rows.append([f"{lam:g}" if m == methods[0] else "", SHORT[m], f(r.mean_tests, 2),
                             unit(r.mean_cost), ci(r.sensitivity, r.sensitivity_lo, r.sensitivity_hi),
                             ci(r.specificity, r.specificity_lo, r.specificity_hi),
                             neg_ci(r.expected_return, r.expected_return_lo, r.expected_return_hi)])
        r = ops[(ops.rho == rho) & (ops.method == B1)].iloc[0]
        rows.append(["--", SHORT[B1], f(r.mean_tests, 1), unit(r.mean_cost),
                     ci(r.sensitivity, r.sensitivity_lo, r.sensitivity_hi),
                     ci(r.specificity, r.specificity_lo, r.specificity_hi), "see note"])
        return rows

    hdr = ["$\\lambda$", "Method", "Tests", "Test cost", "Sensitivity (95\\% CI)", "Specificity (95\\% CI)",
           "Expected cost (95\\% CI)"]
    note = ("Held-out patients; each patient's outcome is averaged over the 3 seeds and the intervals come from a "
            "stratified patient bootstrap. Expected cost = misdiagnosis loss + $\\lambda\\times$test cost (lower is "
            "better). B3's threshold is chosen on the validation split of each training fold. The full panel's "
            "expected cost depends on $\\lambda$ (it always pays 1); it is listed in the paired table.")
    for rho in (1.0, 5.0):
        for lams, tag, methods in (((0.03, 0.1, 0.3), "", ["PPO", B3V]),
                                   (tuple(config.LAMBDAS[:-1]), "_all", ["PPO", B3V, B4V])):
            TAB[f"{key}_ops_{int(rho)}{tag}"] = table(
                op_rows(rho, lams, methods), hdr, "rlrrllr",
                f"{task_label}, $\\rho={rho:g}$: operating points of PPO and the validation-tuned baselines"
                + ("" if not tag else " at every $\\lambda$ ($\\lambda=3$ omitted: no method tests)") + ".",
                f"tab:{key}_ops_{int(rho)}{tag}", size="\\footnotesize", notes=note if not tag else None)

    # paired PPO - B3 (validation) per lambda and rho
    rows = []
    for rho in (1.0, 5.0):
        for lam in config.LAMBDAS[:-1]:
            r = pair[(pair.rho == rho) & (pair.lam == lam) & (pair.a == "PPO") & (pair.b == B3V)].iloc[0]
            rows.append([f"{rho:g}" if lam == config.LAMBDAS[0] else "", f"{lam:g}",
                         sci(r.d_cost, r.d_cost_lo, r.d_cost_hi),
                         f"{pts(r.d_sensitivity)} ({pts(r.d_sensitivity_lo)}, {pts(r.d_sensitivity_hi)}); {pv(r.d_sensitivity_p)}",
                         f"{pts(r.d_specificity)} ({pts(r.d_specificity_lo)}, {pts(r.d_specificity_hi)}); {pv(r.d_specificity_p)}",
                         neg_sci(r.d_return, r.d_return_lo, r.d_return_hi), fmt_p(r.d_return_p)])
    TAB[f"{key}_paired"] = table(
        rows, ["$\\rho$", "$\\lambda$", "$\\Delta$ test cost", "$\\Delta$ sensitivity (pts)", "$\\Delta$ specificity (pts)",
               "$\\Delta$ expected cost", "$p$"], "rrllllr",
        f"{task_label}: PPO minus B3 with $\\tau$ chosen on validation, paired on the same held-out patients "
        "(negative cost differences favour PPO).", f"tab:{key}_paired", size="\\scriptsize",
        notes="One value per patient (mean over 3 seeds); 95\\% stratified patient-bootstrap intervals; $p$ from a "
              "paired sign-flip permutation test (10{,}000 permutations). Sensitivity and specificity differences in "
              "percentage points.")

    # versus the full panel
    rows = []
    for rho in (1.0, 5.0):
        for lam in (0.01, 0.1, 0.3):
            for a in ("PPO", B3V):
                r = pair[(pair.rho == rho) & (pair.lam == lam) & (pair.a == a) & (pair.b == B1)].iloc[0]
                rows.append([f"{rho:g}" if (lam == 0.01 and a == "PPO") else "", f"{lam:g}" if a == "PPO" else "",
                             SHORT[a], sci(r.d_cost, r.d_cost_lo, r.d_cost_hi, 2),
                             f"{pts(r.d_sensitivity)} ({pts(r.d_sensitivity_lo)}, {pts(r.d_sensitivity_hi)})",
                             fmt_p(r.d_sensitivity_p),
                             f"{pts(r.d_specificity)} ({pts(r.d_specificity_lo)}, {pts(r.d_specificity_hi)})",
                             fmt_p(r.d_specificity_p)])
    TAB[f"{key}_vs_full"] = table(
        rows, ["$\\rho$", "$\\lambda$", "Adaptive method", "$\\Delta$ test cost", "$\\Delta$ sens.\\ (pts)", "$p$",
               "$\\Delta$ spec.\\ (pts)", "$p$"], "rrlllrlr",
        f"{task_label}: adaptive methods minus the full panel (logistic regression) on the same held-out patients.",
        f"tab:{key}_vs_full", size="\\footnotesize",
        notes="Paired per-patient differences; 95\\% stratified patient-bootstrap intervals; sign-flip $p$-values.")
    return ops, pair


def matched_table(prefix="core", key="core"):
    m = pd.read_csv(R / f"{prefix}_matched_sensitivity.csv")
    fams = ["PPO", "B3 confidence stopping", "B5 random order", "B2 static panel", "B4 decision tree", B1]
    names = {"PPO": "PPO", "B3 confidence stopping": "B3 confidence stopping", "B5 random order": "B5 random order",
             "B2 static panel": "B2 static panel", "B4 decision tree": "B4 decision tree", B1: "Full panel (LR)"}
    rows = []
    for t in m.target.unique():
        g = m[m.target == t]
        tv = g.target_value.iloc[0]
        label = f"$\\ge${tv:.3f} (full panel)" if t.startswith("full") else f"$\\ge${t}"
        for i, fam in enumerate(fams):
            r = g[g.family == fam].iloc[0]
            if not r.feasible:
                rows.append([label if i == 0 else "", names[fam], "none", "--", "--", "--", "--", f"{100 * r.feasible_share:.0f}\\%"])
                continue
            rows.append([label if i == 0 else "", names[fam], knob_label(fam, r.knob),
                         ci(r.cost, r.cost_lo, r.cost_hi), f(r.sensitivity), f(r.specificity), f(r.mean_tests, 2),
                         f"{100 * r.feasible_share:.0f}\\%"])
        d = g[g.family == "PPO minus B3 (cost)"]
        if len(d):
            d = d.iloc[0]
            rows.append(["", "\\textit{PPO $-$ B3}", "", sci(d.cost, d.cost_lo, d.cost_hi), "", "", "", ""])
    TAB[f"{key}_matched"] = table(
        rows, ["Sensitivity target", "Family", "Operating point", "Test cost (95\\% CI)", "Sens.", "Spec.", "Tests",
               "Feasible"], "llllrrrr",
        "Cost at matched sensitivity: the cheapest held-out operating point of each method family that reaches the "
        "sensitivity target while keeping specificity $\\ge$0.95.", f"tab:{key}_matched", size="\\scriptsize",
        notes="Operating points pooled over $\\rho\\in\\{1,5\\}$ and each family's knob. This reads the held-out "
              "frontier and is descriptive: the point is selected on the evaluated patients, for every family alike. "
              "The interval re-selects the point in each of 1{,}000 patient-bootstrap replicates; ``Feasible'' is the "
              "share of replicates in which any point qualified.")
    return m


def failed_cases(key="core"):
    fc = pd.read_csv(R / "core_failed_cases.csv")
    rec = pd.read_csv(R / "e1_ppo_records.csv.gz", dtype={"path": str})
    rec = rec[(rec.task == "breast_cancer") & (rec.lam == 0.1) & (rec.rho == 1.0)]
    for rho in (1.0, 5.0):
        g = fc[fc.rho == rho]
        fn, fp = g[g.y == 1], g[g.y == 0]
        k = f"fc{int(rho)}"
        NUM[f"{k}_n"], NUM[f"{k}_fn"], NUM[f"{k}_fp"] = str(len(g)), str(len(fn)), str(len(fp))
        NUM[f"{k}_fn_full"] = str(int(fn.full_panel_also_wrong.sum()))
        NUM[f"{k}_fn_b3"] = str(int(fn.b3_also_wrong.sum()))
        NUM[f"{k}_fp_full"] = str(int(fp.full_panel_also_wrong.sum()))
        NUM[f"{k}_fp_b3"] = str(int(fp.b3_also_wrong.sum()))
        NUM[f"{k}_fn_tests"], NUM[f"{k}_fp_tests"] = f(fn.mean_tests.mean(), 1), f(fp.mean_tests.mean(), 1)
        NUM[f"{k}_fn_pgt"] = str(int((fn.full_panel_lr_p > 0.5).sum()))
        NUM[f"{k}_fn_short"] = str(int((fn.mean_tests <= 2.0).sum()))
    NUM["fc_all_tests"] = f(rec.n_tests.mean(), 1)
    NUM["fc_pos_n"] = str(int(rec.drop_duplicates("pid").y.sum()))
    g = fc[fc.rho == 1.0].sort_values(["y", "full_panel_lr_p"], ascending=[False, False])
    rows = [[str(int(r.pid)), "FN" if r.y == 1 else "FP", f"{int(r.seeds_wrong)}/3", f(r.mean_tests, 1),
             r.typical_path.replace(" > ", " $\\to$ "), f(r.full_panel_lr_p, 2),
             "yes" if r.full_panel_also_wrong else "no", "yes" if r.b3_also_wrong else "no"] for _, r in g.iterrows()]
    TAB["failed_list"] = table(
        rows, ["Row", "Error", "Seeds", "Tests", "Typical PPO path", "Full-panel $p$", "Full panel wrong",
               "B3 wrong"], "rlrrp{6.2cm}rrr",
        "Every breast-cancer patient that PPO ($\\lambda=0.1$, $\\rho=1$) misdiagnoses in at least 2 of the 3 seeds. "
        "``Row'': row in the UCI file (0-based). ``Full-panel $p$'': out-of-fold P(malignant) of a logistic regression "
        "on all 30 features. ``wrong'': the method is also wrong in $\\ge$2 of 3 seeds.", "tab:failed",
        size="\\scriptsize")

    paths = pd.read_csv(R / "core_paths.csv")
    counts = pd.read_csv(R / "core_test_counts.csv")
    for m, k in (("PPO", "ppo"), (B3V, "b3")):
        c = counts[(counts.rho == 1.0) & (counts.method == m)].set_index("n_tests").share
        NUM[f"one_{k}"] = pct(c.get(1, 0), 0)
        NUM[f"ten_{k}"] = pct(c.get(10, 0), 1)
        NUM[f"le2_{k}"] = pct(c[c.index <= 2].sum(), 0)
        p = paths[(paths.rho == 1.0) & (paths.method == m)]
        NUM[f"npaths_{k}"] = str(len(p))
    top = paths[(paths.rho == 1.0) & (paths.method == "PPO")].iloc[:5]
    rows = [[r.path.replace(" > ", " $\\to$ "), pct(r.share, 1), pct(r.accuracy, 1), pct(r.disease_share, 0)]
            for _, r in top.iterrows()]
    TAB["top_paths"] = table(rows, ["PPO test sequence", "Share", "Accuracy", "With cancer"], "lrrr",
                             "The five most common PPO test sequences (breast cancer, $\\lambda=0.1$, $\\rho=1$, all "
                             "seeds).", "tab:toppaths", size="\\footnotesize")


# --------------------------------------------------------------------------
# Q2: asymmetric error costs
# --------------------------------------------------------------------------

def q2_tables():
    lev = pd.read_csv(R / "e3_patient_level.csv")
    ctl = pd.read_csv(R / "e3_patient_control.csv")
    cols = []
    for src in ("PPO", "Exact"):
        for rho in (5, 20):
            cols.append(lev[lev.source.str.startswith(src) & (lev.comparison == f"rho={rho} vs rho=1")].iloc[0])
    labels = ["1 (most ambiguous)", "2", "3", "4", "5 (clearest)"]
    rows = [[labels[k]] + [ci(r[f"q{k + 1}_delta"], r[f"q{k + 1}_lo"], r[f"q{k + 1}_hi"], 2) for r in cols]
            for k in range(5)]
    rows.append(["\\textit{all patients}"] + [f(r.mean_delta_tests, 2) for r in cols])
    rows.append(["\\textit{quintile 1 $-$ 5}"] + [sci(r.q1_minus_q5, r.q1_minus_q5_lo, r.q1_minus_q5_hi, 2) for r in cols])
    rows.append(["\\textit{slope on ambiguity rank}"] + [sci(r.slope_on_rank, r.slope_lo, r.slope_hi, 2) for r in cols])
    TAB["q2_quintiles"] = table(
        rows, ["Ambiguity quintile", "PPO $\\rho{=}5$", "PPO $\\rho{=}20$", "Exact $\\rho{=}5$", "Exact $\\rho{=}20$"],
        "lllll", "Q2: extra tests per patient when a missed cancer costs $\\rho$ instead of 1 false alarm, by ambiguity "
        "quintile of the held-out patient (95\\% patient-bootstrap CI).", "tab:q2quint", size="\\footnotesize",
        notes="Ambiguity is $|\\mathrm{logit}\\,p|$ of a full-panel logistic regression fit on the same training data "
              "(quintile 1 = smallest = hardest). PPO: breast cancer, 10 tests, $\\lambda=0.1$, 569 patients averaged "
              "over 3 seeds. Exact: optimal policy of the reduced 5-test problem, 482 patients that were held out in at "
              "least one of 5 splits. A negative slope means the extra tests go to the hard cases.")
    for src, k in (("PPO", "ppo"), ("Exact", "ex")):
        for rho in (5, 20):
            r = lev[lev.source.str.startswith(src) & (lev.comparison == f"rho={rho} vs rho=1")].iloc[0]
            NUM[f"q2_{k}{rho}_all"] = f(r.mean_delta_tests, 2)
            NUM[f"q2_{k}{rho}_q1"], NUM[f"q2_{k}{rho}_q5"] = f(r.q1_delta, 2), f(r.q5_delta, 2)
            NUM[f"q2_{k}{rho}_gap"] = sci(r.q1_minus_q5, r.q1_minus_q5_lo, r.q1_minus_q5_hi, 2)
            NUM[f"q2_{k}{rho}_slope"] = sci(r.slope_on_rank, r.slope_lo, r.slope_hi, 2)

    rows = []
    for src in ("PPO", "Exact optimum"):
        for rho in (5.0, 20.0):
            r = ctl[(ctl.source == src) & (ctl.rho == rho)].iloc[0]
            k = f"ctl_{'ppo' if src == 'PPO' else 'ex'}{int(rho)}"
            NUM[f"{k}_dcost"] = neg_sci(r.d_return, r.d_return_lo, r.d_return_hi)
            NUM[f"{k}_p"] = fmt_p(r.d_return_p)
            NUM[f"{k}_dtests"] = f(r.d_tests, 2)
            if src == "PPO":
                NUM[f"{k}_dsens"] = pts(r.d_sensitivity)
                NUM[f"{k}_dspec"] = pts(r.d_specificity)
                sens = f"{pts(r.d_sensitivity)} ({pts(r.d_sensitivity_lo)}, {pts(r.d_sensitivity_hi)})"
                spec = f"{pts(r.d_specificity)} ({pts(r.d_specificity_lo)}, {pts(r.d_specificity_hi)})"
            else:
                sens = spec = "--"
            rows.append([("PPO, 569 patients" if src == "PPO" else "Exact optimum, 482 patients") if rho == 5 else "",
                         f"{rho:g}", f"{r.d_tests:+.2f}", sens, spec,
                         neg_sci(r.d_return, r.d_return_lo, r.d_return_hi), fmt_p(r.d_return_p)])
    TAB["q2_control"] = table(
        rows, ["Policy", "$\\rho$", "$\\Delta$ tests", "$\\Delta$ sens.\\ (pts)", "$\\Delta$ spec.\\ (pts)",
               "$\\Delta$ exp.\\ cost (95\\% CI)", "$p$"], "lrrllll",
        "Q2: the policy trained (or solved) at $\\rho$ minus the threshold-only control, on held-out patients. The "
        "control keeps the $\\rho=1$ test paths and only re-decides the diagnosis with the Bayes rule for $\\rho$.",
        "tab:q2ctrl", size="\\scriptsize",
        notes="Expected cost at that $\\rho$ (lower is better), so a negative difference means the extra evidence paid "
              "off. Paired per patient; patient-bootstrap intervals and sign-flip $p$-values.")


# --------------------------------------------------------------------------
# Reference: exact optimum of the empirical training MDP vs. held-out patients
# --------------------------------------------------------------------------

def reference_tables():
    s = pd.read_csv(R / "e2_summary.csv")
    hp = pd.read_csv(R / "e2_paired_heldout.csv")
    ex = s.drop_duplicates("seed").sort_values("seed")
    rows = []
    order = ["Q-learning (eps floor 0.1)", "Q-learning (GLIE, eps -> 0.01)", "Maskable PPO"]
    label = {"Q-learning (eps floor 0.1)": "Q-learning, $\\varepsilon$ floor", "Maskable PPO": "Maskable PPO",
             "Q-learning (GLIE, eps -> 0.01)": "Q-learning, GLIE"}
    for m in order:
        g = s[s.method == m].sort_values("seed")
        h = hp[(hp.method == m) & (hp.split == "all (patient means)")].iloc[0]
        better = int((g.test_return.values > ex.opt_test.values).sum())
        rows.append([label[m], f"{g.pct_above_opt_cost_train.mean():.1f}",
                     f"{g.pct_above_opt_cost_train.min():.1f}--{g.pct_above_opt_cost_train.max():.1f}",
                     f"{int((g.pct_above_opt_cost_train <= 2).sum())}/5", f(-g.train_return.mean()),
                     f(-g.test_return.mean()), neg_sci(h["diff"], h.diff_lo, h.diff_hi), fmt_p(h.p), f"{better}/5"])
    rows.append(["Exact optimal policy", "0.0", "--", "5/5", f(-ex.opt_train.mean()), f(-ex.opt_test.mean()), "--", "", "--"])
    TAB["ref"] = table(
        rows, ["Policy", "\\% above opt.", "Range", "$\\le$2\\%", "Train cost", "Held-out cost",
               "$\\Delta$ held-out vs exact", "$p$", "Better"], "lrrrrrlrr",
        "Reference: learned policies vs.\\ the exact optimum of the empirical training MDP (reduced problem, 5 random "
        "400/169 splits, $\\lambda=0.1$, $\\rho=5$). Tests and bin edges are chosen on each split's training patients.",
        "tab:ref", size="\\scriptsize",
        notes="``\\% above opt.'': expected cost on the training MDP relative to its exact optimum after 3 million "
              "episodes (Q-learning) or 300k steps (PPO). ``Held-out cost'': on the 169 held-out patients of each split. "
              "$\\Delta$: learned minus exact expected cost per held-out patient (negative = learned is better), "
              "patient means over splits with bootstrap CI; ``Better'': splits in which the learned policy's held-out cost "
              "is lower than the exact policy's.")
    NUM["ref_opt_train"], NUM["ref_opt_test"] = f(-ex.opt_train.mean()), f(-ex.opt_test.mean())
    NUM["ref_ratio"] = f"{ex.opt_test.mean() / ex.opt_train.mean():.1f}"
    NUM["ref_states"] = f"{ex.states.mean():.0f}"
    q = s[s.method.str.startswith("Q")]
    NUM["ref_q_lo"], NUM["ref_q_hi"] = f"{q.pct_above_opt_cost_train.min():.1f}", f"{q.pct_above_opt_cost_train.max():.1f}"
    fl, gl = s[s.method.str.contains("floor")], s[s.method.str.contains("GLIE")]
    NUM["ref_q_floor_within"] = str(int((fl.pct_above_opt_cost_train <= 2).sum()))
    NUM["ref_q_glie_within"] = str(int((gl.pct_above_opt_cost_train <= 2).sum()))
    NUM["ref_q_glie_mean"], NUM["ref_q_floor_mean"] = f"{gl.pct_above_opt_cost_train.mean():.1f}", f"{fl.pct_above_opt_cost_train.mean():.1f}"
    pp = s[s.method == "Maskable PPO"].sort_values("seed")
    NUM["ref_ppo_lo"], NUM["ref_ppo_hi"] = f"{pp.pct_above_opt_cost_train.min():.0f}", f"{pp.pct_above_opt_cost_train.max():.0f}"
    NUM["ref_ppo_test"] = f(-pp.test_return.mean())
    NUM["ref_ppo_better"] = str(int((pp.test_return.values > ex.opt_test.values).sum()))
    h = hp[(hp.method == "Maskable PPO") & (hp.split == "all (patient means)")].iloc[0]
    NUM["ref_ppo_diff"], NUM["ref_ppo_p"] = neg_sci(h["diff"], h.diff_lo, h.diff_hi), fmt_p(h.p)
    per = hp[(hp.method == "Maskable PPO") & (hp.split != "all (patient means)")]
    NUM["ref_ppo_sig_splits"] = str(int(((per.diff_lo > 0)).sum()))
    gen = (ex.opt_train - ex.opt_test)
    NUM["ref_gen_lo"], NUM["ref_gen_hi"] = f(gen.min()), f(gen.max())
    # tests chosen per split
    rows = [[str(int(r.seed)), r.tests, str(int(r.states)), f(-r.opt_train), f(-r.opt_test), f(r.opt_tests_per_patient, 2)]
            for _, r in ex.iterrows()]
    TAB["ref_splits"] = table(rows, ["Split", "Tests chosen on the 400 training patients", "States", "Opt.\\ train cost",
                                     "Opt.\\ held-out cost", "Tests"], "rlrrrr",
                              "Reduced problem: the five tests selected inside each split (greedy, cross-validated on "
                              "the training patients only), the number of reachable states and the exact optimum.",
                              "tab:refsplits", size="\\footnotesize")
    names = [set(t.split(", ")) for t in ex.tests]
    NUM["ref_always"] = ", ".join(sorted(set.intersection(*names)))
    NUM["ref_n_sets"] = str(len({frozenset(n) for n in names}))


# --------------------------------------------------------------------------
# headline numbers for the abstract / summaries
# --------------------------------------------------------------------------

def headline(ops, pair, matched):
    g = lambda rho, lam, m: ops[(ops.rho == rho) & (ops.lam == lam) & (ops.method == m)].iloc[0]  # noqa: E731
    p = g(1.0, 0.1, "PPO")
    b = g(1.0, 0.1, B3V)
    full = g(1.0, 0.1, B1)
    full5 = g(5.0, 0.1, B1)
    NUM["h_ppo_cost"], NUM["h_ppo_tests"] = f(p.mean_cost, 3), f(p.mean_tests, 1)
    NUM["h_ppo_sens"], NUM["h_ppo_spec"] = f(p.sensitivity), f(p.specificity)
    NUM["h_ppo_sens_ci"] = f"{p.sensitivity_lo:.3f}--{p.sensitivity_hi:.3f}"
    NUM["h_b3_cost"], NUM["h_b3_sens"], NUM["h_b3_spec"] = f(b.mean_cost), f(b.sensitivity), f(b.specificity)
    NUM["h_b3_tests"] = f(b.mean_tests, 1)
    NUM["h_full_sens"], NUM["h_full_spec"] = f(full.sensitivity), f(full.specificity)
    NUM["h_full5_sens"], NUM["h_full5_spec"] = f(full5.sensitivity), f(full5.specificity)
    NUM["h_ppo_pct"] = f"{100 * p.mean_cost:.0f}\\%"
    NUM["h_b3_pct"] = f"{100 * b.mean_cost:.0f}\\%"
    pr = lambda a, b_, rho=1.0, lam=0.1: pair[(pair.rho == rho) & (pair.lam == lam) & (pair.a == a) & (pair.b == b_)].iloc[0]  # noqa: E731
    r = pr("PPO", B1)
    NUM["h_vsfull_dsens"] = f"{pts(r.d_sensitivity)} ({pts(r.d_sensitivity_lo)} to {pts(r.d_sensitivity_hi)})"
    NUM["h_vsfull_dsens_p"] = fmt_p(r.d_sensitivity_p)
    NUM["h_vsfull_dspec"] = f"{pts(r.d_specificity)} ({pts(r.d_specificity_lo)} to {pts(r.d_specificity_hi)})"
    NUM["h_vsfull_dspec_p"] = fmt_p(r.d_specificity_p)
    r = pr(B3V, B1)
    NUM["h_b3full_dsens"] = f"{pts(r.d_sensitivity)} ({pts(r.d_sensitivity_lo)} to {pts(r.d_sensitivity_hi)})"
    NUM["h_b3full_dsens_p"] = fmt_p(r.d_sensitivity_p)
    r = pr("PPO", B3V)
    NUM["h_vsb3_dcost"] = sci(r.d_cost, r.d_cost_lo, r.d_cost_hi)
    NUM["h_vsb3_dexp"] = neg_sci(r.d_return, r.d_return_lo, r.d_return_hi)
    NUM["h_vsb3_p"] = fmt_p(r.d_return_p)
    NUM["h_vsb3_dspec"] = f"{pts(r.d_specificity)} ({pts(r.d_specificity_lo)} to {pts(r.d_specificity_hi)})"
    NUM["h_vsb3_dspec_p"] = fmt_p(r.d_specificity_p)
    NUM["h_vsb3_dsens"] = pts(r.d_sensitivity)
    # how many (lambda, rho) settings: PPO better / worse / indistinguishable from B3 in expected cost
    sub = pair[(pair.a == "PPO") & (pair.b == B3V) & (pair.lam < 3)]
    worse = int((sub.d_return_hi < 0).sum())     # interval excludes 0 in B3's favour
    better = int((sub.d_return_lo > 0).sum())    # interval excludes 0 in PPO's favour
    NUM["h_n_settings"], NUM["h_ppo_worse"], NUM["h_ppo_better"] = str(len(sub)), str(worse), str(better)
    NUM["h_ppo_tie"] = str(len(sub) - worse - better)
    cheaper = int((sub.d_cost_hi < 0).sum())
    NUM["h_ppo_cheaper"] = str(cheaper)
    # matched sensitivity
    t = matched[matched.target.str.startswith("full")]
    pp = t[t.family == "PPO"].iloc[0]
    NUM["m_full_target"] = f(pp.target_value)
    NUM["m_ppo_cost"] = f(pp.cost)
    NUM["m_ppo_ci"] = f"{pp.cost_lo:.3f}--{pp.cost_hi:.3f}"
    NUM["m_ppo_feas"] = f"{100 * pp.feasible_share:.0f}\\%"
    NUM["m_ppo_knob"] = knob_label("PPO", pp.knob)
    NUM["m_ppo_spec"] = f(pp.specificity)
    b3t = t[t.family == "B3 confidence stopping"].iloc[0]
    NUM["m_b3_cost"] = f(b3t.cost)
    b5t = t[t.family == "B5 random order"].iloc[0]
    NUM["m_b5_cost"] = f(b5t.cost) if b5t.feasible else "--"
    t93 = matched[matched.target == "0.93"]
    for fam, k in (("PPO", "ppo"), ("B3 confidence stopping", "b3"), ("B2 static panel", "b2"), ("B5 random order", "b5")):
        r = t93[t93.family == fam].iloc[0]
        NUM[f"m93_{k}"] = f(r.cost)
    d = t93[t93.family == "PPO minus B3 (cost)"].iloc[0]
    NUM["m93_diff"] = sci(d.cost, d.cost_lo, d.cost_hi)
    t95 = matched[matched.target == "0.95"]
    for fam, k in (("PPO", "ppo"), ("B3 confidence stopping", "b3")):
        r = t95[t95.family == fam].iloc[0]
        NUM[f"m95_{k}"] = f(r.cost)
        NUM[f"m95_{k}_feas"] = f"{100 * r.feasible_share:.0f}\\%"
    d = t95[t95.family == "PPO minus B3 (cost)"].iloc[0]
    NUM["m95_diff"] = sci(d.cost, d.cost_lo, d.cost_hi)
    d = t[t.family == "PPO minus B3 (cost)"].iloc[0]
    NUM["m_full_diff"] = sci(d.cost, d.cost_lo, d.cost_hi)


# --------------------------------------------------------------------------
# feasibility: timing and resources
# --------------------------------------------------------------------------

def timing_numbers():
    if not (R / "timing.json").exists():
        print("  (timing.json missing: run python -m experiments.time_fold)")
        return
    t = json.loads((R / "timing.json").read_text())
    NUM["t_machine"] = esc(t["machine"])
    NUM["t_agent"] = f"{t['ppo_seconds_per_agent']:.0f}"
    NUM["t_baselines"] = f"{t['baselines_seconds']:.0f}"
    NUM["t_fold_min"] = f"{t['fold_total_seconds'] / 60:.1f}"
    NUM["t_core_h1"] = f"{t['core_e1_estimate_hours_one_core']:.1f}"
    NUM["t_core_h2"] = f"{t['core_e1_estimate_hours_one_core'] / 2:.1f}"
    NUM["n_cache"] = str(len(list((R / "cache").glob("*.json"))))
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                         capture_output=True, text=True).stdout
    per_file = [int(n) for n in re.findall(r"^tests/\S+: (\d+)$", out, re.M)]
    m = re.search(r"(\d+) tests? collected", out)
    NUM["n_tests"] = str(sum(per_file)) if per_file else m.group(1) if m else str(sum(len(re.findall(r"^def test_", p.read_text(), re.M))
                                                  for p in (ROOT / "tests").glob("test_*.py")))
    e1 = pd.read_csv(R / "e1_runs.csv")
    p = e1[(e1.method == "PPO") & (e1.task == "breast_cancer")]
    NUM["t_agent_mean_all"] = f"{p.train_seconds.mean():.0f}"
    NUM["n_core_agents"] = str(len(p))


# --------------------------------------------------------------------------
# supplement: heart disease, cost schemes
# --------------------------------------------------------------------------

def supplement_tables():
    heart = load_heart()
    dollars = float(heart.dollar_costs.sum())
    q1_tables("supp_heart", "heart", "Heart disease (Cleveland, real Turney costs)", dollars=dollars)
    matched_table("supp_heart", "heart")
    e1 = pd.read_csv(R / "e1_runs.csv")
    rows = []
    for task in ("breast_cancer", "breast_cancer:effort", "breast_cancer:random"):
        d = e1[(e1.task == task) & (e1.rho == 1.0) & (e1.seed == 0)]
        for lam in (0.1, 0.3):
            p = d[(d.method == "PPO") & (d.lam == lam)].sort_values("fold")
            b = d[(d.method == B3V) & (d.lam == lam)].sort_values("fold")
            rows.append([task.split(":")[1] if ":" in task else "uniform", f"{lam:g}", f(p.mean_tests.mean(), 2),
                         f(p.mean_cost.mean()), f(p.balanced_accuracy.mean()), f(-p.expected_return.mean()),
                         f(-b.expected_return.mean()), f"{(p.expected_return.values > b.expected_return.values).sum()}/5"])
    TAB["schemes"] = table(rows, ["Cost scheme", "$\\lambda$", "Tests", "Test cost", "Bal.\\ acc.", "PPO exp.\\ cost",
                                  "B3 (val.\\ $\\tau$) exp.\\ cost", "PPO better"], "lrrrrrrr",
                           "Cost-scheme check (breast cancer, $\\rho=1$, seed 0, 5 folds). Expected cost per patient; "
                           "lower is better. ``PPO better'': folds in which PPO's expected cost is lower.",
                           "tab:schemes", size="\\footnotesize")
    NUM["panel_dollars"] = f"{dollars:.2f}"

    # ablations, patient level
    e5 = pd.read_csv(R / "supp_e5_paired.csv")
    rows = []
    for _, r in e5.iterrows():
        full = r.variant == "PPO (full)"
        rows.append([esc(r.variant), neg_ci(r.expected_return, r.expected_return_lo, r.expected_return_hi),
                     ci(r.sensitivity, r.sensitivity_lo, r.sensitivity_hi), f(r.specificity), f(r.mean_tests, 2),
                     "--" if full else neg_sci(r.vs_full_d_return, r.vs_full_d_return_lo, r.vs_full_d_return_hi),
                     "" if full else fmt_p(r.vs_full_d_return_p)])
        key = "full" if full else ("nomask" if "masking" in r.variant else "noflags")
        NUM[f"s_abl_{key}_cost"], NUM[f"s_abl_{key}_sens"] = f(-r.expected_return), f(r.sensitivity)
        if not full:
            NUM[f"s_abl_{key}_d"] = neg_sci(r.vs_full_d_return, r.vs_full_d_return_lo, r.vs_full_d_return_hi)
            NUM[f"s_abl_{key}_p"] = fmt_p(r.vs_full_d_return_p)
            NUM[f"s_abl_{key}_tests"] = f(r.mean_tests, 2)
    NUM["s_abl_full_tests"] = f(e5[e5.variant == "PPO (full)"].mean_tests.iloc[0], 2)
    TAB["e5"] = table(rows, ["Variant", "Expected cost (95\\% CI)", "Sensitivity (95\\% CI)", "Spec.", "Tests",
                             "$\\Delta$ vs full", "$p$"], "llllrlr",
                      "Ablations (breast cancer, $\\lambda=0.1$, $\\rho=1$), per patient over 3 seeds, paired with the "
                      "full agent; patient-bootstrap intervals and sign-flip $p$-values.", "tab:e5", size="\\scriptsize")


# --------------------------------------------------------------------------
# assemble
# --------------------------------------------------------------------------

def fill(template: str, header: str) -> str:
    pre = (HERE / "templates" / "preamble.tex").read_text(encoding="utf-8").replace("<<HEADER>>", header)
    template = template.replace("<<PREAMBLE>>", pre)
    for k, v in list(NUM.items()):
        NUM[k] = minus(v)
    return old.fill(template)


def build_docx(tex_path: Path, meta: dict, toc: bool):
    from docx_prep import prepare
    from style_docx import make_reference, polish

    src = prepare(tex_path.read_text(encoding="utf-8"), tex_path.with_suffix(".aux"), meta, OUT)
    tmp = OUT / "_pandoc_input.tex"
    tmp.write_text(src, encoding="utf-8")
    ref = make_reference()
    out = tex_path.with_suffix(".docx")
    pre = (HERE / "templates" / "preamble.tex").read_text(encoding="utf-8")
    bib = re.search(r"\\begin\{filecontents\*\}\[overwrite\]\{refs.bib\}\n(.*?)\\end\{filecontents\*\}", pre, re.S)
    (OUT / "refs.bib").write_text(bib.group(1), encoding="utf-8")
    shutil.copy(HERE / "figure_loop.png", OUT / "figure_loop.png")
    cmd = ["pandoc", tmp.name, "-f", "latex", "-t", "docx", "-o", out.name, "--reference-doc", str(ref),
           "--citeproc", "--bibliography", "refs.bib", "--resource-path", f".:{ROOT / 'figures'}",
           "-M", "link-citations=true"]
    if toc:
        cmd += ["--toc", "-M", "toc-title=Contents"]
    subprocess.run(cmd, cwd=OUT, check=True)
    tmp.unlink()
    for png in OUT.glob("_eq*.png"):
        png.unlink()
    polish(out)
    print(f"  saved {out.relative_to(ROOT)}")


def compute_all():
    NUM["report_date"] = datetime.date.today().strftime("%B %-d, %Y")
    old.data_tables(); old.hparam_table(); old.e1_tables(); old.e4_tables(); old.e5_tables()
    old.calibration_table()
    ops, pair = q1_tables()
    matched = matched_table()
    failed_cases(); q2_tables(); reference_tables(); headline(ops, pair, matched); timing_numbers()
    supplement_tables()
    NUM["wsu_id"] = WSU_ID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated: " + ",".join(DOCS))
    ap.add_argument("--no-docx", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--print-numbers", action="store_true")
    args = ap.parse_args()
    compute_all()
    if args.print_numbers:
        for k in sorted(NUM):
            print(f"{k:28s} {NUM[k]}")
        return
    OUT.mkdir(exist_ok=True)
    wanted = [d.strip() for d in args.only.split(",") if d.strip()] or list(DOCS)
    for key in wanted:
        name, header, tmpl, toc = DOCS[key]
        tex = fill((HERE / "templates" / tmpl).read_text(encoding="utf-8"), header)
        if "<<CODE_APPENDIX>>" in tex:
            tex = tex.replace("<<CODE_APPENDIX>>", code_appendix())
        tex_path = OUT / f"{name}.tex"
        tex_path.write_text(tex, encoding="utf-8")
        print(f"  saved {tex_path.relative_to(ROOT)}")
        if not args.no_pdf:
            r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                               cwd=OUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode:
                print(r.stdout[-3000:])
                raise SystemExit(f"LaTeX failed for {name}")
            print(f"  saved report/out/{name}.pdf")
        if not args.no_docx and key not in NO_DOCX and shutil.which("pandoc"):
            title = {"progress": "One More Test? Progress Report",
                     "final": "One More Test? Reinforcement Learning for Cost-Aware Sequential Diagnosis",
                     "response": "One More Test? Response to the Proposal Feedback",
                     "supplement": "One More Test? Supplementary Results"}[key]
            meta = {"title": title, "author": "Parisa Rostami, Wichita State University",
                    "date": f"{header} · Reinforcement Learning (instructor: Sourabh Bose) · {NUM['report_date']}"}
            build_docx(tex_path, meta, toc)


if __name__ == "__main__":
    main()
