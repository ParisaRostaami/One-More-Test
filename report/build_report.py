"""First-version report builder (superseded by build_documents.py, which imports its table helpers).

Build the original final report (LaTeX -> PDF, and a Word version) from the result CSVs.

Every number and table in the report is produced here from results/*.csv, so
the report can never drift from the experiments. The prose lives in
report_template.tex; tokens like <<NUM:name>> and <<TABLE:name>> are filled in.

Run from the repository root:
    python report/build_report.py            # .tex + .pdf + .docx
    python report/build_report.py --no-docx  # skip the Word version

Needs: a LaTeX installation with latexmk (PDF) and pandoc (Word).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from onemoretest import config  # noqa: E402
from onemoretest.data import WDBC_TESTS, load_heart, load_wdbc, wdbc_costs  # noqa: E402
from onemoretest.evaluation import aggregate, bootstrap_ci  # noqa: E402

HERE = Path(__file__).resolve().parent
R = ROOT / "results"
NAME = "One_More_Test_Final_Report"
NUM: dict[str, str] = {}
TAB: dict[str, str] = {}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def f(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def pval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table(rows: list[list[str]], header: list[str], spec: str, caption: str, label: str,
          size: str = "\\small", notes: str | None = None) -> str:
    """A booktabs table (pandoc also converts this cleanly to Word)."""
    lines = [f"\\begin{{table}}[htbp]", "\\centering", size,
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\footnotesize {notes}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def esc(text: str) -> str:
    """Escape LaTeX special characters in plain text taken from result files."""
    for a, b in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("&", "\\&"), ("_", "\\_"), ("#", "\\#")):
        text = text.replace(a, b)
    return text


SHORT_WDBC = ["radius", "texture", "perim.", "area", "smooth.", "compact.", "concav.", "conc.~pts", "symm.", "fractal"]
SHORT_HEART = {"blood test": "Blood", "resting ECG": "Rest.~ECG", "exercise ECG": "Ex.~ECG",
               "thallium scan": "Thallium", "fluoroscopy": "Fluoro."}


def ci_cell(m, lo, hi):
    return f"{m:.3f} ({lo:.3f}--{hi:.3f})"


# --------------------------------------------------------------------------
# data tables
# --------------------------------------------------------------------------

def data_tables():
    bc = load_wdbc()
    NUM["bc_n"], NUM["bc_pos"] = str(bc.n_patients), str(int(bc.y.sum()))
    NUM["bc_prev"] = pct(bc.y.mean(), 1)
    heart = load_heart()
    rows = []
    for site, label in (("cleveland", "Cleveland"), ("hungary", "Hungary"),
                        ("switzerland", "Switzerland"), ("va", "VA Long Beach")):
        m = heart.site == site
        avail = heart.available[m].mean(axis=0)
        rows.append([label, str(int(m.sum())), pct(heart.y[m].mean(), 1),
                     str(int((heart.y[m] == 0).sum()))] + [f"{100 * a:.0f}" for a in avail])
    TAB["sites"] = table(
        rows, ["Hospital", "Patients", "Disease", "Healthy"] + [SHORT_HEART[t] for t in heart.test_names],
        "lrrr" + "r" * heart.n_tests,
        "UCI Heart Disease by hospital: size, prevalence, and the percentage of patients for whom each "
        "procedure was recorded (an unrecorded procedure is an unavailable action).", "tab:sites",
        size="\\footnotesize")
    NUM["heart_n"] = str(heart.n_patients)

    from onemoretest.heart_tests import parse_expense  # noqa
    rows = []
    for name, members, dollars in zip(heart.test_names, heart.test_members, heart.dollar_costs):
        rows.append([name, ", ".join(f"\\texttt{{{m}}}" for m in members), f"\\${dollars:.2f}",
                     f"{dollars / heart.dollar_costs.sum():.3f}"])
    rows.append(["\\textit{full panel}", "", f"\\${heart.dollar_costs.sum():.2f}", "1.000"])
    TAB["costs"] = table(rows, ["Procedure (test)", "Measurements revealed", "Cost (CAD)", "Normalised"],
                         "llrr", "Heart-disease procedures and their costs, derived from Turney's "
                         "\\texttt{heart-disease.expense} and \\texttt{heart-disease.group} files: the first "
                         "measurement of a group at full price, the others at the discount price.", "tab:costs")
    NUM["panel_dollars"] = f"{heart.dollar_costs.sum():.2f}"

    rows = []
    for scheme in ("uniform", "effort", "random"):
        rows.append([scheme] + [f"{c:.3f}" for c in wdbc_costs(scheme)])
    TAB["wdbc_costs"] = table(
        rows, ["Scheme"] + SHORT_WDBC, "l" + "r" * 10,
        "Simulated test costs for breast cancer (normalised to sum to 1). \\emph{Effort}: size features 1, "
        "texture-type features 2, shape descriptors 3; \\emph{random}: one fixed Dirichlet draw.",
        "tab:wdbccosts", size="\\scriptsize")


def hparam_table():
    k = config.PPO_KWARGS
    rows = [["Algorithm", "Maskable PPO (sb3-contrib 2.9.0)"],
            ["Policy / value network", "MLP, 2 hidden layers of 64 units, tanh, separate heads"],
            ["Parallel environments", str(config.PPO_N_ENVS)],
            ["Rollout length per env / batch size", f"{k['n_steps']} / {k['batch_size']}"],
            ["Epochs per update", str(k["n_epochs"])],
            ["Learning rate", f"{k['learning_rate']:g}"],
            ["Discount $\\gamma$ / GAE $\\lambda_{GAE}$", f"{k['gamma']:g} / {k['gae_lambda']:g}"],
            ["Clip range / entropy coefficient", f"{k['clip_range']:g} / {k['ent_coef']:g}"],
            ["Training budget", f"{config.PPO_TIMESTEPS:,} environment steps".replace(",", "{,}")],
            ["Early stopping", f"greedy policy scored on validation patients every "
                               f"{config.PPO_EVAL_EVERY:,} steps; best kept".replace(",", "{,}")],
            ["Reward scaling (training only)", "$1/\\max(1,\\rho)$"],
            ["Observation noise", "none (calibration, Appendix~\\ref{app:tables})"]]
    TAB["hparams"] = table(rows, ["Setting", "Value"], "lp{8.2cm}", "Maskable PPO configuration "
                           "(identical for every run).", "tab:hparams")


# --------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------

def e1_tables():
    e1 = pd.read_csv(R / "e1_runs.csv")
    better, signif, ppo_better_sig = 0, 0, 0
    total = 0
    for task, key in (("breast_cancer", "bc"), ("heart:cleveland", "heart")):
        for rho in (1.0, 5.0):
            d = e1[(e1.task == task) & (e1.rho == rho)]
            full = aggregate(d[d.method == "B1 full panel (LR)"].assign(k=1), ["k"],
                             ["sensitivity", "specificity"]).iloc[0]
            b3 = d[d.method == "B3 confidence stopping"]
            rows = []
            for lam in sorted(d[d.method == "PPO"].lam.unique()):
                p = d[(d.method == "PPO") & (d.lam == lam)].sort_values(["seed", "fold"])
                agg = aggregate(p.assign(k=1), ["k"], ["sensitivity", "specificity"]).iloc[0]
                b3r = b3.assign(ret=-(b3.error_loss + lam * b3.mean_cost))
                tau = b3r.groupby("param")["ret"].mean().idxmax()
                b3best = b3r[b3r.param == tau].sort_values(["seed", "fold"])
                pv = pval(p.expected_return.values, b3best.ret.values)
                cost = p.mean_cost.mean()
                cost_txt = f"{cost:.3f}" if task == "breast_cancer" else f"\\${cost * float(NUM['panel_dollars']):.0f}"
                rows.append([f"{lam:g}", f"{p.mean_tests.mean():.2f}", cost_txt,
                             ci_cell(agg.sensitivity, agg.sensitivity_lo, agg.sensitivity_hi),
                             ci_cell(agg.specificity, agg.specificity_lo, agg.specificity_hi),
                             f"{-p.expected_return.mean():.3f}", f"{-b3best.ret.mean():.3f}", f"{tau:g}", fmt_p(pv)])
                if task == "breast_cancer":
                    total += 1
                    if b3best.ret.mean() > p.expected_return.mean() + 1e-12:
                        better += 1
                        signif += pv < 0.05
                    elif pv < 0.05:
                        ppo_better_sig += 1
            cap_task = ("Breast cancer (simulated uniform costs)" if task == "breast_cancer"
                        else "Heart disease, Cleveland (real Turney costs)")
            note = (f"Full panel (logistic regression): sensitivity {full.sensitivity:.3f}, specificity "
                    f"{full.specificity:.3f}. Costs per patient are expected misdiagnosis loss + "
                    f"$\\lambda\\times$test cost (lower is better). B3 uses the threshold $\\tau$ with the best mean "
                    f"held-out cost, chosen in hindsight, which favours the baseline. $p$: paired Wilcoxon test over "
                    f"15 runs.")
            TAB[f"e1_{key}_{int(rho)}"] = table(
                rows, ["$\\lambda$", "Tests", "Test cost", "Sensitivity (95\\% CI)", "Specificity (95\\% CI)",
                       "PPO cost", "B3 cost", "B3 $\\tau$", "$p$"],
                "rrrllrrrr", f"E1: PPO operating points, {cap_task}, $\\rho = {rho:g}$.",
                f"tab:e1_{key}_{int(rho)}", size="\\footnotesize", notes=note)
            if task == "breast_cancer" and rho == 1.0:
                NUM["bc_full_sens"], NUM["bc_full_spec"] = f(full.sensitivity), f(full.specificity)
    NUM["b3_better"], NUM["b3_sig"], NUM["b3_total"] = str(better), str(signif), str(total)
    NUM["ppo_better_sig"] = str(ppo_better_sig)

    # headline operating point
    d = e1[(e1.task == "breast_cancer") & (e1.rho == 1.0) & (e1.method == "PPO") & (e1.lam == 0.1)]
    NUM["bc_tests"], NUM["bc_cost"] = f(d.mean_tests.mean(), 1), f(d.mean_cost.mean(), 2)
    NUM["bc_cost_red"] = f"{100 * (1 - d.mean_cost.mean()):.0f}\\%"
    NUM["bc_sens"], NUM["bc_spec"] = f(d.sensitivity.mean(), 3), f(d.specificity.mean(), 3)
    NUM["bc_ret"] = f(-d.expected_return.mean(), 3)
    pp = e1[(e1.task == "breast_cancer") & (e1.method == "PPO") & (e1.lam <= 0.3)]
    costs = pp.groupby(["rho", "lam"]).mean_cost.mean()
    NUM["bc_red_lo"], NUM["bc_red_hi"] = f"{100 * (1 - costs.max()):.0f}", f"{100 * (1 - costs.min()):.0f}"
    NUM["bc_cost_lo"], NUM["bc_cost_hi"] = f"{100 * costs.min():.0f}", f"{100 * costs.max():.0f}"

    # early-stopping optimism and runtime
    p = e1[e1.method == "PPO"]
    gap = p.groupby(["task", "rho"]).apply(lambda g: (g.val_best - g.expected_return).mean())
    NUM["es_bc1"], NUM["es_bc5"] = f(gap[("breast_cancer", 1.0)]), f(gap[("breast_cancer", 5.0)])
    NUM["es_h1"], NUM["es_h5"] = f(gap[("heart:cleveland", 1.0)]), f(gap[("heart:cleveland", 5.0)])
    NUM["ppo_seconds"] = f"{p.train_seconds.mean():.0f}"
    NUM["e1_runs"] = str(len(p))
    NUM["best_step_bc"] = f"{p[p.task == 'breast_cancer'].best_step.mean() / 1000:.0f}"
    NUM["best_step_h"] = f"{p[p.task == 'heart:cleveland'].best_step.mean() / 1000:.0f}"

    # heart headline
    h = e1[(e1.task == "heart:cleveland") & (e1.rho == 1.0)]
    hp = h[(h.method == "PPO") & (h.lam == 0.01)]
    hf = h[h.method == "B1 full panel (LR)"]
    NUM["h_tests"], NUM["h_dollars"] = f(hp.mean_tests.mean(), 2), f"{hp.mean_cost.mean() * float(NUM['panel_dollars']):.0f}"
    NUM["h_sens"], NUM["h_spec"] = f(hp.sensitivity.mean()), f(hp.specificity.mean())
    NUM["h_full_sens"], NUM["h_full_spec"] = f(hf.sensitivity.mean()), f(hf.specificity.mean())

    # cost schemes
    rows = []
    for task in ("breast_cancer", "breast_cancer:effort", "breast_cancer:random"):
        d = e1[(e1.task == task) & (e1.rho == 1.0) & (e1.seed == 0)]
        for lam in (0.1, 0.3):
            p = d[(d.method == "PPO") & (d.lam == lam)]
            b3 = d[d.method == "B3 confidence stopping"].assign(ret=lambda x: -(x.error_loss + lam * x.mean_cost))
            best = b3.groupby("param")["ret"].mean().max()
            rows.append([task.split(":")[1] if ":" in task else "uniform", f"{lam:g}", f(p.mean_tests.mean(), 2),
                         f(p.mean_cost.mean()), f(p.balanced_accuracy.mean()), f(-p.expected_return.mean()), f(-best)])
    TAB["schemes"] = table(rows, ["Cost scheme", "$\\lambda$", "Tests", "Test cost", "Bal. accuracy",
                                  "PPO cost", "B3 best cost"], "lrrrrrr",
                           "E1 cost-scheme check (breast cancer, $\\rho=1$, seed 0, 5 folds). Expected cost per "
                           "patient; lower is better.", "tab:schemes")

    # what the agent does
    rec = pd.read_csv(R / "e1_ppo_records.csv.gz", dtype={"path": str})
    rec["path"] = rec["path"].fillna("")
    d = rec[(rec.task == "breast_cancer") & (rec.lam == 0.1) & (rec.rho == 1.0)].copy()
    first = d.path.apply(lambda s: WDBC_TESTS[int(s.split("-")[0])] if s else "none")
    share = first.value_counts(normalize=True)
    NUM["first_cp"] = pct(share.get("concave points", 0), 0)
    NUM["first_area"], NUM["first_radius"], NUM["first_perim"] = (pct(share.get(k, 0), 0) for k in ("area", "radius", "perimeter"))
    NUM["one_test"] = pct((d.n_tests == 1).mean(), 0)
    NUM["le_two"] = pct((d.n_tests <= 2).mean(), 0)
    NUM["n_paths"] = str(d.path.nunique())
    acc = d.assign(c=(d.y == d.pred)).groupby(np.minimum(d.n_tests, 4)).c.mean()
    NUM["acc1"], NUM["acc2"], NUM["acc3"], NUM["acc4"] = (pct(acc.get(k, np.nan), 1) for k in (1, 2, 3, 4))


# --------------------------------------------------------------------------
# E2
# --------------------------------------------------------------------------

def e2_tables():
    s = pd.read_csv(R / "e2_summary.csv")
    rows = []
    for m, g in s.groupby("method", sort=False):
        within = int((g.pct_above_opt_cost_train <= 2).sum())
        rows.append([esc(m).replace("->", "$\\to$"), f"{g.pct_above_opt_cost_train.mean():.1f}",
                     f"{g.pct_above_opt_cost_train.min():.1f}--{g.pct_above_opt_cost_train.max():.1f}",
                     f"{within}/5", f(-g.train_return.mean()), f(-g.test_return.mean())])
    ex = s.drop_duplicates("seed")
    rows.append(["Exact optimal policy", "0.0", "0.0", "5/5", f(-ex.opt_train.mean()), f(-ex.opt_test.mean())])
    TAB["e2"] = table(rows, ["Method", "\\% above opt.", "Range", "$\\le$2\\%", "Train cost", "Held-out cost"],
                      "lrrrrr", "E2: learned policies vs.\\ the exact optimum on the reduced problem "
                      "(5 random 400/169 splits, $\\lambda=0.1$, $\\rho=5$). ``\\% above opt.'': expected cost on the "
                      "training MDP relative to the optimum, after 3 million episodes (Q-learning) or 300k steps (PPO).",
                      "tab:e2")
    q = s[s.method.str.startswith("Q")]
    NUM["q_lo"], NUM["q_hi"] = f"{q.pct_above_opt_cost_train.min():.1f}", f"{q.pct_above_opt_cost_train.max():.1f}"
    fl = s[s.method.str.contains("floor")]
    gl = s[s.method.str.contains("GLIE")]
    NUM["q_floor_within"], NUM["q_glie_within"] = str(int((fl.pct_above_opt_cost_train <= 2).sum())), str(int((gl.pct_above_opt_cost_train <= 2).sum()))
    NUM["q_floor_mean"], NUM["q_glie_mean"] = f"{fl.pct_above_opt_cost_train.mean():.1f}", f"{gl.pct_above_opt_cost_train.mean():.1f}"
    NUM["q_ep5"] = f"{gl.episodes_to_5pct.median() / 1e3:.0f}"
    pp = s[s.method == "Maskable PPO"]
    NUM["ppo_gap_lo"], NUM["ppo_gap_hi"] = f"{pp.pct_above_opt_cost_train.min():.0f}", f"{pp.pct_above_opt_cost_train.max():.0f}"
    NUM["ppo_test"], NUM["opt_test"], NUM["opt_train"] = f(-pp.test_return.mean()), f(-ex.opt_test.mean()), f(-ex.opt_train.mean())
    NUM["q_test_lo"] = f(min(-fl.test_return.mean(), -gl.test_return.mean()))
    NUM["q_test_hi"] = f(max(-fl.test_return.mean(), -gl.test_return.mean()))
    NUM["opt_ratio"] = f"{ex.opt_test.mean() / ex.opt_train.mean():.1f}"
    NUM["n_states"] = f"{ex.states.mean():.0f}"
    wins = sum(pp.set_index("seed").test_return[sd] > max(ex.set_index("seed").opt_test[sd],
                                                          s[(s.seed == sd) & s.method.str.startswith("Q")].test_return.max())
               for sd in pp.seed)
    NUM["ppo_wins"] = str(int(wins))


# --------------------------------------------------------------------------
# E3
# --------------------------------------------------------------------------

def _amb_pivot(df):
    df = df.assign(t=df.n * df.mean_tests).groupby(["rho", "bin", "bin_label"], as_index=False)[["t", "n"]].sum()
    df["mt"] = df.t / df.n
    return df


def e3_tables():
    ppo = _amb_pivot(pd.read_csv(R / "e3_ppo_by_ambiguity.csv"))
    ex = _amb_pivot(pd.read_csv(R / "e3_exact_by_ambiguity.csv").query("part == 'held-out'"))
    rows = []
    for b in sorted(ppo.bin.unique()):
        lab = ppo[ppo.bin == b].bin_label.iloc[0]
        row = [lab.replace(" (", " (").replace("-", "--", 1)]
        for src in (ppo, ex):
            row += [f(src[(src.bin == b) & (src.rho == r)].mt.iloc[0], 2) if not src[(src.bin == b) & (src.rho == r)].empty
                    else "--" for r in (1.0, 5.0, 20.0)]
        rows.append(row)
    TAB["e3_amb"] = table(rows, ["$|p-0.5|$", "PPO $\\rho{=}1$", "$\\rho{=}5$", "$\\rho{=}20$",
                                 "Exact $\\rho{=}1$", "$\\rho{=}5$", "$\\rho{=}20$"], "lrrrrrr",
                          "E3: mean number of tests ordered on held-out patients, grouped by how ambiguous the patient "
                          "is for a full-panel classifier (small $|p-0.5|$ = hard case). Left: Maskable PPO, breast "
                          "cancer, $\\lambda = 0.1$, 15 runs. Right: exact optimal policy of the reduced problem, 5 splits.",
                          "tab:e3amb", size="\\footnotesize")
    g = lambda src, b, r: src[(src.bin == b) & (src.rho == r)].mt.iloc[0]  # noqa: E731
    NUM["amb_hard_1"], NUM["amb_hard_20"] = f(g(ppo, 0, 1.0), 2), f(g(ppo, 0, 20.0), 2)
    NUM["amb_clear_1"], NUM["amb_clear_20"] = f(g(ppo, 4, 1.0), 2), f(g(ppo, 4, 20.0), 2)
    NUM["amb_hard_inc"] = f(g(ppo, 0, 20.0) - g(ppo, 0, 1.0), 2)
    NUM["amb_clear_inc"] = f(g(ppo, 4, 20.0) - g(ppo, 4, 1.0), 2)

    c = pd.read_csv(R / "e3_control.csv")
    ec = pd.read_csv(R / "e3_exact_control.csv")
    rows = []
    for rho in (5.0, 20.0):
        a = c[(c.rho == rho) & c.method.str.startswith("PPO")].sort_values(["seed", "fold"])
        b = c[(c.rho == rho) & (c.method == "threshold-only control")].sort_values(["seed", "fold"])
        p = pval(a.expected_return, b.expected_return)
        rows.append([f"PPO (15 runs)", f"{rho:g}", f(-a.expected_return.mean()), f(-b.expected_return.mean()),
                     f(a.mean_tests.mean(), 2), f(b.mean_tests.mean(), 2), f(a.sensitivity.mean()),
                     f(b.sensitivity.mean()), fmt_p(p)])
        NUM[f"ctrl_ppo_{int(rho)}"], NUM[f"ctrl_c_{int(rho)}"], NUM[f"ctrl_p_{int(rho)}"] = (
            f(-a.expected_return.mean()), f(-b.expected_return.mean()), fmt_p(p))
        for part in ("train", "held-out"):
            e = ec[(ec.rho == rho) & (ec.part == part)].sort_values("seed")
            rows.append([f"Exact, {part} (5 splits)", f"{rho:g}", f(-e.optimal_return.mean()),
                         f(-e.control_return.mean()), f(e.optimal_tests.mean(), 2), f(e.control_tests.mean(), 2),
                         "", "", ""])
            NUM[f"ex_{part.replace('-', '')}_{int(rho)}"] = f(-e.optimal_return.mean())
            NUM[f"exc_{part.replace('-', '')}_{int(rho)}"] = f(-e.control_return.mean())
    TAB["e3_ctrl"] = table(rows, ["Policy", "$\\rho$", "Cost", "Control cost", "Tests", "Control tests",
                                  "Sens.", "Control sens.", "$p$"], "lrrrrrrrr",
                           "E3: the policy trained (or solved) at $\\rho$ vs.\\ the threshold-only control, which keeps "
                           "the $\\rho = 1$ test paths and only re-decides the final diagnosis with the Bayes rule for "
                           "$\\rho$. Expected cost per patient at that $\\rho$ (lower is better).", "tab:e3ctrl",
                           size="\\footnotesize")


# --------------------------------------------------------------------------
# E4 and E5
# --------------------------------------------------------------------------

def e4_tables():
    a = pd.read_csv(R / "e4a_cross_site.csv")
    for lam, key in ((0.1, "e4a"), (1.0, "e4a_lam1")):
        d = a[a.lam == lam].groupby(["site", "method"], as_index=False, sort=False)[
            ["sensitivity", "specificity", "balanced_accuracy", "mean_dollars", "mean_tests"]].mean()
        rows = []
        site_names = {"hungary": "Hungary", "switzerland": "Switzerland", "va": "VA Long Beach"}
        for _, r in d.iterrows():
            rows.append([site_names[r.site], r.method.replace("tau=", "$\\tau$=").replace("B1 full panel (LR)", "B1 full panel (LR)"),
                         f(r.sensitivity), f(r.specificity), f(r.balanced_accuracy), f"\\${r.mean_dollars:.0f}",
                         f(r.mean_tests, 2)])
        TAB[key] = table(rows, ["Hospital", "Method", "Sens.", "Spec.", "Bal. acc.", "Cost", "Tests"],
                         "llrrrrr", f"E4a: trained on Cleveland, evaluated without retraining at three other "
                         f"hospitals ($\\lambda = {lam:g}$, $\\rho = 1$, 3 seeds). Baseline knobs chosen on Cleveland "
                         f"cross-validation (E1). Switzerland has only 8 healthy patients, so its specificity is coarse.",
                         f"tab:{key}", size="\\footnotesize")
    d = a[a.lam == 0.1]
    for site in ("hungary", "switzerland", "va"):
        pp = d[(d.site == site) & (d.method == "PPO")]
        lr = d[(d.site == site) & (d.method == "B1 full panel (LR)")]
        NUM[f"x_{site}_ppo_ba"], NUM[f"x_{site}_lr_ba"] = f(pp.balanced_accuracy.mean(), 2), f(lr.balanced_accuracy.mean(), 2)
        NUM[f"x_{site}_ppo_usd"], NUM[f"x_{site}_lr_usd"] = f"{pp.mean_dollars.mean():.0f}", f"{lr.mean_dollars.mean():.0f}"
    u = pd.read_csv(R / "e4a_test_usage.csv")
    uu = u[u.lam == 0.1].groupby(["site", "test"], as_index=False)[["ordered", "available"]].mean()
    tests = load_heart().test_names
    rows = []
    for site, lab in (("hungary", "Hungary"), ("switzerland", "Switzerland"), ("va", "VA Long Beach")):
        s = uu[uu.site == site].set_index("test")
        rows.append([lab] + [f"{100 * s.loc[t, 'ordered']:.0f} / {100 * s.loc[t, 'available']:.0f}" for t in tests])
    TAB["usage"] = table(rows, ["Hospital"] + [SHORT_HEART[t] for t in tests], "l" + "r" * len(tests),
                         "E4a: percentage of patients for whom PPO ($\\lambda=0.1$) ordered each procedure / "
                         "percentage for whom it was available.", "tab:usage", size="\\footnotesize")
    l1 = a[(a.lam == 1.0) & a.method.str.startswith("B4")]
    NUM["tree1_spec_lo"], NUM["tree1_spec_hi"] = f(l1.groupby("site").specificity.mean().min(), 2), f(l1.groupby("site").specificity.mean().max(), 2)

    b = pd.read_csv(R / "e4b_prevalence.csv")
    g = b.groupby("method", sort=False)[["expected_return", "sensitivity", "specificity", "ppv", "mean_tests"]].mean()
    rows = [[esc(m), f(-r.expected_return), f(r.sensitivity), f(r.specificity), f(r.ppv), f(r.mean_tests, 2)]
            for m, r in g.iterrows()]
    TAB["e4b"] = table(rows, ["Method", "Cost", "Sens.", "Spec.", "PPV", "Tests"], "lrrrrr",
                       "E4b: deployment population with 10\\% cancer instead of 37\\% (breast cancer, $\\lambda=0.1$, "
                       "$\\rho=5$, 15 runs, held-out patients re-weighted). Expected cost per patient; lower is better.",
                       "tab:e4b", size="\\footnotesize")
    nat = b[b.method.str.contains("natural prevalence")].sort_values(["seed", "fold"])
    ret = b[b.method == "PPO retrained at 10%"].sort_values(["seed", "fold"])
    NUM["prev_nat"], NUM["prev_ret"] = f(-nat.expected_return.mean()), f(-ret.expected_return.mean())
    NUM["prev_p"] = fmt_p(pval(nat.expected_return, ret.expected_return))
    NUM["prev_ppv_nat"], NUM["prev_ppv_ret"] = f(nat.ppv.mean(), 2), f(ret.ppv.mean(), 2)
    NUM["prev_tests_nat"], NUM["prev_tests_ret"] = f(nat.mean_tests.mean(), 2), f(ret.mean_tests.mean(), 2)
    lrc = b[b.method.str.contains("prior-corrected")]
    NUM["prev_lr_corr"] = f(-lrc.expected_return.mean())

    c = pd.read_csv(R / "e4c_missing_test.csv")
    base = c[c.removed == "none"].groupby("method").expected_return.mean()
    d = c[c.removed != "none"].groupby(["method", "removed"]).expected_return.mean().reset_index()
    d["extra"] = d.apply(lambda r: base[r.method] - r.expected_return, axis=1)
    piv = d.pivot(index="removed", columns="method", values="extra").loc[list(WDBC_TESTS)]
    cols = list(piv.columns)
    short = {m: ("B3" if m.startswith("B3") else "B4 (imputes)" if m.startswith("B4") else "PPO (re-routes)") for m in cols}
    b3_label = cols[0].split("(")[1].rstrip(")").replace("tau=", "$\\tau$ = ")
    rows = [[t] + [f"{piv.loc[t, m]:+.4f}" for m in cols] for t in piv.index]
    rows.append(["\\textit{mean}"] + [f"{piv[m].mean():+.4f}" for m in cols])
    rows.append(["\\textit{worst}"] + [f"{piv[m].max():+.4f}" for m in cols])
    TAB["e4c"] = table(rows, ["Test removed"] + [short[m] for m in cols], "l" + "r" * len(cols),
                       "E4c: extra expected cost per patient when one test is unavailable for every held-out patient "
                       f"(breast cancer, $\\lambda=0.1$, $\\rho=1$, 15 runs). B3: {b3_label}; "
                       f"B4: {cols[1].split('(')[1].split(',')[0]}.", "tab:e4c", size="\\footnotesize")
    for m in cols:
        k = short[m].split()[0]
        NUM[f"miss_{k}_mean"], NUM[f"miss_{k}_worst"] = f"{piv[m].mean():.3f}", f"{piv[m].max():.3f}"
        NUM[f"miss_{k}_worst_test"] = piv[m].idxmax()


def e5_tables():
    d = pd.read_csv(R / "e5_ablations.csv")
    agg = aggregate(d, ["variant"], ["expected_return", "sensitivity", "specificity", "mean_tests", "forced_rate"])
    full = d[d.variant == "PPO (full)"].sort_values(["seed", "fold"]).expected_return.values
    rows = []
    for _, r in agg.iterrows():
        other = d[d.variant == r.variant].sort_values(["seed", "fold"]).expected_return.values
        p = "" if r.variant == "PPO (full)" else fmt_p(pval(full, other))
        rows.append([esc(r.variant), ci_cell(-r.expected_return, -r.expected_return_hi, -r.expected_return_lo),
                     f(r.sensitivity), f(r.specificity), f(r.mean_tests, 2), f(r.forced_rate, 4), p])
        key = "full" if r.variant == "PPO (full)" else ("nomask" if "masking" in r.variant else "noflags")
        NUM[f"abl_{key}_cost"], NUM[f"abl_{key}_sens"] = f(-r.expected_return), f(r.sensitivity, 2)
        NUM[f"abl_{key}_p"] = p
    TAB["e5"] = table(rows, ["Variant", "Cost (95\\% CI)", "Sens.", "Spec.", "Tests", "Forced", "$p$ vs full"],
                      "lrrrrrr", "E5: ablations (breast cancer, $\\lambda = 0.1$, $\\rho = 1$, 15 runs). ``Forced'': "
                      "share of episodes cut off without a diagnosis.", "tab:e5", size="\\footnotesize")


def calibration_table():
    c = pd.read_csv(R / "calibration_ppo.csv")
    g = c.groupby("config", sort=False)[["expected_return", "sensitivity", "specificity", "mean_cost"]].mean()
    rows = [[esc(m), f(-r.expected_return), f(r.sensitivity), f(r.specificity), f(r.mean_cost)] for m, r in g.iterrows()]
    TAB["calib"] = table(rows, ["Configuration", "Cost", "Sens.", "Spec.", "Test cost"], "lrrrr",
                         "PPO calibration on a separate partition (seed 99, folds 0--2, breast cancer, $\\lambda=0.1$, "
                         "$\\rho=1$). The default (no noise, 64$\\times$64) was kept. B3 is shown with its best threshold "
                         "chosen in hindsight.", "tab:calib", size="\\footnotesize")
    NUM["calib_ppo"], NUM["calib_b3"] = f(-g.iloc[0].expected_return), f(-g.iloc[-1].expected_return)


# --------------------------------------------------------------------------
# assemble
# --------------------------------------------------------------------------

def fill(template: str) -> str:
    def rep(m):
        kind, key = m.group(1), m.group(2)
        src = NUM if kind == "NUM" else TAB
        if key not in src:
            raise KeyError(f"missing {kind}:{key}")
        return src[key]
    return re.sub(r"<<(NUM|TABLE):([A-Za-z0-9_]+)>>", rep, template)


def build_docx(tex_path: Path):
    """Convert to Word with pandoc (see docx_prep.py) and a Times New Roman reference document."""
    from docx_prep import prepare
    from style_docx import make_reference, polish

    meta = {"title": "One More Test? Reinforcement Learning for Cost-Aware Sequential Diagnosis",
            "author": "Parisa Rostami, Wichita State University",
            "date": f"Final Project Report \u00b7 Reinforcement Learning (instructor: Sourabh Bose) \u00b7 {NUM['report_date']}"}
    src = prepare(tex_path.read_text(encoding="utf-8"), tex_path.with_suffix(".aux"), meta, HERE)
    tmp = HERE / "_pandoc_input.tex"
    tmp.write_text(src, encoding="utf-8")
    ref = make_reference()
    out = HERE / f"{NAME}.docx"
    cmd = ["pandoc", tmp.name, "-f", "latex", "-t", "docx", "-o", out.name, "--reference-doc", ref.name,
           "--citeproc", "--bibliography", "refs.bib", "--resource-path", f".:{ROOT / 'figures'}",
           "--toc", "-M", "toc-title=Contents", "-M", "link-citations=true"]
    subprocess.run(cmd, cwd=HERE, check=True)
    tmp.unlink()
    for png in HERE.glob("_eq*.png"):
        png.unlink()
    polish(out)
    print(f"  saved {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-docx", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    import datetime
    NUM["report_date"] = datetime.date.today().strftime("%B %-d, %Y")
    data_tables(); hparam_table(); e1_tables(); e2_tables(); e3_tables(); e4_tables(); e5_tables()
    calibration_table()
    tex = fill((HERE / "report_template.tex").read_text(encoding="utf-8"))
    tex_path = HERE / f"{NAME}.tex"
    tex_path.write_text(tex, encoding="utf-8")
    print(f"  saved {tex_path.relative_to(ROOT)}")

    if not args.no_pdf:
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        print(f"  saved report/{NAME}.pdf")
    if not args.no_docx and shutil.which("pandoc"):
        sys.path.insert(0, str(HERE))
        build_docx(tex_path)


if __name__ == "__main__":
    main()
