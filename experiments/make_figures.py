"""Draw every figure in figures/ from the CSV files in results/.

Run after the experiments:  python -m experiments.make_figures
Each figure function is independent and is skipped if its results are missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from onemoretest import config
from onemoretest.data import load_heart, load_wdbc
from onemoretest.evaluation import aggregate
from onemoretest.plotting import INK, INK_2, RHO_RAMP, SERIES, plt, save, setup, style_of

R = config.RESULTS_DIR
BASELINES = ["B1 full panel (LR)", "B1 full panel (GBT)", "B2 static panel",
             "B3 confidence stopping", "B4 decision tree", "B5 random order"]


def _exists(*names) -> bool:
    missing = [n for n in names if not (R / n).exists()]
    if missing:
        print(f"  (skip: missing {', '.join(missing)})")
    return not missing


# --------------------------------------------------------------------------
# E1 frontiers
# --------------------------------------------------------------------------

def frontier_points(e1: pd.DataFrame, task: str, rho: float) -> pd.DataFrame:
    d = e1[(e1.task == task) & (e1.rho == rho)].copy()
    d["param"] = d["param"].fillna(-1)
    return aggregate(d, ["method", "param"], ["mean_cost", "sensitivity", "specificity",
                                              "balanced_accuracy", "mean_tests", "error_loss"])


def _draw_frontier(ax, pts: pd.DataFrame, metric: str, dollars: float | None = None):
    scale = dollars or 1.0
    for method in ["PPO"] + BASELINES:
        d = pts[pts.method == method].sort_values("mean_cost")
        if d.empty:
            continue
        color, marker = style_of(method)
        x = d["mean_cost"] * scale
        if method.startswith("B1"):
            ax.plot(x, d[metric], marker, color=color, ms=10 if marker == "*" else 7, label=method, zorder=4)
            continue
        lw, z = (2.4, 5) if method == "PPO" else (1.4, 3)
        ax.plot(x, d[metric], "-", marker=marker, color=color, lw=lw, ms=5.5, label=method, zorder=z,
                markeredgecolor="white", markeredgewidth=0.6)
        if method == "PPO":
            ax.errorbar(x, d[metric], yerr=[d[metric] - d[f"{metric}_lo"], d[f"{metric}_hi"] - d[metric]],
                        fmt="none", ecolor=color, elinewidth=1, capsize=2, zorder=5)
    ax.set_xlabel("mean test cost per patient" + (" (CAD $)" if dollars else " (full panel = 1)"))


def fig_frontier(task: str, fname: str, title: str, dollars: float | None = None):
    if not _exists("e1_runs.csv"):
        return
    e1 = pd.read_csv(R / "e1_runs.csv")
    rhos = sorted(e1[e1.task == task].rho.unique())
    fig, axes = plt.subplots(2, len(rhos), figsize=(5.2 * len(rhos), 7.2), squeeze=False)
    for j, rho in enumerate(rhos):
        pts = frontier_points(e1, task, rho)
        for i, metric in enumerate(["sensitivity", "specificity"]):
            ax = axes[i, j]
            _draw_frontier(ax, pts, metric, dollars)
            ax.set_ylabel(metric)
            ax.set_title(f"{metric.capitalize()} vs cost, missed disease costs {rho:g}x a false alarm")
            # zoom on the informative range; "never test" points (e.g. sensitivity 0) fall off-scale
            informative = pts.loc[pts[metric] >= 0.5, metric]
            ax.set_ylim(max(0.5, informative.min() - 0.02), 1.005)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, y=1.0, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    save(fig, fname)


def fig_cost_schemes():
    if not _exists("e1_runs.csv"):
        return
    e1 = pd.read_csv(R / "e1_runs.csv")
    schemes = [("breast_cancer", "uniform"), ("breast_cancer:effort", "effort"), ("breast_cancer:random", "random")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (task, label) in zip(axes, schemes):
        d = e1[(e1.task == task) & (e1.rho == 1.0) & (e1.seed == 0)]
        pts = aggregate(d.assign(param=d.param.fillna(-1)), ["method", "param"],
                        ["mean_cost", "sensitivity", "specificity", "balanced_accuracy"])
        _draw_frontier(ax, pts[pts.method.isin(["PPO", "B3 confidence stopping", "B2 static panel",
                                                 "B1 full panel (LR)"])], "balanced_accuracy")
        ax.set_title(f"cost scheme: {label}")
        ax.set_ylim(0.8, 1.0)
    axes[0].set_ylabel("balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Breast cancer: conclusions under three simulated cost schemes (seed 0, 5 folds)", y=1.02)
    fig.tight_layout()
    save(fig, "fig3_cost_schemes")


# --------------------------------------------------------------------------
# E1 - what the agent actually does
# --------------------------------------------------------------------------

def fig_test_paths():
    if not _exists("e1_ppo_records.csv.gz"):
        return
    rec = pd.read_csv(R / "e1_ppo_records.csv.gz", dtype={"path": str})
    names = load_wdbc().test_names
    bc = rec[(rec.task == "breast_cancer") & (rec.rho == 1.0)]
    if bc.empty:
        print("  (skip: no breast-cancer PPO records)")
        return
    lam = min(bc.lam.unique(), key=lambda v: abs(v - config.DEFAULT_LAMBDA))   # 0.1, or nearest in quick mode
    d = bc[bc.lam == lam].copy()
    d["path"] = d["path"].fillna("")

    def label(row):
        steps = [names[int(k)] for k in row.path.split("-") if k != ""]
        return " > ".join(steps + ["malignant" if row.pred == 1 else "benign"])
    d["label"] = d.apply(label, axis=1)
    top = d["label"].value_counts(normalize=True).head(10)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    ax.barh(range(len(top)), 100 * top.values, color=SERIES[0], height=0.62)
    ax.set_yticks(range(len(top)), top.index, fontsize=8.5)
    ax.set_xlabel("% of held-out patients")
    ax.set_title(f"Most common test sequences (PPO, lambda = {lam:g}, rho = 1)")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(top.values):
        ax.text(100 * v + 0.3, i, f"{100 * v:.1f}%", va="center", fontsize=8, color=INK_2)

    ax = axes[1]
    counts = d["n_tests"].value_counts(normalize=True).sort_index()
    ax.bar(counts.index, 100 * counts.values, color=SERIES[0], width=0.65)
    ax.set_xlabel("tests ordered")
    ax.set_ylabel("% of patients")
    ax.set_title("Tests per patient")
    ax.set_xticks(range(0, int(counts.index.max()) + 1))
    fig.tight_layout()
    save(fig, "fig4_test_paths")


# --------------------------------------------------------------------------
# E2 - learned vs exact
# --------------------------------------------------------------------------

def fig_exact_vs_learned():
    if not _exists("e2_curves.csv", "e2_summary.csv"):
        return
    cur = pd.read_csv(R / "e2_curves.csv")
    summ = pd.read_csv(R / "e2_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.4, 1]})
    methods = list(cur.method.unique())

    def per_checkpoint(d, value):
        """Average over seeds at each checkpoint (Q-learning: episode count; PPO: timesteps)."""
        key = "episodes" if d["episodes"].notna().all() else "steps"
        g = d.groupby(key).agg(x=("steps", "mean"), mean=(value, "mean"), lo=(value, "min"), hi=(value, "max"))
        return g.sort_values("x")

    ax = axes[0]
    for c, m in zip(SERIES, methods):
        d = cur[cur.method == m].assign(gap=lambda x: x["pct_gap"].clip(lower=0.1))   # log axis: 0.1% = at the optimum
        g = per_checkpoint(d, "gap")
        ax.plot(g.x, g["mean"], color=c, label=m)
        ax.fill_between(g.x, g.lo, g.hi, color=c, alpha=0.15, lw=0)
    for thr in (5, 2):
        ax.axhline(thr, color=INK_2, lw=0.8, ls=":")
        ax.text(cur.steps.max() * 1.1, thr, f"{thr}%", color=INK_2, fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("% above optimal expected cost (training MDP)")
    ax.set_title("Optimisation: distance to the exact optimum")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    for c, m in zip(SERIES, methods):
        d = summ[summ.method == m]
        ax.scatter(np.full(len(d), methods.index(m)), -d["test_return"], color=c, s=28, zorder=3)
        ax.plot([methods.index(m) - 0.25, methods.index(m) + 0.25], [-d["test_return"].mean()] * 2, color=c, lw=2.5)
    opt = summ.drop_duplicates("seed")
    ax.scatter(np.full(len(opt), len(methods)), -opt["opt_test"], color=INK, s=28, marker="D", zorder=3)
    ax.plot([len(methods) - 0.25, len(methods) + 0.25], [-opt["opt_test"].mean()] * 2, color=INK, lw=2.5)
    ax.set_xticks(range(len(methods) + 1), [m.replace(" (", "\n(") for m in methods] + ["exact optimal\npolicy"], fontsize=8)
    ax.set_ylabel("expected cost per held-out patient (lower is better)")
    ax.set_title("Generalisation: cost on held-out patients (5 splits)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig5_exact_vs_learned")


# --------------------------------------------------------------------------
# E3 - adaptive caution
# --------------------------------------------------------------------------

def fig_adaptive_caution():
    if not _exists("e3_ppo_by_ambiguity.csv", "e3_exact_by_ambiguity.csv", "e3_control.csv"):
        return
    ppo = pd.read_csv(R / "e3_ppo_by_ambiguity.csv")
    exact = pd.read_csv(R / "e3_exact_by_ambiguity.csv")
    ctrl = pd.read_csv(R / "e3_control.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1))
    for ax, d, title in ((axes[0], ppo, "Maskable PPO (breast cancer, 10 tests)"),
                         (axes[1], exact[exact.part == "held-out"], "Exact optimal policy (reduced, 5 tests)")):
        # weight each run's bin mean by its patient count
        d = d.assign(w=d["n"] * d["mean_tests"])
        g = d.groupby(["rho", "bin", "bin_label"], as_index=False)[["w", "n"]].sum()
        g["mean_tests"] = g["w"] / g["n"]
        width = 0.26
        for j, rho in enumerate(sorted(g.rho.unique())):
            gg = g[g.rho == rho].sort_values("bin")
            ax.bar(gg["bin"] + (j - 1) * width, gg["mean_tests"], width=width * 0.92,
                   color=RHO_RAMP[rho], label=f"missed disease costs {rho:g}x")
        labels = g.drop_duplicates("bin").sort_values("bin")["bin_label"]
        ax.set_xticks(range(len(labels)), [lab.replace(" (", "\n(") for lab in labels], fontsize=8)
        ax.set_xlabel("patient ambiguity  |p - 0.5|  (full-panel classifier)")
        ax.set_ylabel("mean tests ordered")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, g["mean_tests"].max() * 1.25)
        ax.legend(loc="upper center", ncol=3, fontsize=7.5)

    ax = axes[2]
    rhos = [r for r in sorted(ctrl.rho.unique()) if r > 1]
    xs = np.arange(len(rhos))
    for j, (method, color) in enumerate((("PPO trained at", RHO_RAMP[5.0]), ("threshold-only control", INK_2))):
        vals, los, his = [], [], []
        for rho in rhos:
            d = ctrl[(ctrl.rho == rho) & ctrl.method.str.startswith(method)]
            agg = aggregate(d.assign(k=1), ["k"], ["expected_return"]).iloc[0]
            vals.append(-agg["expected_return"])
            los.append(-agg["expected_return_hi"])
            his.append(-agg["expected_return_lo"])
        vals, los, his = map(np.array, (vals, los, his))
        label = "PPO trained at this rho" if j == 0 else "rho = 1 test paths + re-tuned threshold"
        ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.34, color=color, label=label,
               yerr=[vals - los, his - vals], capsize=3, ecolor=INK)
    ax.set_xticks(xs, [f"rho = {r:g}" for r in rhos])
    ax.set_ylabel("expected cost per patient at that rho (lower is better)")
    ax.set_title("More evidence vs. only moving the threshold")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig6_adaptive_caution")


# --------------------------------------------------------------------------
# E4 - robustness
# --------------------------------------------------------------------------

def fig_cross_site():
    if not _exists("e4a_cross_site.csv", "e4a_test_usage.csv"):
        return
    d = pd.read_csv(R / "e4a_cross_site.csv")
    use = pd.read_csv(R / "e4a_test_usage.csv")
    lam = config.DEFAULT_LAMBDA
    d = d[d.lam == lam]
    sites = ["hungary", "switzerland", "va"]
    methods = list(d.method.unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, metric in zip(axes[:2], ["sensitivity", "specificity"]):
        width = 0.8 / len(methods)
        for j, m in enumerate(methods):
            color, _ = style_of(m)
            vals = [d[(d.site == s) & (d.method == m)][metric].mean() for s in sites]
            ax.bar(np.arange(3) + (j - (len(methods) - 1) / 2) * width, vals, width=width * 0.9, color=color, label=m)
        ax.set_xticks(range(3), ["Hungary", "Switzerland", "VA Long Beach"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric.capitalize()} at unseen hospitals (trained on Cleveland)")
        ax.grid(axis="x", visible=False)
    axes[1].text(1, 0.66, "only 8 healthy patients", ha="center", va="bottom", fontsize=7.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.36, -0.06), fontsize=8)

    ax = axes[2]
    u = use[use.lam == lam].groupby(["site", "test"], as_index=False)[["ordered", "available"]].mean()
    tests = load_heart().test_names
    width = 0.26
    for j, s in enumerate(sites):
        uu = u[u.site == s].set_index("test").loc[tests]
        ax.bar(np.arange(len(tests)) + (j - 1) * width, 100 * uu["ordered"], width=width * 0.92,
               color=SERIES[j], label=f"{s.capitalize() if s != 'va' else 'VA'}: ordered")
        ax.scatter(np.arange(len(tests)) + (j - 1) * width, 100 * uu["available"], marker="_", s=120,
                   color=INK, zorder=4, label="available" if j == 0 else None)
    ax.set_xticks(range(len(tests)), [t.replace(" ", "\n") for t in tests], fontsize=8.5)
    ax.set_ylabel("% of patients")
    ax.set_title("What PPO orders at each hospital (bar) vs what exists (tick)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig7_cross_site")


def fig_prevalence_and_missing():
    if not _exists("e4b_prevalence.csv", "e4c_missing_test.csv"):
        return
    prev = pd.read_csv(R / "e4b_prevalence.csv")
    miss = pd.read_csv(R / "e4c_missing_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})

    ax = axes[0]
    methods = list(prev.method.unique())
    colors = {"PPO trained": "#2a78d6", "PPO retrained": "#104281",
              "B1 LR, natural": INK_2, "B1 LR, prior": "#a3a29c"}
    metrics = ["sensitivity", "specificity", "ppv"]
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        color = next(c for key, c in colors.items() if m.startswith(key))
        vals = [prev[prev.method == m][k].mean() for k in metrics]
        ax.bar(np.arange(3) + (j - (len(methods) - 1) / 2) * width, vals, width=width * 0.9,
               color=color, label=f"{m}  (expected cost {-prev[prev.method == m]['expected_return'].mean():.3f})")
    ax.set_xticks(range(3), ["sensitivity", "specificity", "PPV"])
    ax.set_ylim(0, 1.08)
    ax.set_title("Deployed where only 10% have cancer (rho = 5)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=7.5)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    base = miss[miss.removed == "none"].groupby("method")["expected_return"].mean()
    d = miss[miss.removed != "none"].groupby(["method", "removed"], as_index=False)["expected_return"].mean()
    d["extra_cost"] = d.apply(lambda r: base[r.method] - r.expected_return, axis=1)
    tests = list(load_wdbc().test_names)
    methods = list(d.method.unique())
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        color, _ = style_of(m)
        dd = d[d.method == m].set_index("removed").loc[tests]
        ax.bar(np.arange(len(tests)) + (j - (len(methods) - 1) / 2) * width, dd["extra_cost"],
               width=width * 0.9, color=color, label=m)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(tests)), [t.replace(" ", "\n") for t in tests], fontsize=8)
    ax.set_ylabel("extra expected cost per patient")
    ax.set_title("When one test becomes unavailable (breast cancer, lambda = 0.1, rho = 1)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig8_prevalence_and_missing_test")


def fig_ablations():
    if not _exists("e5_ablations.csv"):
        return
    d = pd.read_csv(R / "e5_ablations.csv")
    agg = aggregate(d, ["variant"], ["expected_return", "mean_tests"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    y = np.arange(len(agg))
    cost = -agg["expected_return"]
    ax.barh(y, cost, color=SERIES[0], height=0.55,
            xerr=[cost - (-agg["expected_return_hi"]), (-agg["expected_return_lo"]) - cost], ecolor=INK, capsize=3)
    ax.set_yticks(y, agg["variant"])
    ax.invert_yaxis()
    ax.set_xlabel("expected cost per held-out patient (lower is better)")
    ax.set_title("Ablations (breast cancer, lambda = 0.1, rho = 1, 15 runs)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig9_ablations")



# --------------------------------------------------------------------------
# Core (revised after advisor feedback): patient-level figures
# --------------------------------------------------------------------------

B3V, B4V = "B3 (tau chosen on validation)", "B4 (depth chosen on validation)"


def fig_core_frontier():
    """Held-out frontier, breast cancer: PPO and validation-chosen B3 with patient-level CIs."""
    if not _exists("core_operating_points.csv", "e1_runs.csv"):
        return
    ops = pd.read_csv(R / "core_operating_points.csv")
    e1 = pd.read_csv(R / "e1_runs.csv")
    rhos = sorted(ops.rho.unique())
    fig, axes = plt.subplots(2, len(rhos), figsize=(5.4 * len(rhos), 7.4), squeeze=False)
    for j, rho in enumerate(rhos):
        lines = frontier_points(e1, "breast_cancer", rho)
        for i, metric in enumerate(["sensitivity", "specificity"]):
            ax = axes[i, j]
            # descriptive knob sweeps of the simple baselines (thin lines, means over runs)
            for method in ["B3 confidence stopping", "B2 static panel", "B5 random order"]:
                d = lines[lines.method == method].sort_values("mean_cost")
                color, marker = style_of(method)
                ax.plot(d["mean_cost"], d[metric], "-", color=color, lw=1.0, alpha=0.55, marker=marker, ms=3.5,
                        label=f"{method} (knob sweep, held-out)")
            for method, filled in (("PPO", True), (B3V, False), (B4V, False)):
                d = ops[(ops.rho == rho) & (ops.method == method) & (ops[metric] >= 0.3)].sort_values("mean_cost")
                color, marker = style_of(method)
                lab = {"PPO": "PPO (one agent per lambda)", B3V: "B3, tau chosen on validation",
                       B4V: "B4, depth chosen on validation"}[method]
                ax.errorbar(d["mean_cost"], d[metric], yerr=[d[metric] - d[f"{metric}_lo"], d[f"{metric}_hi"] - d[metric]],
                            xerr=[d["mean_cost"] - d["mean_cost_lo"], d["mean_cost_hi"] - d["mean_cost"]],
                            fmt=marker + ("-" if method == "PPO" else ""), color=color, lw=2.0 if method == "PPO" else 1.0,
                            ms=6, mfc=color if filled else "white", mec=color, elinewidth=0.9, capsize=2,
                            label=lab, zorder=5)
            b1 = ops[(ops.rho == rho) & (ops.method == "B1 full panel (LR)")].iloc[0]
            ax.errorbar([1.0], [b1[metric]], yerr=[[b1[metric] - b1[f"{metric}_lo"]], [b1[f"{metric}_hi"] - b1[metric]]],
                        fmt="*", color=INK_2, ms=11, capsize=2, label="B1 full panel (LR)", zorder=6)
            ax.set_xscale("log")
            ax.set_xlim(0.08, 1.15)
            ax.set_xticks([0.1, 0.2, 0.3, 0.5, 1.0], ["0.1", "0.2", "0.3", "0.5", "1"])
            ax.set_xlabel("mean test cost per patient (full panel = 1, log scale)")
            ax.set_ylabel(metric)
            ax.set_ylim(0.84 if metric == "sensitivity" else 0.86, 1.005)
            ax.set_title(f"{metric.capitalize()}, missed disease costs {rho:g}x a false alarm")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), fontsize=8)
    fig.suptitle("Breast cancer, held-out patients (569 patients x 3 seeds). Bars: 95% patient-bootstrap intervals",
                 y=1.0, fontsize=11.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    save(fig, "core_frontier")


def fig_core_paired():
    """Forest plot: PPO minus B3 with tau chosen on validation, per lambda and rho (paired, per patient)."""
    if not _exists("core_paired.csv"):
        return
    p = pd.read_csv(R / "core_paired.csv")
    p = p[(p.a == "PPO") & (p.b == B3V) & (p.lam < 3)]     # lambda = 3: PPO never tests at rho = 1 (degenerate)
    metrics = [("d_cost", "test cost (< 0: PPO cheaper)"), ("d_sensitivity", "sensitivity"),
               ("d_specificity", "specificity"), ("d_return", "expected return (> 0: PPO better)")]
    lams = sorted(p.lam.unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(14.5, 3.6), sharey=True)
    for j, (col, title) in enumerate(metrics):
        ax = axes[j]
        for k, rho in enumerate(sorted(p.rho.unique())):
            d = p[p.rho == rho].set_index("lam").loc[lams]
            y = np.arange(len(lams)) + (k - 0.5) * 0.3
            ax.errorbar(d[col], y, xerr=[d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]], fmt="o",
                        color=RHO_RAMP[rho], ms=5, capsize=2, elinewidth=1.1,
                        label=f"missed disease costs {rho:g}x a false alarm")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(lams)), [f"lambda = {v:g}" for v in lams])
        ax.set_title(f"PPO minus B3: {title}", fontsize=9.5)
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("PPO versus confidence stopping with its threshold chosen on validation: paired differences on "
                 "held-out patients (95% patient-bootstrap intervals)", y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "core_paired")


def fig_core_matched():
    """Cost of the cheapest operating point reaching each sensitivity target (specificity >= 0.95)."""
    if not _exists("core_matched_sensitivity.csv"):
        return
    m = pd.read_csv(R / "core_matched_sensitivity.csv")
    fams = ["PPO", "B3 confidence stopping", "B5 random order", "B2 static panel", "B4 decision tree", "B1 full panel (LR)"]
    targets = list(m.target.unique())
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    width = 0.8 / len(fams)
    for j, fam in enumerate(fams):
        color, _ = style_of(fam)
        ax.bar([np.nan], [np.nan], color=color, label=fam)          # legend entry even if never feasible
        for i, t in enumerate(targets):
            r = m[(m.target == t) & (m.family == fam)].iloc[0]
            x = i + (j - (len(fams) - 1) / 2) * width
            if not r.feasible:
                ax.text(x, 0.03, "x", ha="center", va="bottom", color=color, fontsize=11, fontweight="bold")
                continue
            ax.bar(x, r.cost, width=width * 0.9, color=color)
            ax.errorbar(x, r.cost, yerr=[[r.cost - r.cost_lo], [r.cost_hi - r.cost]], color=INK, capsize=2, lw=0.9)
    labels = [("sens. >= full panel\n(%.3f)" % m[m.target == t].target_value.iloc[0]) if t.startswith("full")
              else f"sens. >= {t}" for t in targets]
    ax.set_xticks(range(len(targets)), labels)
    ax.set_ylabel("mean test cost per patient (full panel = 1)")
    ax.set_title("Cheapest held-out operating point reaching a sensitivity target with specificity >= 0.95"
                 "\n(x = no operating point qualifies; bars re-select the point in every bootstrap replicate)",
                 fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=6, fontsize=8)
    fig.tight_layout()
    save(fig, "core_matched_sensitivity")


def fig_core_failed():
    """Patients PPO (lambda = 0.1, rho = 1) gets wrong in >= 2 of 3 seeds, and tests per patient."""
    if not _exists("core_failed_cases.csv", "core_test_counts.csv"):
        return
    fc = pd.read_csv(R / "core_failed_cases.csv")
    fc = fc[fc.rho == 1.0]
    tc = pd.read_csv(R / "core_test_counts.csv")
    tc = tc[tc.rho == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for err, color, marker in (("missed disease (FN)", "#c0392b", "o"), ("false alarm (FP)", "#2a78d6", "s")):
        for also, fill in ((True, color), (False, "white")):
            d = fc[(fc.error == err) & (fc.full_panel_also_wrong == also)]
            ax.scatter(d.full_panel_lr_p, d.mean_tests, s=46, marker=marker, facecolor=fill, edgecolor=color,
                       linewidth=1.3, label=f"{err}, full panel {'also wrong' if also else 'right'}", zorder=3)
    ax.axvline(0.5, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("full-panel logistic regression P(malignant), out of fold")
    ax.set_ylabel("tests PPO ordered (mean over seeds)")
    ax.set_title(f"PPO failures at lambda = 0.1, rho = 1 ({len(fc)} patients wrong in >= 2 of 3 seeds)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    methods = [("PPO", SERIES[0]), (B3V, "#eb6834")]
    for j, (mname, color) in enumerate(methods):
        d = tc[tc.method == mname]
        ax.bar(d.n_tests + (j - 0.5) * 0.38, 100 * d.share, width=0.36, color=color,
               label="PPO" if mname == "PPO" else "B3, tau chosen on validation")
    ax.set_xlabel("tests ordered")
    ax.set_ylabel("% of patient episodes")
    ax.set_title("Tests per patient (lambda = 0.1, rho = 1)")
    ax.set_xticks(range(0, 11))
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "core_failed_cases")


def fig_core_caution():
    """Extra tests at higher rho, by ambiguity quintile, and PPO vs. the threshold-only control."""
    if not _exists("e3_patient_level.csv", "e3_patient_control.csv"):
        return
    lev = pd.read_csv(R / "e3_patient_level.csv")
    ctl = pd.read_csv(R / "e3_patient_control.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1))
    for ax, src, title in ((axes[0], "PPO", "Maskable PPO (10 tests)"),
                           (axes[1], "Exact", "Exact optimum, reduced problem (5 tests)")):
        d = lev[lev.source.str.startswith(src)]
        for j, (_, r) in enumerate(d.iterrows()):
            rho = float(r.comparison.split("=")[1].split()[0])
            v = np.array([r[f"q{k}_delta"] for k in range(1, 6)])
            lo = np.array([r[f"q{k}_lo"] for k in range(1, 6)])
            hi = np.array([r[f"q{k}_hi"] for k in range(1, 6)])
            ax.bar(np.arange(5) + (j - 0.5) * 0.38, v, width=0.36, color=RHO_RAMP[rho],
                   yerr=[v - lo, hi - v], capsize=2, ecolor=INK, label=f"rho = {rho:g} minus rho = 1")
        ax.set_xticks(range(5), ["most\nambiguous", "2nd", "3rd", "4th", "clearest\nfifth"])
        ax.set_xlabel("ambiguity quintile (|logit p| of full-panel model)")
        ax.set_ylabel("extra tests per patient")
        ax.set_title(title)
        ax.axhline(0, color=INK, lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8)
    ax = axes[2]
    for j, (src, color) in enumerate((("PPO", SERIES[0]), ("Exact optimum", INK_2))):
        d = ctl[(ctl.source == src) & (ctl.rho > 1)]
        x = np.arange(len(d)) + (j - 0.5) * 0.38
        dc, lo, hi = -d.d_return, -d.d_return_hi, -d.d_return_lo        # expected cost = -return
        ax.bar(x, dc, width=0.36, color=color, yerr=[dc - lo, hi - dc], capsize=3, ecolor=INK,
               label="PPO trained at rho" if src == "PPO" else "exact optimum at rho")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(2), ["rho = 5", "rho = 20"])
    ax.set_ylabel("expected cost minus threshold-only control\n(< 0: the extra evidence paid off)")
    ax.set_title("Held-out payoff of gathering more evidence")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "core_caution")


def main():
    setup()
    fig_core_frontier()
    fig_core_paired()
    fig_core_matched()
    fig_core_failed()
    fig_core_caution()
    fig_frontier("breast_cancer", "fig1_frontier_breast_cancer",
                 "Breast cancer (10 tests, simulated uniform costs): held-out patients, 5 folds x 3 seeds")
    heart_dollars = float(load_heart().dollar_costs.sum()) if (config.HEART_ZIP.exists()) else None
    fig_frontier("heart:cleveland", "fig2_frontier_heart",
                 "Heart disease, Cleveland (5 procedures, real Turney costs): held-out patients, 5 folds x 3 seeds",
                 dollars=heart_dollars)
    fig_cost_schemes()
    fig_test_paths()
    fig_exact_vs_learned()
    fig_adaptive_caution()
    fig_cross_site()
    fig_prevalence_and_missing()
    fig_ablations()


if __name__ == "__main__":
    main()
