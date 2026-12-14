"""Turn the result tables into results/SUMMARY.md: the numbers behind every claim.

It also checks the three success criteria fixed in the proposal:
  S1  breast cancer: for some lambda the agent matches full-panel sensitivity
      within 1 percentage point at <= 50% of the full-panel cost, and no
      confidence-stopping (B3) operating point dominates it
  S2  reduced problem: Q-learning within 2% of the optimal expected cost on
      at least 4 of 5 seeds
  S3  RQ3 and RQ4 get a clear, statistically supported answer (reported below)

Run after all experiments:  python -m experiments.summarize
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from onemoretest import config
from onemoretest.evaluation import aggregate

R = config.RESULTS_DIR
OUT: list[str] = []


def w(line: str = "") -> None:
    OUT.append(line)


def table(df: pd.DataFrame, floatfmt: int = 3) -> None:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    w("| " + " | ".join(map(str, df.columns)) + " |")
    w("|" + "---|" * len(df.columns))
    for _, row in df.iterrows():
        w("| " + " | ".join(map(str, row.values)) + " |")
    w()


def ci(mean, lo, hi, digits=3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def pval(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


# --------------------------------------------------------------------------

def e1():
    e1 = pd.read_csv(R / "e1_runs.csv")
    w("## E1 - Cost vs. accuracy (RQ1)")
    w()
    for task in ["breast_cancer", "heart:cleveland"]:
        for rho in config.RHOS_FRONTIER:
            d = e1[(e1.task == task) & (e1.rho == rho)]
            if d.empty:
                continue
            w(f"### {task}, rho = {rho:g}")
            w()
            full = aggregate(d[d.method == "B1 full panel (LR)"].assign(k=1), ["k"],
                             ["sensitivity", "specificity", "mean_cost"]).iloc[0]
            ppo = aggregate(d[d.method == "PPO"], ["lam"], ["mean_cost", "mean_tests", "sensitivity",
                                                            "specificity", "balanced_accuracy", "expected_return"])
            rows = []
            b3 = d[d.method == "B3 confidence stopping"]
            b3_mean = b3.groupby("param")[["mean_cost", "sensitivity", "specificity"]].mean()
            for _, r in ppo.iterrows():
                lam = r["lam"]
                # B3 with its best threshold for this lambda, chosen in hindsight (favours B3)
                b3r = b3.assign(ret=-(b3.error_loss + lam * b3.mean_cost))
                tau = b3r.groupby("param")["ret"].mean().idxmax()
                ppo_runs = d[(d.method == "PPO") & (d.lam == lam)].sort_values(["seed", "fold"])
                b3_runs = b3r[b3r.param == tau].sort_values(["seed", "fold"])
                dominated = ((b3_mean.mean_cost <= r.mean_cost) & (b3_mean.sensitivity >= r.sensitivity)
                             & (b3_mean.specificity >= r.specificity)).any()
                rows.append({"lambda": lam, "tests": r.mean_tests, "cost": r.mean_cost,
                             "sensitivity": ci(r.sensitivity, r.sensitivity_lo, r.sensitivity_hi),
                             "specificity": ci(r.specificity, r.specificity_lo, r.specificity_hi),
                             "PPO return": r.expected_return,
                             "B3 best-tau return": b3_runs.ret.mean(),
                             "p (Wilcoxon)": pval(ppo_runs.expected_return.values, b3_runs.ret.values),
                             "dominated by a B3 point": "yes" if dominated else "no"})
            w(f"Full panel (LR): sensitivity {full.sensitivity:.3f}, specificity {full.specificity:.3f}, cost 1.000.")
            w()
            table(pd.DataFrame(rows))
            pp = d[d.method == "PPO"]
            w(f"PPO early-stopping check: validation return of the chosen checkpoint {pp.val_best.mean():.3f} "
              f"vs held-out return {pp.expected_return.mean():.3f} (mean over all lambdas and runs); "
              f"the gap measures how optimistic checkpoint selection on ~{int(0.2 * 0.8 * (569 if task == 'breast_cancer' else 303))} "
              f"validation patients is.")
            w()
            if task == "breast_cancer":
                ok = [x for x in rows if float(x["sensitivity"].split()[0]) >= full.sensitivity - 0.01
                      and x["cost"] <= 0.5 and x["dominated by a B3 point"] == "no"]
                verdict = "PASS" if ok else "FAIL"
                detail = (f"lambda = {ok[0]['lambda']:g}: sensitivity {ok[0]['sensitivity'].split()[0]} vs "
                          f"{full.sensitivity:.3f} at cost {ok[0]['cost']:.3f}") if ok else "no lambda qualifies"
                w(f"**S1 (rho = {rho:g}): {verdict}** - {detail}.")
                w()
    # cost schemes
    w("### Cost-scheme check (breast cancer, rho = 1, seed 0)")
    w()
    rows = []
    for task in ["breast_cancer", "breast_cancer:effort", "breast_cancer:random"]:
        d = e1[(e1.task == task) & (e1.rho == 1.0) & (e1.seed == 0)]
        for lam in (0.1, 0.3):
            p = d[(d.method == "PPO") & (d.lam == lam)]
            b3 = d[d.method == "B3 confidence stopping"].assign(ret=lambda x: -(x.error_loss + lam * x.mean_cost))
            best = b3.groupby("param")["ret"].mean().max()
            rows.append({"scheme": task.split(":")[-1] if ":" in task else "uniform", "lambda": lam,
                         "PPO cost": p.mean_cost.mean(), "PPO balanced acc": p.balanced_accuracy.mean(),
                         "PPO return": p.expected_return.mean(), "B3 best-tau return": best})
    table(pd.DataFrame(rows))


def e2():
    s = pd.read_csv(R / "e2_summary.csv")
    w("## E2 - Learned vs. exact optimum (RQ2)")
    w()
    rows = []
    for m, g in s.groupby("method", sort=False):
        rows.append({"method": m, "% above optimal cost (train, mean)": g.pct_above_opt_cost_train.mean(),
                     "min": g.pct_above_opt_cost_train.min(), "max": g.pct_above_opt_cost_train.max(),
                     "seeds within 2%": f"{int((g.pct_above_opt_cost_train <= 2).sum())} / {len(g)}",
                     "median episodes to 5%": g.get("episodes_to_5pct", pd.Series(dtype=float)).median(),
                     "median episodes to 2%": g.get("episodes_to_2pct", pd.Series(dtype=float)).median(),
                     "held-out cost": -g.test_return.mean()})
    ex = s.drop_duplicates("seed")
    rows.append({"method": "exact optimal policy", "% above optimal cost (train, mean)": 0.0, "min": 0.0, "max": 0.0,
                 "seeds within 2%": f"{len(ex)} / {len(ex)}", "held-out cost": -ex.opt_test.mean()})
    table(pd.DataFrame(rows))
    w(f"Exact optimum: {ex.states.mean():.0f} reachable states on average; optimal expected cost "
      f"{-ex.opt_train.mean():.4f} on training patients vs {-ex.opt_test.mean():.4f} on held-out patients "
      f"(generalisation gap {(-ex.opt_test + ex.opt_train).mean():.4f}).")
    w()
    q = s[s.method.str.startswith("Q")]
    best = q.groupby("method").apply(lambda g: (g.pct_above_opt_cost_train <= 2).sum()).max()
    w(f"**S2: {'PASS' if best >= 4 else 'FAIL'}** - best Q-learning schedule is within 2% on {best} of 5 seeds.")
    w()


def e3():
    w("## E3 - Adaptive caution (RQ3)")
    w()
    amb = pd.read_csv(R / "e3_ppo_by_ambiguity.csv")
    amb = amb.assign(t=amb.n * amb.mean_tests).groupby(["rho", "bin_label"], as_index=False)[["t", "n"]].sum()
    amb["mean tests"] = amb.t / amb.n
    piv = amb.pivot(index="bin_label", columns="rho", values="mean tests")
    piv.columns = [f"rho = {c:g}" for c in piv.columns]
    w("Mean tests ordered by PPO, by patient ambiguity (held-out):")
    w()
    table(piv.reset_index().rename(columns={"bin_label": "|p - 0.5|"}), 2)

    c = pd.read_csv(R / "e3_control.csv")
    rows = []
    for rho in sorted(c.rho.unique()):
        a = c[(c.rho == rho) & c.method.str.startswith("PPO")].sort_values(["seed", "fold"])
        b = c[(c.rho == rho) & (c.method == "threshold-only control")].sort_values(["seed", "fold"])
        rows.append({"rho": rho, "PPO(rho) cost": -a.expected_return.mean(), "control cost": -b.expected_return.mean(),
                     "PPO tests": a.mean_tests.mean(), "control tests": b.mean_tests.mean(),
                     "PPO sensitivity": a.sensitivity.mean(), "control sensitivity": b.sensitivity.mean(),
                     "p (Wilcoxon)": pval(a.expected_return.values, b.expected_return.values)})
    w("PPO trained at rho vs. the threshold-only control (rho = 1 test paths, decision re-tuned for rho):")
    w()
    table(pd.DataFrame(rows))

    ex = pd.read_csv(R / "e3_exact_by_ambiguity.csv")
    ex = ex[ex.part == "held-out"].assign(t=lambda x: x.n * x.mean_tests).groupby(
        ["rho", "bin_label"], as_index=False)[["t", "n"]].sum()
    ex["mean tests"] = ex.t / ex.n
    piv = ex.pivot(index="bin_label", columns="rho", values="mean tests")
    piv.columns = [f"rho = {c:g}" for c in piv.columns]
    w("Exact optimal policy (reduced problem), mean tests by ambiguity (held-out):")
    w()
    table(piv.reset_index().rename(columns={"bin_label": "|p - 0.5|"}), 2)
    ec = pd.read_csv(R / "e3_exact_control.csv")
    g = ec.groupby(["part", "rho"], as_index=False)[["optimal_return", "control_return",
                                                      "optimal_tests", "control_tests"]].mean()
    g["optimal cost"], g["control cost"] = -g.optimal_return, -g.control_return
    table(g[["part", "rho", "optimal cost", "control cost", "optimal_tests", "control_tests"]])


def e4():
    w("## E4 - Robustness (RQ4)")
    w()
    a = pd.read_csv(R / "e4a_cross_site.csv")
    w("### (a) Trained on Cleveland, tested at other hospitals")
    w()
    g = a.groupby(["lam", "site", "method"], as_index=False)[
        ["sensitivity", "specificity", "balanced_accuracy", "mean_dollars", "mean_tests", "n"]].mean()
    table(g, 3)
    e1 = pd.read_csv(R / "e1_runs.csv")
    ref = e1[(e1.task == "heart:cleveland") & (e1.method == "PPO") & (e1.rho == 1.0)].groupby("lam")[
        ["sensitivity", "specificity", "balanced_accuracy", "mean_tests"]].mean()
    w("In-hospital reference (Cleveland cross-validation, PPO, rho = 1):")
    w()
    table(ref.reset_index())
    u = pd.read_csv(R / "e4a_test_usage.csv")
    table(u.groupby(["lam", "site", "test"], as_index=False)[["ordered", "available"]].mean())

    b = pd.read_csv(R / "e4b_prevalence.csv")
    w("### (b) Deployment prevalence 10% (breast cancer, rho = 5, lambda = 0.1)")
    w()
    agg = b.groupby("method", as_index=False, sort=False)[["expected_return", "sensitivity", "specificity",
                                                            "ppv", "mean_tests"]].mean()
    agg["expected cost"] = -agg.pop("expected_return")
    table(agg)
    nat = b[b.method.str.contains("natural prevalence")].sort_values(["seed", "fold"]).expected_return.values
    ret = b[b.method == "PPO retrained at 10%"].sort_values(["seed", "fold"]).expected_return.values
    w(f"Retrained vs natural-prevalence agent: p = {pval(ret, nat):.4f} (Wilcoxon, 15 paired runs).")
    w()

    c = pd.read_csv(R / "e4c_missing_test.csv")
    w("### (c) One test unavailable at deployment (breast cancer, lambda = 0.1, rho = 1)")
    w()
    base = c[c.removed == "none"].groupby("method").expected_return.mean()
    d = c[c.removed != "none"].groupby(["method", "removed"]).expected_return.mean().reset_index()
    d["extra cost"] = d.apply(lambda r: base[r.method] - r.expected_return, axis=1)
    piv = d.pivot(index="removed", columns="method", values="extra cost")
    table(piv.reset_index(), 4)
    w("Mean / worst extra cost over the 10 tests: " + "; ".join(
        f"{m}: {piv[m].mean():.4f} / {piv[m].max():.4f}" for m in piv.columns))
    w()


def e5():
    d = pd.read_csv(R / "e5_ablations.csv")
    w("## E5 - Ablations (breast cancer, lambda = 0.1, rho = 1)")
    w()
    agg = aggregate(d, ["variant"], ["expected_return", "sensitivity", "specificity", "mean_tests", "forced_rate"])
    agg["expected cost"] = -agg["expected_return"]
    table(agg[["variant", "runs", "expected cost", "sensitivity", "specificity", "mean_tests", "forced_rate"]])
    full = d[d.variant == "PPO (full)"].sort_values(["seed", "fold"]).expected_return.values
    for v in d.variant.unique():
        if v != "PPO (full)":
            other = d[d.variant == v].sort_values(["seed", "fold"]).expected_return.values
            w(f"- {v} vs full: p = {pval(full, other):.4f} (Wilcoxon)")
    w()


def core():
    """Revised protocol: patient-level statistics for Q1, Q2 and the exact reference."""
    w("## Core results (revised protocol, patient level)")
    w()
    w("Knobs chosen inside the training folds; one value per patient (mean over 3 seeds); 95% stratified "
      "patient-bootstrap intervals; sign-flip p-values. Full tables: `core_*.csv`, `e3_patient_*.csv`, "
      "`e2_paired_heldout.csv`; the documents in `report/out/` are built from them.")
    w()
    ops = pd.read_csv(R / "core_operating_points.csv")
    sel = ops[ops.lam.isin([0.03, 0.1, 0.3]) & ops.method.isin(["PPO", "B3 (tau chosen on validation)"])
              | (ops.method == "B1 full panel (LR)") & (ops.lam == 0.1)]
    w("### Q1: operating points (breast cancer)")
    w()
    t = sel.assign(sensitivity=[ci(r.sensitivity, r.sensitivity_lo, r.sensitivity_hi) for r in sel.itertuples()],
                   specificity=[ci(r.specificity, r.specificity_lo, r.specificity_hi) for r in sel.itertuples()],
                   expected_cost=[ci(-r.expected_return, -r.expected_return_hi, -r.expected_return_lo)
                                  for r in sel.itertuples()])
    table(t[["rho", "lam", "method", "mean_tests", "mean_cost", "sensitivity", "specificity", "expected_cost"]])
    w()
    p = pd.read_csv(R / "core_paired.csv")
    p = p[(p.a == "PPO") & (p.b == "B3 (tau chosen on validation)") & (p.lam < 3)]
    w("### Q1: PPO minus B3 (tau chosen on validation), paired per patient")
    w()
    t = pd.DataFrame({"rho": p.rho, "lam": p.lam,
                      "d_test_cost": [ci(r.d_cost, r.d_cost_lo, r.d_cost_hi) for r in p.itertuples()],
                      "d_sensitivity": [ci(r.d_sensitivity, r.d_sensitivity_lo, r.d_sensitivity_hi) for r in p.itertuples()],
                      "d_expected_cost": [ci(-r.d_return, -r.d_return_hi, -r.d_return_lo) for r in p.itertuples()],
                      "p": p.d_return_p.round(3)})
    table(t)
    w()
    lev = pd.read_csv(R / "e3_patient_level.csv")
    w("### Q2: extra tests at higher rho, most vs least ambiguous fifth of patients")
    w()
    t = pd.DataFrame({"source": lev.source, "comparison": lev.comparison, "all": lev.mean_delta_tests.round(2),
                      "most ambiguous": [ci(r.q1_delta, r.q1_lo, r.q1_hi, 2) for r in lev.itertuples()],
                      "clearest": [ci(r.q5_delta, r.q5_lo, r.q5_hi, 2) for r in lev.itertuples()],
                      "difference": [ci(r.q1_minus_q5, r.q1_minus_q5_lo, r.q1_minus_q5_hi, 2) for r in lev.itertuples()]})
    table(t)
    w()
    c = pd.read_csv(R / "e3_patient_control.csv")
    c = c[c.rho > 1]
    w("### Q2: policy trained at rho minus the threshold-only control (expected cost, held-out)")
    w()
    table(pd.DataFrame({"source": c.source, "rho": c.rho,
                        "d_expected_cost": [ci(-r.d_return, -r.d_return_hi, -r.d_return_lo) for r in c.itertuples()],
                        "p": c.d_return_p.round(3)}))
    w()
    e = pd.read_csv(R / "e2_paired_heldout.csv")
    e = e[e.split == "all (patient means)"]
    w("### Reference: learned minus exact optimum, held-out expected cost (patient means over 5 splits)")
    w()
    table(pd.DataFrame({"method": e.method, "d_expected_cost": [ci(-r.diff, -r.diff_hi, -r.diff_lo) for r in e.itertuples()],
                        "p": e.p.round(3)}))
    w()
    w("_The sections below are the earlier run-level summaries, kept for reference. Their \"B3 best-tau\" columns pick "
      "the threshold in hindsight on the held-out runs, and their intervals treat runs as independent; the core "
      "results above supersede them._")
    w()


def main():
    w("# Results summary")
    w()
    w("Generated by `python -m experiments.summarize` from the CSV files in `results/`. "
      "Costs are per patient (lower is better); returns are negative costs.")
    w()
    if (R / "core_operating_points.csv").exists():
        core()
    for part, files in ((e1, ["e1_runs.csv"]), (e2, ["e2_summary.csv"]), (e3, ["e3_control.csv"]),
                        (e4, ["e4a_cross_site.csv", "e4b_prevalence.csv", "e4c_missing_test.csv"]),
                        (e5, ["e5_ablations.csv"])):
        if all((R / f).exists() for f in files):
            part()
        else:
            w(f"_{part.__name__.upper()}: results missing, run the experiment first._")
            w()
    (R / "SUMMARY.md").write_text("\n".join(OUT), encoding="utf-8")
    print(f"  saved {(R / 'SUMMARY.md').relative_to(config.ROOT)} ({len(OUT)} lines)")


if __name__ == "__main__":
    main()
