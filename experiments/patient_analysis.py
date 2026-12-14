"""Patient-level analysis of the core questions (run after E1, E2 and E3).

Q1  Can adaptive test acquisition match a full panel at lower cost?
      core_operating_points.csv     every method at each (lambda, rho), patient-level 95% CIs
      core_paired.csv               PPO minus B3 / B4 (knobs chosen on validation) and minus the full panel
      core_matched_sensitivity.csv  cheapest operating point of each family that reaches a target
                                    sensitivity while keeping specificity >= 0.95 (held-out frontier
                                    read; the CIs re-select the operating point in every bootstrap)
      core_failed_cases.csv         patients PPO gets wrong in >= 2 of 3 seeds, with their test paths
      core_paths.csv, core_test_counts.csv   policy paths and number of tests per patient

Q2  Do asymmetric error penalties change evidence gathering, not only the threshold?
      e3_patient_level.csv          per-patient change in tests vs. ambiguity, and PPO vs. the
                                    threshold-only control, for PPO and for the exact optimum
                                    (quintiles of ambiguity; see caution_rows)

Reference
      e2_paired_heldout.csv         learned policies minus the exact optimum on held-out patients

All statistics use one value per patient (averaged over the 3 seeds) and a
stratified patient bootstrap; see onemoretest/patient_stats.py.

Run:  python -m experiments.patient_analysis
"""

from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
import pandas as pd

from onemoretest import config
from onemoretest import patient_stats as S
from onemoretest.utils import save_table

from .common import load_named_task

R = config.RESULTS_DIR
B1 = "B1 full panel (LR)"
B3V, B4V = "B3 (tau chosen on validation)", "B4 (depth chosen on validation)"
FRONTIER_FAMILIES = {"PPO": "PPO", "B2 static panel": "B2 static panel",
                     "B3 confidence stopping": "B3 confidence stopping",
                     "B4 decision tree": "B4 decision tree", "B5 random order": "B5 random order",
                     "B1 full panel (LR)": B1, "B1 full panel (GBT)": "B1 full panel (GBT)"}


def load_records(task_name: str):
    ppo = pd.read_csv(R / "e1_ppo_records.csv.gz")
    ppo = ppo[ppo["task"] == task_name].copy()
    ppo["method"], ppo["param"] = "PPO", ppo["lam"]
    base = pd.read_csv(R / "e1_baseline_records.csv.gz")
    base = base[base["task"] == task_name].copy()
    return ppo, base


def ptable(df: pd.DataFrame, lam: float, rho: float) -> pd.DataFrame:
    return S.patient_table(df, lam, rho).sort_values("pid").reset_index(drop=True)


# --------------------------------------------------------------------------
# Q1: operating points and paired comparisons at fixed (lambda, rho)
# --------------------------------------------------------------------------

def fixed_point_tables(task_name: str, ppo: pd.DataFrame, base: pd.DataFrame, rhos):
    op_rows, pair_rows = [], []
    for rho in rhos:
        b1 = {m: base[(base["method"] == m) & (base["rho"] == rho)] for m in (B1, "B1 full panel (GBT)")}
        for lam in config.LAMBDAS:
            tabs = {"PPO": ptable(ppo[(ppo["lam"] == lam) & (ppo["rho"] == rho)], lam, rho),
                    B3V: ptable(base[(base["method"] == B3V) & (base["lam"] == lam) & (base["rho"] == rho)], lam, rho),
                    B4V: ptable(base[(base["method"] == B4V) & (base["lam"] == lam) & (base["rho"] == rho)], lam, rho)}
            tabs |= {m: ptable(d, lam, rho) for m, d in b1.items()}
            for m, t in tabs.items():
                op_rows.append(dict(task=task_name, rho=rho, lam=lam, method=m, n_patients=len(t),
                                    **S.metrics_with_ci(t, n_boot=1000)))
            for a, b in (("PPO", B3V), ("PPO", B4V), ("PPO", B1), (B3V, B1)):
                pair_rows.append(dict(task=task_name, rho=rho, lam=lam, a=a, b=b,
                                      **S.paired_comparison(tabs[a], tabs[b], n_boot=1000)))
    return pd.DataFrame(op_rows), pd.DataFrame(pair_rows)


# --------------------------------------------------------------------------
# Q1: cost at matched sensitivity (held-out frontier)
# --------------------------------------------------------------------------

def family_matrices(ppo, base, rhos):
    """For every family: knob labels and patient x knob matrices of cost / correct / n_tests."""
    out = {}
    for fam, method in FRONTIER_FAMILIES.items():
        src = ppo if fam == "PPO" else base[base["method"] == method]
        knobs, C, K, T, y = [], [], [], [], None
        for rho in rhos:
            d = src[src["rho"] == rho]
            for param, g in d.groupby("param", dropna=False):
                t = ptable(g, config.DEFAULT_LAMBDA, rho)
                y = t["y"].values if y is None else y
                knobs.append(f"rho={rho:g}" + ("" if pd.isna(param) else f", {param:g}"))
                C.append(t["cost"].values)
                K.append(t["correct"].values)
                T.append(t["n_tests"].values)
        out[fam] = dict(knobs=knobs, cost=np.array(C).T, correct=np.array(K).T, tests=np.array(T).T, y=y)
    return out


SPEC_FLOOR = 0.95   # an operating point must also keep specificity >= this


def _cheapest(M, idx, target, spec_floor=SPEC_FLOOR):
    """Index of the cheapest knob with sensitivity >= target and specificity >= spec_floor
    on patients idx (or None). Without the specificity floor, "call everyone sick"
    (sensitivity 1 at zero cost) would win every target."""
    y = M["y"][idx]
    sens = M["correct"][idx][y == 1].mean(0)
    spec = M["correct"][idx][y == 0].mean(0)
    cost = M["cost"][idx].mean(0)
    ok = np.flatnonzero((sens >= target - 1e-12) & (spec >= spec_floor - 1e-12))
    if len(ok) == 0:
        return None, sens, cost
    return ok[np.argmin(cost[ok])], sens, cost


def matched_sensitivity(task_name, ppo, base, rhos, n_boot=1000):
    fams = family_matrices(ppo, base, rhos)
    y = fams["PPO"]["y"]
    n = len(y)
    ref = fams[B1]                                   # full panel LR, rho = 1 is the first knob
    ref_k = ref["knobs"].index("rho=1")

    def targets(idx):
        yy = y[idx]
        return {"full-panel LR sensitivity": ref["correct"][idx][yy == 1, ref_k].mean(),
                "0.95": 0.95, "0.93": 0.93, "0.90": 0.90}

    rows = []
    point = targets(np.arange(n))
    boots = list(S.bootstrap_indices(y, n_boot, seed=1))
    for tname, tval in point.items():
        chosen = {}
        for fam, M in fams.items():
            k, sens, cost = _cheapest(M, np.arange(n), tval)
            chosen[fam] = k
            spec = M["correct"][y == 0].mean(0)
            row = dict(task=task_name, target=tname, target_value=tval, family=fam,
                       spec_floor=SPEC_FLOOR, feasible=k is not None, knob=None if k is None else M["knobs"][k],
                       cost=np.nan if k is None else cost[k], sensitivity=np.nan if k is None else sens[k],
                       specificity=np.nan if k is None else spec[k],
                       mean_tests=np.nan if k is None else M["tests"][:, k].mean())
            # bootstrap: re-pick the knob in every replicate
            bc, bd = [], []
            for idx in boots:
                tv = targets(idx)[tname]
                kb, _, cb = _cheapest(M, idx, tv)
                kp, _, cp = _cheapest(fams["PPO"], idx, tv)
                k3, _, c3 = _cheapest(fams["B3 confidence stopping"], idx, tv)
                bc.append(np.nan if kb is None else cb[kb])
                bd.append(np.nan if (kp is None or k3 is None) else cp[kp] - c3[k3])
            bc = np.array(bc)
            row |= dict(cost_lo=np.nanpercentile(bc, 2.5) if np.isfinite(bc).any() else np.nan,
                        cost_hi=np.nanpercentile(bc, 97.5) if np.isfinite(bc).any() else np.nan,
                        feasible_share=float(np.isfinite(bc).mean()))
            rows.append(row)
        # PPO - B3 at this target, with its bootstrap interval
        bd = np.array(bd)
        kp, k3 = chosen["PPO"], chosen["B3 confidence stopping"]
        if kp is not None and k3 is not None:
            d = fams["PPO"]["cost"][:, kp].mean() - fams["B3 confidence stopping"]["cost"][:, k3].mean()
            rows.append(dict(task=task_name, target=tname, target_value=tval, family="PPO minus B3 (cost)",
                             feasible=True, cost=d, cost_lo=np.nanpercentile(bd, 2.5),
                             cost_hi=np.nanpercentile(bd, 97.5), feasible_share=float(np.isfinite(bd).mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Q1: failed cases, paths and test counts
# --------------------------------------------------------------------------

def path_names(path: str, names) -> str:
    ks = [int(t) for t in str(path).split("-") if t not in ("", "nan")]
    return " > ".join(names[k] for k in ks) if ks else "(no test)"


def failed_cases(task_name, ppo, base, lam=config.DEFAULT_LAMBDA, rhos=(1.0, 5.0)):
    task = load_named_task(task_name)
    names = task.test_names
    e3 = pd.read_csv(R / "e3_patient_records.csv.gz") if task_name == "breast_cancer" else None
    rows = []
    for rho in rhos:
        p = ppo[(ppo["lam"] == lam) & (ppo["rho"] == rho)].copy()
        p["wrong"] = (p["pred"] != p["y"]).astype(int)
        g = p.groupby("pid")
        wrong = g["wrong"].sum()
        bad = wrong[wrong >= 2].index
        b1 = base[(base["method"] == B1) & (base["rho"] == rho)]
        b1_wrong = (b1["pred"] != b1["y"]).groupby(b1["pid"]).sum()
        b3 = base[(base["method"] == B3V) & (base["lam"] == lam) & (base["rho"] == rho)]
        b3_wrong = (b3["pred"] != b3["y"]).groupby(b3["pid"]).sum()
        pref = None
        if e3 is not None:
            q = e3[(e3["method"] == "PPO") & (e3["rho"] == rho)]
            pref = q.groupby("pid")["p_ref"].mean()
        for pid in bad:
            d = p[p["pid"] == pid]
            common = Counter(d["path"].astype(str)).most_common(1)[0][0]
            y = int(d["y"].iloc[0])
            rows.append(dict(task=task_name, rho=rho, lam=lam, pid=int(pid), y=y,
                             error="missed disease (FN)" if y == 1 else "false alarm (FP)",
                             seeds_wrong=int(wrong[pid]), mean_tests=d["n_tests"].mean(),
                             typical_path=path_names(common, names),
                             full_panel_lr_p=np.nan if pref is None else float(pref.get(pid, np.nan)),
                             full_panel_also_wrong=bool(b1_wrong.get(pid, 0) >= 2),
                             b3_also_wrong=bool(b3_wrong.get(pid, 0) >= 2)))
    return pd.DataFrame(rows)


def paths_and_counts(task_name, ppo, base, lam=config.DEFAULT_LAMBDA, rhos=(1.0, 5.0)):
    names = load_named_task(task_name).test_names
    path_rows, count_rows = [], []
    for rho in rhos:
        sets = {"PPO": ppo[(ppo["lam"] == lam) & (ppo["rho"] == rho)],
                B3V: base[(base["method"] == B3V) & (base["lam"] == lam) & (base["rho"] == rho)]}
        for m, d in sets.items():
            n = len(d)
            for path, g in d.groupby(d["path"].astype(str)):
                path_rows.append(dict(task=task_name, rho=rho, lam=lam, method=m, path=path_names(path, names),
                                      n_tests=int(g["n_tests"].iloc[0]), share=len(g) / n,
                                      accuracy=float((g["pred"] == g["y"]).mean()),
                                      disease_share=float(g["y"].mean())))
            for k, c in d["n_tests"].value_counts().sort_index().items():
                count_rows.append(dict(task=task_name, rho=rho, lam=lam, method=m, n_tests=int(k), share=c / n))
    paths = pd.DataFrame(path_rows).sort_values(["rho", "method", "share"], ascending=[True, True, False])
    return paths, pd.DataFrame(count_rows)


# --------------------------------------------------------------------------
# Q2: adaptive caution at the patient level
# --------------------------------------------------------------------------

def caution_rows(source: str, p_ref: np.ndarray, deltas: dict) -> list[dict]:
    """Extra tests at higher rho, by ambiguity quintile of the full-panel probability.

    Ambiguity is |logit p| of a full-panel logistic regression fit on the same
    training fold (small = hard case). Quintiles are used instead of fixed
    probability bins because the full-panel model is very confident for most
    patients (only a dozen have |p - 0.5| < 0.1). The trend is summarised by the
    least-squares slope of the extra tests on the ambiguity *rank* (0 = most
    ambiguous patient, 1 = clearest); a negative slope means the extra tests go
    to the hard cases.
    """
    p = np.clip(p_ref, 1e-6, 1 - 1e-6)
    amb = np.abs(np.log(p / (1 - p)))
    rank = (np.argsort(np.argsort(amb)) / (len(amb) - 1))
    q = np.minimum((rank * 5).astype(int), 4)          # 0 = most ambiguous fifth
    out = []
    for rho, d in deltas.items():
        s, slo, shi = S.slope_ci(rank, d)
        row = dict(source=source, comparison=f"rho={rho:g} vs rho=1", n_patients=len(d),
                   mean_delta_tests=d.mean(), slope_on_rank=s, slope_lo=slo, slope_hi=shi)
        for k in range(5):
            m, lo, hi = S.mean_ci(d[q == k])
            row |= {f"q{k + 1}_delta": m, f"q{k + 1}_lo": lo, f"q{k + 1}_hi": hi}
        rng = np.random.default_rng(3)
        a, b = d[q == 0], d[q == 4]
        gap = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(S.N_BOOT)]
        row |= dict(q1_minus_q5=a.mean() - b.mean(), q1_minus_q5_lo=np.percentile(gap, 2.5),
                    q1_minus_q5_hi=np.percentile(gap, 97.5))
        out.append(row)
    return out


def e3_patient_level():
    rows = []
    lam = config.DEFAULT_LAMBDA
    rec = pd.read_csv(R / "e3_patient_records.csv.gz")
    ppo = rec[rec["method"] == "PPO"]
    per = ppo.groupby(["pid", "rho"]).agg(n_tests=("n_tests", "mean"), p_ref=("p_ref", "mean")).unstack("rho")
    rows += caution_rows("PPO (breast cancer, 5-fold x 3 seeds)", per["p_ref"][1.0].values,
                         {rho: per["n_tests"][rho].values - per["n_tests"][1.0].values for rho in (5.0, 20.0)})
    # PPO trained at rho vs threshold-only control (rho = 1 paths, Bayes decision at rho)
    ctrl_rows = []
    for rho in config.RHOS_CAUTION:
        a = S.patient_table(rec[(rec["method"] == "PPO") & (rec["rho"] == rho)], lam, rho)
        b = S.patient_table(rec[(rec["method"] == "threshold-only control") & (rec["rho"] == rho)], lam, rho)
        ctrl_rows.append(dict(source="PPO", rho=rho, a="PPO trained at rho", b="threshold-only control",
                              **S.paired_comparison(a, b, n_boot=1000)))

    # Exact optimum of the reduced problem (held-out patients, 5 random splits)
    ex = pd.read_csv(R / "e3_exact_patient.csv")
    pe = ex.groupby(["pid", "rho"]).agg(n_tests=("n_tests", "mean"), n_ctrl=("n_tests_control", "mean"),
                                         ret=("ret", "mean"), ret_c=("ret_control", "mean"),
                                         p_ref=("p_ref", "mean")).unstack("rho").dropna()
    rows += caution_rows("Exact optimum (reduced problem, held-out)", pe["p_ref"][1.0].values,
                         {rho: pe["n_tests"][rho].values - pe["n_tests"][1.0].values for rho in (5.0, 20.0)})
    for rho in config.RHOS_CAUTION:
        d = pe["ret"][rho].values - pe["ret_c"][rho].values
        m, lo, hi = S.mean_ci(d)
        ctrl_rows.append(dict(source="Exact optimum", rho=rho, a="optimal policy at rho",
                              b="threshold-only control", n_patients=len(d), d_return=m, d_return_lo=lo,
                              d_return_hi=hi, d_return_p=S.sign_flip_p(d),
                              d_tests=(pe["n_tests"][rho] - pe["n_ctrl"][rho]).mean()))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


# --------------------------------------------------------------------------
# Reference: learned policies vs. exact optimum on held-out patients (E2)
# --------------------------------------------------------------------------

def e2_paired():
    pr = pd.read_csv(R / "e2_patient_returns.csv")
    ex = pr[pr["method"] == "Exact optimal policy"][["seed", "pid", "ret"]].rename(columns={"ret": "ret_opt"})
    rows = []
    for m in [x for x in pr["method"].unique() if x != "Exact optimal policy"]:
        d = pr[pr["method"] == m].merge(ex, on=["seed", "pid"])
        d["diff"] = d["ret"] - d["ret_opt"]
        for seed, g in d.groupby("seed"):
            mu, lo, hi = S.mean_ci(g["diff"].values)
            rows.append(dict(method=m, split=int(seed), n_patients=len(g), held_out_return=g["ret"].mean(),
                             optimal_held_out_return=g["ret_opt"].mean(), diff=mu, diff_lo=lo, diff_hi=hi,
                             p=S.sign_flip_p(g["diff"].values)))
        per_pat = d.groupby("pid")["diff"].mean().values
        mu, lo, hi = S.mean_ci(per_pat)
        rows.append(dict(method=m, split="all (patient means)", n_patients=len(per_pat),
                         held_out_return=d["ret"].mean(), optimal_held_out_return=d["ret_opt"].mean(),
                         diff=mu, diff_lo=lo, diff_hi=hi, p=S.sign_flip_p(per_pat)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------

def e5_paired():
    """Exploratory: ablations vs. the full agent, paired per patient (cached agents, no retraining)."""
    from onemoretest.utils import iter_folds

    from .common import ppo_job
    from .e5_ablations import LAM, NAME, RHO, VARIANTS
    folds = list(iter_folds(load_named_task(NAME)))
    tabs = {}
    for v, kw in VARIANTS.items():
        recs = []
        for f in folds:
            r = ppo_job(NAME, f, LAM, RHO, variant="PPO" if v == "PPO (full)" else v,
                        save_policy=(v == "PPO (full)"), **kw)
            d = pd.DataFrame(r["records"])
            d["pid"] = f.test_rows[d["patient"].values]
            recs.append(d)
        tabs[v] = S.patient_table(pd.concat(recs), LAM, RHO)
    rows = []
    for v in VARIANTS:
        rows.append(dict(variant=v, **S.metrics_with_ci(tabs[v], n_boot=1000),
                         **({} if v == "PPO (full)" else
                            {f"vs_full_{k}": val for k, val in S.paired_comparison(tabs[v], tabs["PPO (full)"],
                                                                                    n_boot=1000).items()})))
    return pd.DataFrame(rows)


def run_task(task_name: str, prefix: str):
    ppo, base = load_records(task_name)
    rhos = sorted(ppo["rho"].unique())
    ops, pairs = fixed_point_tables(task_name, ppo, base, rhos)
    save_table(ops, f"{prefix}_operating_points")
    save_table(pairs, f"{prefix}_paired")
    save_table(matched_sensitivity(task_name, ppo, base, rhos), f"{prefix}_matched_sensitivity")
    fc = failed_cases(task_name, ppo, base, rhos=rhos)
    save_table(fc, f"{prefix}_failed_cases")
    paths, counts = paths_and_counts(task_name, ppo, base, rhos=rhos)
    save_table(paths, f"{prefix}_paths")
    save_table(counts, f"{prefix}_test_counts")


def main():
    config.ensure_dirs()
    run_task("breast_cancer", "core")
    a, c = e3_patient_level()
    save_table(a, "e3_patient_level")
    save_table(c, "e3_patient_control")
    save_table(e2_paired(), "e2_paired_heldout")
    if os.environ.get("OMT_CORE") == "1":
        return
    # exploratory (supplement)
    ppo, _ = load_records("heart:cleveland")
    if len(ppo):
        run_task("heart:cleveland", "supp_heart")
    save_table(e5_paired(), "supp_e5_paired")
    print(json.dumps({"done": True}))   # noqa: T201


if __name__ == "__main__":
    main()
