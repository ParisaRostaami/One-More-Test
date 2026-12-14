"""E2 - How close does learning get to the exact optimum? (RQ2)

On the reduced problem (5 tests x 3 bins, see onemoretest/tabular.py):

* ExactSolver     the true optimal policy of the empirical MDP (backward induction)
* Q-learning      two exploration schedules ('floor': eps -> 0.1, 'glie': eps -> 0.01)
* Maskable PPO    the same MDP, bins given to the network as one-hot inputs

For each of 5 random 400/169 splits we record learning curves (return on the
training patients = the MDP being optimised, and on held-out patients),
the agreement with the optimal policy, and per-state value errors.

Decomposition of the held-out gap
    optimisation error   = V*(train) - V_learned(train)
    generalisation error = V*(train) - V_optimal_policy(held-out)

The 5 tests and the bin edges are chosen on each split's 400 training patients.

Outputs (results/): e2_curves.csv, e2_summary.csv, e2_value_error.csv,
                    e2_patient_returns.csv (per held-out patient, for paired statistics)
Run:  python -m experiments.e2_exact_vs_learned
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from onemoretest import config
from onemoretest import tabular as T
from onemoretest.data import DiagnosisTask
from onemoretest.evaluation import compute_metrics, rollout
from onemoretest.ppo_agent import train_ppo
from onemoretest.utils import Fold, fold_env, save_table

from .common import reduced_problem

SCHEDULES = {"Q-learning (eps floor 0.1)": dict(schedule="floor", eps_min=0.1, decay_episodes=100_000),
             "Q-learning (GLIE, eps -> 0.01)": dict(schedule="glie", eps_min=0.01, decay_episodes=20_000)}


def checkpoints() -> list[int]:
    pts = np.unique(np.geomspace(1_000, config.TABULAR_EPISODES, config.TABULAR_CHECKPOINTS).astype(int))
    return pts.tolist()


def trajectory(choose, known, fallback, mdp, b):
    """The (state, action) sequence a deterministic policy produces for one patient."""
    s, last, out = mdp.root, mdp.root, []
    while True:
        a = choose(s) if known(s) else fallback(last)
        if known(s):
            last = s
        out.append(a)
        if a >= mdp.K:
            return tuple(out)
        s = mdp.reveal(s, a, b[a])


def run_q(seed: int, name: str, kw: dict):
    P = reduced_problem(seed, config.DEFAULT_LAMBDA, config.TABULAR_RHO)
    mdp = P["mdp"]
    sol = T.ExactSolver(mdp, P["Btr"], P["ytr"])
    opt_fns = T.exact_policy_fns(sol)
    opt_paths = [trajectory(*opt_fns, mdp, b) for b in P["Btr"]]

    learner = T.QLearner(mdp, seed=seed, **kw)
    curve, done = [], 0
    for ep in checkpoints():
        learner.train(P["Btr"], P["ytr"], ep - done)
        done = ep
        q_fns = T.q_policy_fns(learner)
        v_tr, _, _ = T.evaluate_policy(mdp, *q_fns, P["Btr"], P["ytr"])
        v_te, _, _ = T.evaluate_policy(mdp, *q_fns, P["Bte"], P["yte"])
        agree = np.mean([trajectory(*q_fns, mdp, b) == p for b, p in zip(P["Btr"], opt_paths)])
        curve.append(dict(method=name, seed=seed, episodes=ep, steps=learner.steps,
                          train_return=v_tr, test_return=v_te, agreement=agree))

    errors = [dict(method=name, seed=seed, visits=learner.N[s].sum(),
                   abs_error=abs(max(learner.Q[s][a] for a in mdp.legal(s)) - v))
              for s, v in sol.V.items() if learner.known(s)]
    rets, _, _ = T.evaluate_policy(mdp, *T.q_policy_fns(learner), P["Bte"], P["yte"], per_patient=True)
    per_patient = [dict(method=name, seed=seed, pid=int(i), ret=float(r)) for i, r in zip(P["test_idx"], rets)]
    return curve, errors, per_patient


def onehot_fold(P: dict, seed: int) -> Fold:
    """Wrap the reduced problem as a Fold so the normal PPO code can train on it."""
    K, nb = P["mdp"].K, config.TABULAR_BINS

    def onehot(Bm):
        X = np.zeros((len(Bm), K * nb))
        for k in range(K):
            X[np.arange(len(Bm)), k * nb + Bm[:, k]] = 1.0
        return X

    X = np.vstack([onehot(P["Btr"]), onehot(P["Bte"])])
    y = np.concatenate([P["ytr"], P["yte"]])
    task = DiagnosisTask("reduced", X, y, [f"f{j}" for j in range(K * nb)],
                         [P["task"].test_names[k] for k in P["tests"]],
                         [[k * nb + b for b in range(nb)] for k in range(K)], P["costs"])
    ntr = len(P["ytr"])
    tr, te = np.arange(ntr), np.arange(ntr, len(y))
    all_train = np.arange(ntr)          # the MDP *is* the training set: optimise and select on it
    return Fold(task, task.subset(tr), task.subset(te), X[tr], X[te], all_train, all_train, seed, 0)


def run_ppo(seed: int):
    P = reduced_problem(seed, config.DEFAULT_LAMBDA, config.TABULAR_RHO)
    fold = onehot_fold(P, seed)
    agent = train_ppo(fold, config.DEFAULT_LAMBDA, config.TABULAR_RHO, seed=seed,
                      timesteps=config.TABULAR_PPO_TIMESTEPS)
    lam, rho = config.DEFAULT_LAMBDA, config.TABULAR_RHO
    v_tr = compute_metrics(rollout(fold_env(fold, "train", lam, rho), agent.policy,
                                   range(fold.train.n_patients)), lam, rho)["expected_return"]
    recs = rollout(fold_env(fold, "test", lam, rho), agent.policy, range(fold.test.n_patients))
    v_te = compute_metrics(recs, lam, rho)["expected_return"]
    curve = [dict(method="Maskable PPO", seed=seed, steps=s, train_return=v) for s, v in agent.val_curve]
    err = lambda r: 0.0 if r.pred == r.y else (rho if r.y == 1 else 1.0)  # noqa: E731
    per_patient = [dict(method="Maskable PPO", seed=seed, pid=int(P["test_idx"][r.patient]),
                        ret=-(lam * r.cost + err(r))) for r in recs]
    return curve, dict(method="Maskable PPO", seed=seed, train_return=v_tr, test_return=v_te), per_patient


def exact_summary(seed: int) -> dict:
    P = reduced_problem(seed, config.DEFAULT_LAMBDA, config.TABULAR_RHO)
    mdp = P["mdp"]
    sol = T.ExactSolver(mdp, P["Btr"], P["ytr"])
    rets, nt, _ = T.evaluate_policy(mdp, *T.exact_policy_fns(sol), P["Bte"], P["yte"], per_patient=True)
    names = [P["task"].test_names[k] for k in P["tests"]]
    per_patient = [dict(method="Exact optimal policy", seed=seed, pid=int(i), ret=float(r))
                   for i, r in zip(P["test_idx"], rets)]
    return dict(seed=seed, states=len(sol.V), opt_train=sol.V[mdp.root], opt_test=float(rets.mean()),
                opt_tests_per_patient=float(nt.mean()), tests=", ".join(names)), per_patient


def main():
    config.ensure_dirs()
    seeds = config.TABULAR_SEEDS
    jobs = [delayed(run_q)(s, n, kw) for s in seeds for n, kw in SCHEDULES.items()]
    jobs += [delayed(run_ppo)(s) for s in seeds]
    out = Parallel(n_jobs=config.N_JOBS, verbose=5)(jobs)

    q_out, ppo_out = out[: len(seeds) * len(SCHEDULES)], out[len(seeds) * len(SCHEDULES):]
    curves = [row for c, _, _ in q_out for row in c] + [row for c, _, _ in ppo_out for row in c]
    errors = [row for _, e, _ in q_out for row in e]
    exact_out = [exact_summary(s) for s in seeds]
    exact = pd.DataFrame([e for e, _ in exact_out])
    patient_returns = ([row for _, _, pp in q_out for row in pp] + [row for _, _, pp in ppo_out for row in pp]
                       + [row for _, pp in exact_out for row in pp])

    # Final numbers per method and seed, joined with the exact optimum
    final = pd.DataFrame(curves)
    final = final[final["method"].str.startswith("Q")].sort_values("episodes").groupby(["method", "seed"]).tail(1)
    final = pd.concat([final, pd.DataFrame([p for _, p, _ in ppo_out])], ignore_index=True)
    summary = final.merge(exact, on="seed")
    summary["pct_above_opt_cost_train"] = 100 * (summary["opt_train"] - summary["train_return"]) / summary["opt_train"].abs()
    summary["optimisation_error"] = summary["opt_train"] - summary["train_return"]
    summary["generalisation_error"] = summary["opt_train"] - summary["opt_test"]

    # Episodes until the greedy policy is within 5% / 2% of the optimal expected cost
    cur = pd.DataFrame(curves).merge(exact[["seed", "opt_train"]], on="seed")
    cur["pct_gap"] = 100 * (cur["opt_train"] - cur["train_return"]) / cur["opt_train"].abs()
    for thr in (5, 2):
        hit = cur[cur["method"].str.startswith("Q") & (cur["pct_gap"] <= thr)].groupby(["method", "seed"])["episodes"].min()
        summary = summary.merge(hit.rename(f"episodes_to_{thr}pct").reset_index(), on=["method", "seed"], how="left")

    save_table(cur, "e2_curves")
    save_table(summary, "e2_summary")
    save_table(pd.DataFrame(errors), "e2_value_error")
    save_table(pd.DataFrame(patient_returns), "e2_patient_returns")
    cols = ["method", "seed", "opt_train", "train_return", "pct_above_opt_cost_train", "opt_test", "test_return"]
    print(summary[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
