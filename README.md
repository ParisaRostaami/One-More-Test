# One More Test?

**Reinforcement learning for cost-aware sequential diagnosis**
Parisa Rostami · Wichita State University · Reinforcement Learning (instructor: Sourabh Bose), Fall 2026

<p align="center"><img src="figures/agent_replay.gif" width="760" alt="The agent diagnosing three held-out patients"></p>

Doctors rarely order every test at once. They order one, read the result, and decide whether the next test
is worth its cost. This project treats that as a reinforcement learning problem: for each patient, an agent
either **orders another test** (and pays for it) or **stops and gives a diagnosis**. It is a controlled study of
test acquisition and error costs, not a new diagnosis algorithm. After the proposal feedback it asks two questions:

| | Question | Where |
|---|---|---|
| Q1 | Can adaptive test acquisition match a full test panel at lower cost? | E1 + patient-level analysis |
| Q2 | Do asymmetric error penalties change *how evidence is gathered*, or only the final decision threshold? | E3 |
| Ref. | How far is learning from the exact optimum of the training MDP, and how does that optimum do on new patients? | E2 |

Heart disease with real test prices, robustness to deployment shifts (E4), ablations (E5) and the web demo are
**exploratory** and reported in a separate supplement.

**Documents** (in `report/out/`, PDF and Word; all numbers generated from `results/`):
`One_More_Test_CS898BG_Final_Report_IEEE` (final course report, IEEE conference format, with the full code in the
appendix; also LaTeX), `One_More_Test_CS898BG_Final_Report` (the same report in a single-column layout),
`One_More_Test_Progress_Report`, `One_More_Test_Final_Report` (revised; also LaTeX),
`One_More_Test_Response_to_Feedback`, `One_More_Test_Supplementary_Results`.

**Try it:** [parisarostaami.github.io/One-More-Test](https://parisarostaami.github.io/One-More-Test/), or open
`docs/index.html` in a browser (one self-contained file; see [Web demo](#web-demo)). Play against
the trained agent, watch its reasoning step by step, or explore the results (exploratory showcase).

## Key results

Breast cancer, held-out patients, 5 folds × 3 seeds. Every knob (B3 threshold, B4 depth, PPO checkpoint, the reduced
problem's tests and bins) is chosen inside the training folds. Statistics use the **patient** as the unit: each
patient's outcome is averaged over the 3 seeds, intervals come from a stratified patient bootstrap, and paired tests
are sign-flip permutation tests. Tables: [`results/SUMMARY.md`](results/SUMMARY.md) and `results/core_*.csv`.

**Q1: partly.** At λ = 0.1, ρ = 1, PPO orders 1.6 of 10 tests (16% of the full-panel cost) with sensitivity 0.931
and specificity 0.974, against 0.958 / 0.992 for the full panel: −2.7 sensitivity points (95% CI −5.3 to −0.5,
p = 0.036). Confidence stopping with its threshold chosen on validation (B3) costs 18% with sensitivity 0.928. PPO is
cheaper than B3 in 9 of 10 (λ, ρ) settings but never significantly better in expected cost (B3 ahead in 3, no
difference in 7). Matching the full panel's sensitivity with specificity ≥ 0.95 is not reliably possible.

<p align="center"><img src="figures/core_frontier.png" width="820" alt="Held-out frontier with patient-level intervals"></p>

**Q2: behaviour yes, benefit no.** When a missed cancer costs 5 false alarms, PPO orders 0.39 extra tests per
patient, concentrated on the most ambiguous fifth of patients (+0.83 vs +0.24 for the clearest fifth). The exact
optimum shows the same direction. On held-out patients the extra evidence did not beat a control that only moves the
decision threshold (ρ = 5: +0.019 expected cost, p = 0.41; ρ = 20: −0.108, p = 0.17), and for the exact optimum at
ρ = 20 it made things worse (+0.187, p = 0.011).

<p align="center"><img src="figures/core_caution.png" width="820" alt="Extra tests by ambiguity quintile"></p>

**Reference: the training optimum overfits.** On the reduced 5-test problem, Q-learning ends 0.2–6.9% above the
exact optimum of the training MDP. That optimum costs 0.111 per training patient but 0.282 per held-out patient. PPO,
8–26% above the optimum on the training MDP, is better than it on held-out patients in all 5 splits
(−0.060 per patient, p = 0.031).

<p align="center"><img src="figures/fig5_exact_vs_learned.png" width="760" alt="Learned policies vs the exact optimum"></p>

**Failed cases.** 22 patients are misdiagnosed by PPO in at least 2 of 3 seeds: 14 missed cancers, which mostly stop
after one or two tests and which the full panel would usually have caught, and 8 false alarms with long, conflicting
paths. B3 misses most of the same cancers.

**Feasibility.** CPU only. One complete fold (all baselines + 12 PPO agents) takes 6.7 min on one core; the core cost
sweep about 1.7 h on one core. `python run_all.py --core` rebuilds the core.

**Success criteria fixed in the proposal:** S1 (full-panel sensitivity within 1 point at ≤ 50% cost, not dominated by
B3) and S2 (Q-learning within 2% of the optimum on ≥ 4 of 5 splits) are **not met**. The project reports these as
careful negative results.

---

## Repository map

```
One-More-Test/
├── onemoretest/            the package (all logic lives here)
│   ├── config.py           paths, seeds, lambda/rho grids, PPO settings   <- change settings here
│   ├── data.py             DiagnosisTask container, breast-cancer loader, standardiser
│   ├── heart_tests.py      heart-disease procedures and Turney costs
│   ├── env.py              Gymnasium environment DiagnosisEnv (action masking)
│   ├── evaluation.py       episode records, metrics, bootstrap confidence intervals
│   ├── baselines.py        B1-B5 and the probability models they use
│   ├── tabular.py          reduced MDP: exact solver + Q-learning
│   ├── ppo_agent.py        Maskable PPO training + NumPy copy of the policy
│   ├── patient_stats.py    patient-level statistics (bootstrap over patients, sign-flip tests)
│   ├── plotting.py         shared figure style (colour-blind-checked palette)
│   └── utils.py            seeding, cross-validation folds, saving
├── experiments/            one script per experiment (run with python -m experiments.<name>)
│   ├── calibrate_ppo.py    chooses PPO regularisation on a separate split (seed 99)
│   ├── e1_frontier.py      Q1   cost vs accuracy (all methods, every fold)
│   ├── e2_exact_vs_learned.py  reference: learning vs the exact optimum
│   ├── e3_adaptive_caution.py  Q2   who gets more tests when misses cost more
│   ├── e4_robustness.py    exploratory: new hospitals, prevalence shift, withdrawn test
│   ├── e5_ablations.py     no action masking / no test flags
│   ├── patient_analysis.py Q1/Q2 patient-level tables: paired tests, matched sensitivity, failed cases
│   ├── time_fold.py        times one complete fold from scratch (results/timing.json)
│   ├── make_figures.py     all figures in figures/
│   ├── make_gif.py         figures/agent_replay.gif
│   ├── export_demo.py      builds docs/index.html (single-file web demo) from docs/src/demo.html
│   ├── summarize.py        results/SUMMARY.md (every number + success criteria)
│   └── common.py           shared helpers: run cache, baselines per fold, reduced problem
├── tests/                  unit tests (pytest)
├── results/                CSV tables, SUMMARY.md, cache.zip (all trained agents)
├── figures/                PNG figures and the GIF
├── docs/                   web demo: index.html (built, self-contained) + src/demo.html (GitHub Pages serves this folder)
├── data/                   data notes; put heart+disease.zip in data/raw/heart/
├── pilots/                 the two pilot scripts from the proposal
├── report/                 build_documents.py + templates/ -> out/ (progress report, final report,
│                           response to feedback, supplement; PDF, Word, LaTeX); make_ieee.py and
│                           make_ieee_docx.py -> the course report in IEEE format
├── proposal/               the submitted proposal (PDF, Word, LaTeX)
├── run_all.py              reproduces everything
├── requirements.txt        pinned versions
└── environment.yml         conda environment
```

---

## Quick start

```bash
# 1. Environment (conda)
conda env create -f environment.yml
conda activate one-more-test
#    ...or plain pip:  python -m venv .venv  &&  .venv\Scripts\activate  &&  pip install -r requirements.txt

# 2. Heart Disease data (breast cancer needs nothing)
#    download heart+disease.zip from https://archive.ics.uci.edu/dataset/45/heart+disease
#    and place it at data/raw/heart/heart+disease.zip

# 3. Check the installation (about 1 minute)
python -m pytest -q

# 4a. Rebuild the core (Q1, Q2, reference) from the shipped trained agents (about 20 minutes,
#     mostly the tabular runs of E2, which are not cached)
python run_all.py --core

#     ...or everything, including the exploratory experiments (about 30 minutes)
python run_all.py

# 4b. ...or retrain everything from scratch: delete results/cache.zip first (about 3 hours on 2 CPU cores)
python run_all.py --jobs 4

# Smoke test of the whole pipeline (a few minutes; writes to results_quick/ and figures_quick/)
python run_all.py --quick
```

Run any single step with `python run_all.py --only e3` or `python -m experiments.e3_adaptive_caution`.
Rebuild the documents after the experiments with `python report/build_documents.py` (needs LaTeX with latexmk, and
pandoc for the Word version).
All commands are run from the repository root. Everything runs on a CPU.

---

## Design decisions (and why)

* **Action masking instead of penalties.** Illegal actions (re-ordering a test, ordering one the hospital does not
  have) are removed from the policy's choices. E5 measures what happens without it.
* **Test flags in the observation.** After standardisation a hidden value and an average value are both 0; the
  flags remove that ambiguity. E5 removes them.
* **γ = 1.** Episodes are at most K + 1 steps, so discounting would only distort the cost trade-off.
* **Rewards divided by max(1, ρ) during PPO training.** Keeps values in [−1, 0]; a positive rescaling never changes
  the optimal policy. Evaluation never uses rewards; it uses the same metric function for every method.
* **Early stopping on a validation split** (20% of each training fold), checked every 10k steps.
  The calibration script (`experiments/calibrate_ppo.py`, separate seed-99 split) found that observation noise and a
  smaller network did not help, so the defaults stayed.
* **Cross-validation:** stratified 5-fold × 3 seeds; each seed reshuffles the folds and reseeds training.
* **Everything is chosen inside the training fold.** B3's threshold and B4's depth are picked per fold and per λ on
  the validation split (`common.baseline_rows`); the reduced problem picks its 5 tests and bin edges on each split's
  training patients (`common.reduced_problem`). `tests/test_protocol.py` checks that scrambling the held-out labels
  changes no chosen knob.
* **The patient is the unit of analysis.** The 3 seeds re-use the same patients, so runs are not independent.
  `onemoretest/patient_stats.py` averages each patient over seeds, bootstraps patients (stratified by diagnosis) and
  runs paired sign-flip tests. Run-level tables in `SUMMARY.md` are kept only for reference.
* **Withdrawn test (E4c, exploratory):** the explicit fallback is masked argmax (the policy's best remaining legal
  action); the agent was never trained without that test.
* **The reduced problem (E2)** samples patients from the training set, so its transition probabilities are exact
  empirical frequencies: the optimum computed by backward induction is the true optimum of the MDP that
  Q-learning interacts with. Unseen bin combinations at test time fall back to the last known state.
* **Heart-disease cleaning:** cholesterol = 0 means "not measured" at Switzerland/VA; a procedure whose values are
  all missing for a patient is an unavailable action (this is how "the hospital doesn't do fluoroscopy" enters E4a).

---

## Web demo

`docs/index.html` is **one self-contained file** (about 200 KB): page, trained agent and data are all inside, so it
works when opened straight from disk, sent by e-mail or served by GitHub Pages. It is an exploratory showcase, not
evidence for any conclusion. Three views (the address ends in `#play`, `#watch` or `#results`):

* **Beat the agent** — order tests (keys `1`–`0`) and diagnose (`B` / `M`) on the 114 held-out patients of one fold,
  and keep score against the agent. *Peek at the agent* shows what it would do in your position.
* **Watch the agent think** — step through the agent's episode (`S`, or `P` to play). At every step the page shows the
  agent's own probability for each test and for stopping, the move it takes (always the most probable one), a helper
  model's view of the evidence, and a trace of the episode.
* **Study results** — interactive charts of the study's patient-level results: the held-out cost–accuracy frontier,
  PPO minus confidence stopping per λ, who gets the extra tests when misses cost more, and the training-optimum
  versus held-out reference. Hover or tap a point for its numbers.

The agent runs in JavaScript and takes exactly the same actions as the Python agent (checked by
`tests/test_ppo_and_demo.py`). The page is built from `docs/src/demo.html` by `python -m experiments.export_demo`,
which inlines the data from `results/`; edit the source, not `docs/index.html`. The demo page was built with the help
of an AI assistant.

**Online:** GitHub Pages serves the `docs/` folder of `main`, so the demo is at
<https://parisarostaami.github.io/One-More-Test/>. In a fork, turn it on under *Settings → Pages → Deploy from a
branch → `main` / `/docs`*.

---

## Limitations

* Breast-cancer test costs are simulated (all ten measurements come from one image); the real-cost analysis on
  heart disease is exploratory. Three cost schemes are compared in the supplement.
* The datasets are small (569 and 920 patients) and retrospective. This is a methodological study, not a clinical tool.
* Heart-disease labels come from angiography at each hospital; disease prevalence differs sharply between sites
  (36% to 94%), so sensitivity and specificity are reported separately rather than accuracy alone.

---

## References

* Janisch, Pevný & Lisý (2019). Classification with costly features using deep reinforcement learning. *AAAI*.
* Janisch, Pevný & Lisý (2020). Classification with costly features as a sequential decision-making problem. *Machine Learning* 109.
* Yu et al. (2023). Deep reinforcement learning for cost-effective medical diagnosis. *ICLR*.
* Turney (1995). Cost-sensitive classification: empirical evaluation of a hybrid genetic decision tree induction algorithm. *JAIR* 2, 369–409.
* Detrano et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am. J. Cardiology* 64(5).
* Street, Wolberg & Mangasarian (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE* 1905.
* Huang & Ontañón (2022). A closer look at invalid action masking in policy gradient algorithms. *FLAIRS-35*.
* Schulman et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
* Raffin et al. (2021). Stable-Baselines3: reliable reinforcement learning implementations. *JMLR* 22(268).
* Towers et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.
* Sutton & Barto (2018). *Reinforcement Learning: An Introduction*, 2nd ed.
* Datasets: Wolberg et al. (1993), doi:10.24432/C5DW2B; Janosi et al. (1989), doi:10.24432/C52P4X (both CC BY 4.0).
