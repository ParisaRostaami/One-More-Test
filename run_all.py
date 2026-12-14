"""Reproduce the whole project with one command.

    python run_all.py              # full study (about 3 hours on 2 CPU cores without the cache)
    python run_all.py --core       # the reproducible core only: breast cancer E1, E2, E3,
                                   # patient-level analysis, figures (about 1 hour on 2 cores
                                   # without the cache, a few minutes with it)
    python run_all.py --quick      # smoke test, a few minutes, writes to results_quick/
    python run_all.py --jobs 4     # use 4 CPU cores for independent runs
    python run_all.py --only e2,figures

Steps: unit tests -> E1, E2, E3 -> patient-level analysis -> E4, E5 (exploratory)
       -> figures -> GIF -> web-demo data -> summary.
Trained agents are cached in results/cache/, so an interrupted run resumes.
If results/cache.zip exists (shipped with the project) it is unpacked first,
so figures and tables can be rebuilt without retraining anything.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = {"tests", "e1", "e2", "e3", "analysis", "figures", "summary"}
STEPS = [
    ("tests", ["-m", "pytest", "-q"]),
    ("e1", ["-m", "experiments.e1_frontier"]),
    ("e2", ["-m", "experiments.e2_exact_vs_learned"]),
    ("e3", ["-m", "experiments.e3_adaptive_caution"]),
    ("analysis", ["-m", "experiments.patient_analysis"]),
    ("e4", ["-m", "experiments.e4_robustness"]),
    ("e5", ["-m", "experiments.e5_ablations"]),
    ("figures", ["-m", "experiments.make_figures"]),
    ("gif", ["-m", "experiments.make_gif"]),
    ("demo", ["-m", "experiments.export_demo"]),
    ("summary", ["-m", "experiments.summarize"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test version of every step")
    ap.add_argument("--core", action="store_true", help="only the reproducible core (breast cancer, Q1 and Q2)")
    ap.add_argument("--jobs", type=int, default=2, help="parallel worker processes (default 2)")
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ",".join(s for s, _ in STEPS))
    args = ap.parse_args()

    env = os.environ.copy()
    env["OMT_QUICK"] = "1" if args.quick else "0"
    env["OMT_JOBS"] = str(args.jobs)
    env["OMT_CORE"] = "1" if args.core else "0"

    cache_zip, cache_dir = ROOT / "results" / "cache.zip", ROOT / "results" / "cache"
    if not args.quick and cache_zip.exists() and not cache_dir.exists():
        print(f"Unpacking {cache_zip.name} (trained agents) ...")
        with zipfile.ZipFile(cache_zip) as zf:
            zf.extractall(cache_dir)

    wanted = {s.strip() for s in args.only.split(",") if s.strip()} or (CORE if args.core else set())
    for name, cmd in STEPS:
        if wanted and name not in wanted:
            continue
        print(f"\n=== {name} {'(quick)' if args.quick else ''} ===", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, check=True)
        print(f"=== {name} done in {(time.time() - t0) / 60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
