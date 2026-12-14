# Pilot scripts

The two stand-alone checks run before the proposal was written. Their numbers
appear in the proposal (`proposal/`). They are kept as they were, for the
record; the full, tested implementation lives in `onemoretest/`.

| Script | What it checks | Runtime |
|---|---|---|
| `pilot_wdbc.py` | accuracy of a fixed cheap panel (first k of 10 tests) vs. all 10 | ~10 s |
| `pilot_tabular.py [seed]` | exact dynamic programming vs. tabular Q-learning on the reduced problem | ~40 s |

Run from the repository root, e.g. `python pilots/pilot_tabular.py 0`.
