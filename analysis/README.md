# Analysis scripts

Pipeline for the final experiments (fixed S/M/L test sets, ±10% noise). Run from the repo root.

1. `make_test_sets.py` - creates `test_sets_SML.pkl`: 300 test problems (S 1-9, M 10-17, L 18-25 tasks, 100 each) with one saved noise draw per cost. Seed 2026, already in the repo.
2. `precompute_saimps.py` - solves SAIMPS once on the 300 problems, without margin and with the 10% margin (budget 10% tighter; no feasible plan = violation), and saves `saimps_SML.pkl`. Already in the repo.
3. Training runs: `RUN_SEED=<n> python -m Combined_Reward` / `Delayed_Reward`, logs in `~/logs/final_<package>_seed<n>.txt`; the final evaluation uses `test_sets_SML.pkl`.
4. `analyze_final.py` - tables (accuracy, violations, budget used) per test set, mean over seeds; uses `saimps_SML.pkl` for SAIMPS + 10% when present. Writes `final_results.csv`.
5. `plot_final.py` - figures in `OUTPUT/seed_plots/`.
6. `stats_final.py` - statistical tests (bootstrap over seeds and test problems, Holm correction).

`check_obs_bounds.py` - checks that the observations stay within the declared observation space.

Paths assume the srv20 setup (`~/logs`, `OUTPUT/`). Older experiment scripts (early October) were removed; they are still in the git history.
