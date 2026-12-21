# Analysis scripts

Run everything from the repository root.

## Test problems and Pyomo references

| Script | Output | Notes |
|---|---|---|
| `make_test_sets.py` | `test_sets_SML.pkl` (versioned) | 300 fixed problems: S 1-9, M 10-17, L 18-25 tasks, 100 each, with one saved noise draw per cost. Seed 2026. |
| `make_test_sets.py --seed 7 --out validation_sets_SML.pkl` | `validation_sets_SML.pkl` (16 MB, versioned) | Same sizes, other problems. Used by the hyperparameter search (`MultiCluster/tune.py`) and by the checkpoint selection (`MultiCluster/evaluate_checkpoints.py`). |
| `precompute_saimps.py` | `saimps_SML.pkl` (versioned) | SAIMPS (the re-optimised Pyomo reference) on the 300 problems, without margin and with budgets 10% tighter; no feasible plan = violation. |
| `precompute_pyomo_cache.py --workers 16` | `pyomo_cache_SML.pkl` (versioned) | The same reference without margin, as read by `MultiCluster/` at evaluation time. Compares its results with `saimps_SML.pkl`. |

`pyomo_cache_SML.pkl` depends on the problems, the noise, the margin and the
files of the solver (`Pyomo_model/`), comments included: after changing one of
them, run `precompute_pyomo_cache.py` again. Without a valid entry the environment solves the problem at evaluation
time: same results, slower.

## Single-agent experiments (`Combined_Reward`, `Delayed_Reward`)

1. Train: `RUN_SEED=<n> python -m Combined_Reward > ~/logs/final_combined_seed<n>.txt 2>&1`
   (and `Delayed_Reward` -> `final_delayed_seed<n>.txt`). The scripts below find
   the output directory of every run in these logs.
2. `analyze_final.py` - accuracy, violations and budget used on each test set;
   writes `analysis/final_results.csv`.
3. `plot_final.py` - figures in `OUTPUT/seed_plots/`.
4. `stats_final.py` - bootstrap over seeds and test problems, permutation tests,
   Holm correction.

`check_obs_bounds.py <package>` checks that the observations stay within the
declared observation space.

## Multi-cluster experiments

`plot_groups.py` - learning curves of the final tuned runs (10 seeds), in three
groups: IQL/VDN/QMIX, the two PPO critics, the sharing modes. Needs
`OUTPUT/MultiCluster/` and `OUTPUT_TUNE/best_hparams.json`. The tables and
figures for any other set of runs come from `python -m MultiCluster.analysis`.

The following scripts read the same runs after `python -m MultiCluster.evaluate_checkpoints`
has written a `checkpoint_eval.json` in each of them:

| Script | Content |
|---|---|
| `checkpoint_summary.py` | Table: end of training against the checkpoint selected on validation |
| `plot_checkpoint_selection.py` | The same comparison as a figure |
| `plot_selection_explained.py [ENV MODE]` | Selected checkpoint on the curve of every seed |
| `default_vs_tuned_ckpt.py` | Default against tuned hyperparameters, both within 32,000 episodes. Also needs `checkpoint_eval_32k.json` in the tuned runs |

`plot_peak.py` - test accuracy during training of the modes that peak early and
then decline. It needs only the training runs.
