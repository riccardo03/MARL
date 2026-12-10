"""
Summary of MultiCluster/evaluate_checkpoints.py over the final tuned runs:
per cluster environment and mode, the test min-accuracy and violation rate
at the end of training and at the checkpoint selected on validation (mean
and sd over the 10 seeds), and the selected episodes (per seed).

Usage (from the repository root):
    .venv/bin/python analysis/checkpoint_summary.py
Output: printed table, and OUTPUT/MultiCluster/plots/groups/
        checkpoint_summary.json
"""
import glob
import json
import os

import numpy as np

import plot_groups as p

rows = []
for env in p.ENVS:
    for _, modes in p.GROUPS.values():
        for mode in modes:
            prefix = p.RUN.get(env, {}).get(mode, f"{mode}-tuned_n4")
            res = []
            for seed in p.SEEDS:
                f = glob.glob(os.path.join(p.RUNS, env, f"{prefix}_seed{seed}",
                                           "*", "checkpoint_eval.json"))
                if f:
                    res.append(json.load(open(f[0])))
            if not res:
                continue
            row = {"env": env, "mode": mode, "n": len(res),
                   "selected_episodes": [r["selected"]["episodes"] for r in res]}
            for which in ("last", "selected"):
                for metric in ("min_accuracy_mean", "violation_rate"):
                    v = np.array([r[f"test_{which}"][metric] for r in res])
                    row[f"{which}_{metric}"] = float(v.mean())
                    row[f"{which}_{metric}_sd"] = float(v.std(ddof=1)) \
                        if len(v) > 1 else 0.0
            row["pyomo"] = float(np.mean(
                [r["test_last"]["pyomo_min_accuracy_mean"] for r in res]))
            rows.append(row)

print(f"{'env':9}{'mode':14}{'n':>3}  {'end acc':>13} {'viol':>6}   "
      f"{'selected acc':>13} {'viol':>6}   {'gain':>6}  selected (k ep.)")
for r in rows:
    print(f"{r['env'][:8]:9}{r['mode']:14}{r['n']:>3}  "
          f"{r['last_min_accuracy_mean']:.3f} ± {r['last_min_accuracy_mean_sd']:.3f} "
          f"{100 * r['last_violation_rate']:5.1f}%   "
          f"{r['selected_min_accuracy_mean']:.3f} ± {r['selected_min_accuracy_mean_sd']:.3f} "
          f"{100 * r['selected_violation_rate']:5.1f}%   "
          f"{r['selected_min_accuracy_mean'] - r['last_min_accuracy_mean']:+.3f}  "
          f"{sorted(e // 1000 for e in r['selected_episodes'])}")
os.makedirs(p.OUT, exist_ok=True)
with open(os.path.join(p.OUT, "checkpoint_summary.json"), "w") as f:
    json.dump(rows, f, indent=2)
