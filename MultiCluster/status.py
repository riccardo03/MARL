"""
Progress of the runs launched by run_multicluster.sh: for every run (latest
output directory only) the current iteration, the mean time per iteration
(evaluations included) and the estimated time left.

Usage (from the repository root):
    python -m MultiCluster.status --clusters 4 --iterations 8000
"""
import argparse
import glob
import json
import os
import time

# Same as run_multicluster.sh: PPO runs have 1/4 of the iterations.
PPO_SCALE = 4


def main():
    parser = argparse.ArgumentParser(description="Multi-cluster run progress")
    parser.add_argument("--cluster-env", default="Combined_Reward")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=8000,
                        help="MultiClusterQ iterations (PPO: 1/4)")
    args = parser.parse_args()

    root = os.path.join("OUTPUT", "MultiCluster", args.cluster_env)
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(root, f"*_n{args.clusters}_*"))):
        outputs = sorted(glob.glob(os.path.join(run_dir, "*", "exp_progress.json")))
        if not outputs:
            continue
        with open(outputs[-1]) as f:
            progress = json.load(f)
        name = os.path.basename(run_dir)
        total = args.iterations // (PPO_SCALE if name.startswith("ppo") else 1)
        done = progress["last_iteration"]
        per_iter = progress["avg_time_per_iter_s"]
        left_h = max(total - done, 0) * per_iter / 3600
        age_min = (time.time() - os.path.getmtime(outputs[-1])) / 60
        rows.append((name, done, total, per_iter, left_h, age_min))

    print(f"{'run':<28}{'iteration':>16}{'s/it':>8}{'left [h]':>10}"
          f"{'updated [min ago]':>19}")
    for name, done, total, per_iter, left_h, age_min in rows:
        print(f"{name:<28}{done:>9}/{total:<6}{per_iter:>8.2f}{left_h:>10.1f}"
              f"{age_min:>19.1f}")
    if rows:
        print(f"\nslowest run: {max(r[4] for r in rows):.1f} h left")


if __name__ == "__main__":
    main()
