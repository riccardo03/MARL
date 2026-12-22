"""
Do the RL4CC experiments give the same results as the weight averaging of
MultiClusterQ?

Pairs compared, per cluster environment (runs of run_rl4cc.sh):
  - federated: rl4cc-fed<K>_n4    vs  average-full<K>_n4  (same protocol);
  - gossip:    rl4cc-gossip<K>_n8 vs  average-ring<K>_n8  (RL4CC native
               gossip, one random neighbour, vs the deterministic ring);
  - gossip-average: rl4cc-gossip<K>-m2-avg_n8 vs average-ring<K>_n8 (each
               cluster and two random neighbours, vs the ring);
  - gossip-ring: rl4cc-gossip<K>-ring-m2_n8 vs average-ring<K>_n8 (RL4CC
               gossip on the ring, overwrite: the mean of the two adjacent
               clusters, without the cluster's own model, vs the ring);
  - gossip-ring-average: rl4cc-gossip<K>-ring-m2-avg_n8 vs average-ring<K>_n8
               (each cluster and both adjacent clusters: the same protocol).

Endpoints, one value per run:
  - eval:  evaluation min-accuracy on the test set (a violated workflow
           counts as 0), mean of the last ``--last-evals`` evaluations both
           runs have (the objective of MultiCluster/tune.py);
  - train: training min-accuracy (custom_metrics/train_min_accuracy_mean),
           mean over the last ``--train-fraction`` of the iterations.

Equivalence: TOST (two one-sided t-tests) on the difference RL4CC -
reference, paired by seed, with margin ``--margin`` (absolute min-accuracy):
the two are equivalent at level 0.05 if the 90% confidence interval of the
difference lies inside [-margin, +margin]. A plain t-test is reported as
well: "not different" alone would not show that the results are the same.
The unpaired (Welch) TOST is reported as a check, because the paired runs
follow different random streams after the first round.

Note on the eval endpoint: RL4CC evaluates inside a round, before the
aggregation, MultiClusterQ after the average of the same iteration; the
train endpoint does not depend on when the evaluation happens.

Usage (from the repository root):
    python -m MultiClusterRL4CC.compare
    python -m MultiClusterRL4CC.compare --tag tuned --margin 0.02
    python -m MultiClusterRL4CC.compare --tag tuned --reference-root OUTPUT
Output: <root>/MultiClusterRL4CC/comparison[_<tag>]/ (equivalence.csv,
equivalence.md, curves_<cluster_env>.png)
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from MultiCluster.analysis import COLORS, sample_std, style_axis  # noqa: E402

CLUSTER_ENVS = ("Combined_Reward", "Delayed_Reward")
# protocol: (reference mode, RL4CC mode, label)
PAIRS = {
    "federated": ("average-full", "rl4cc-fed",
                  "federated: RL4CC vs MultiClusterQ average-full"),
    "gossip": ("average-ring", "rl4cc-gossip",
               "gossip: RL4CC native vs MultiClusterQ average-ring"),
    "gossip-average": ("average-ring", "rl4cc-gossip-avg",
                       "gossip: RL4CC merge_strategy=average vs "
                       "MultiClusterQ average-ring"),
    "gossip-ring": ("average-ring", "rl4cc-gossip-ring",
                    "gossip: RL4CC ring overwrite vs "
                    "MultiClusterQ average-ring"),
    "gossip-ring-average": ("average-ring", "rl4cc-gossip-ring-avg",
                            "gossip: RL4CC ring merge_strategy=average vs "
                            "MultiClusterQ average-ring"),
}
RUN_PATTERN = re.compile(
    r"^(?P<mode>average-full|average-ring|rl4cc-fed|rl4cc-gossip)"
    r"(?P<interval>\d+)(?P<variant>(?:-ring)?(?:-m\d+)?(?:-avg)?)"
    r"(?P<tag>(?:-[a-z]+)?)"
    r"_n(?P<clusters>\d+)_seed(?P<seed>\d+)$"
)
PACKAGE_OF = {
    "average-full": "MultiCluster", "average-ring": "MultiCluster",
    "rl4cc-fed": "MultiClusterRL4CC", "rl4cc-gossip": "MultiClusterRL4CC",
    # rl4cc-gossip runs with --merge-strategy average
    "rl4cc-gossip-avg": "MultiClusterRL4CC",
    # rl4cc-gossip runs with --neighborhood ring (and --merge-strategy average)
    "rl4cc-gossip-ring": "MultiClusterRL4CC",
    "rl4cc-gossip-ring-avg": "MultiClusterRL4CC",
}
TRAIN_COLUMN = "custom_metrics/train_min_accuracy_mean"
ALPHA = 0.05


# ---------------------------------------------------------------------- #
# Reading the runs
# ---------------------------------------------------------------------- #
def find_runs(root: str, cluster_env: str, mode: str, tag: str) -> dict:
    """{(name without seed, clusters): {seed: latest output directory}}."""
    found = {}
    pattern = os.path.join(root, PACKAGE_OF[mode], cluster_env, "*")
    for run_dir in sorted(glob.glob(pattern)):
        match = RUN_PATTERN.match(os.path.basename(run_dir))
        if not match:
            continue
        ring = "-ring" if match["variant"].startswith("-ring") else ""
        average = "-avg" if match["variant"].endswith("-avg") else ""
        if match["mode"] + ring + average != mode:
            continue
        if match["tag"] != (f"-{tag}" if tag else ""):
            continue
        outputs = sorted(
            os.path.dirname(p)
            for p in glob.glob(os.path.join(run_dir, "*", "evaluations.json"))
        )
        if outputs:
            series = (os.path.basename(run_dir).rsplit("_seed", 1)[0],
                      int(match["clusters"]))
            found.setdefault(series, {})[int(match["seed"])] = outputs[-1]
    return found


def single_series(runs: dict, what: str):
    if not runs:
        return None, {}
    if len(runs) > 1:
        raise SystemExit(
            f"Several {what} series: {sorted(runs)}; keep one interval / "
            f"variant per output root"
        )
    (name, _), seeds = next(iter(runs.items()))
    return name, seeds


def load_evaluations(output_dir: str) -> pd.Series:
    """Mean evaluation min-accuracy, indexed by training iteration."""
    with open(os.path.join(output_dir, "evaluations.json")) as f:
        evaluations = json.load(f)["evaluations"]
    values = {
        e["after_training_iteration"]:
            float(np.mean(e["custom_metrics"]["min_accuracy_mean"]))
        for e in evaluations
    }
    return pd.Series(values).sort_index()


def load_training(output_dir: str) -> pd.DataFrame:
    progress = pd.read_csv(os.path.join(output_dir, "progress.csv"),
                           usecols=["training_iteration", TRAIN_COLUMN,
                                    "custom_metrics/episodes_total"])
    return progress.rename(columns={
        TRAIN_COLUMN: "train", "custom_metrics/episodes_total": "episodes",
    })


# ---------------------------------------------------------------------- #
# Statistics
# ---------------------------------------------------------------------- #
def tost_paired(diff: np.ndarray, margin: float) -> dict:
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    df = n - 1
    return _tost(mean, se, df, margin)


def tost_welch(x: np.ndarray, y: np.ndarray, margin: float) -> dict:
    vx, vy = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    se = float(np.sqrt(vx + vy))
    df = float((vx + vy) ** 2 / (
        vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)
    ))
    return _tost(float(np.mean(x) - np.mean(y)), se, df, margin)


def _tost(mean: float, se: float, df: float, margin: float) -> dict:
    if se == 0:
        inside = abs(mean) < margin
        return {"diff": mean, "ci_low": mean, "ci_high": mean,
                "p_tost": 0.0 if inside else 1.0,
                "p_ttest": 1.0 if mean == 0 else 0.0,
                "min_margin": abs(mean)}
    t_crit = stats.t.ppf(1 - ALPHA, df)
    p_lower = stats.t.sf((mean + margin) / se, df)   # H0: diff <= -margin
    p_upper = stats.t.cdf((mean - margin) / se, df)  # H0: diff >= +margin
    low, high = mean - t_crit * se, mean + t_crit * se
    return {
        "diff": mean, "ci_low": low, "ci_high": high,
        "p_tost": float(max(p_lower, p_upper)),
        "p_ttest": float(2 * stats.t.sf(abs(mean) / se, df)),
        # Smallest margin the data would establish equivalence for.
        "min_margin": float(max(abs(low), abs(high))),
    }


def verdict(test: dict) -> str:
    equivalent = test["p_tost"] < ALPHA
    different = test["p_ttest"] < ALPHA
    if equivalent and not different:
        return "equivalent"
    if equivalent:
        return "equivalent (difference smaller than the margin)"
    if different:
        return "different"
    return "inconclusive (more seeds needed)"


# ---------------------------------------------------------------------- #
# Comparison of one pair
# ---------------------------------------------------------------------- #
def compare_pair(args, cluster_env: str, protocol: str):
    ref_mode, rl4cc_mode, label = PAIRS[protocol]
    ref_name, ref_runs = single_series(
        find_runs(args.reference_root or args.root, cluster_env, ref_mode,
                  args.tag), ref_mode)
    rl4cc_name, rl4cc_runs = single_series(
        find_runs(args.root, cluster_env, rl4cc_mode, args.tag), rl4cc_mode)
    seeds = sorted(set(ref_runs) & set(rl4cc_runs))
    if len(seeds) < 2:
        print(f"[compare] {cluster_env} {protocol}: {len(seeds)} paired "
              f"seeds, skipped")
        return [], None

    evals = {
        side: {s: load_evaluations(runs[s]) for s in seeds}
        for side, runs in (("ref", ref_runs), ("rl4cc", rl4cc_runs))
    }
    trains = {
        side: {s: load_training(runs[s]) for s in seeds}
        for side, runs in (("ref", ref_runs), ("rl4cc", rl4cc_runs))
    }
    # Evaluations both runs of every seed have (RL4CC also evaluates at the
    # end of every round).
    common = sorted(set.intersection(*(
        set(evals[side][s].index) for side in evals for s in seeds
    )))
    last_iteration = min(
        int(trains[side][s]["training_iteration"].max())
        for side in trains for s in seeds
    )
    endpoints = {
        "eval": {
            side: np.array([
                evals[side][s].loc[common[-args.last_evals:]].mean()
                for s in seeds
            ]) for side in evals
        },
        "train": {
            side: np.array([
                train_tail(trains[side][s], last_iteration,
                           args.train_fraction)
                for s in seeds
            ]) for side in trains
        },
    }

    rows = []
    for endpoint, values in endpoints.items():
        ref, rl4cc = values["ref"], values["rl4cc"]
        paired = tost_paired(rl4cc - ref, args.margin)
        welch = tost_welch(rl4cc, ref, args.margin)
        rows.append({
            "cluster_env": cluster_env, "protocol": protocol,
            "reference": ref_name, "rl4cc": rl4cc_name,
            "endpoint": endpoint, "seeds": len(seeds),
            "at_iteration": (common[-1] if endpoint == "eval"
                             else last_iteration),
            "ref_mean": ref.mean(), "ref_std": sample_std(ref),
            "rl4cc_mean": rl4cc.mean(), "rl4cc_std": sample_std(rl4cc),
            "diff": paired["diff"],
            "ci90_low": paired["ci_low"], "ci90_high": paired["ci_high"],
            "p_tost": paired["p_tost"], "p_ttest": paired["p_ttest"],
            "min_margin": paired["min_margin"],
            "verdict": verdict(paired),
            "welch_p_tost": welch["p_tost"],
            "welch_verdict": verdict(welch),
        })
    curves = {"label": label, "seeds": seeds, "evals": evals,
              "trains": trains, "common": common,
              "names": {"ref": ref_name, "rl4cc": rl4cc_name}}
    return rows, curves


def train_tail(train: pd.DataFrame, last_iteration: int,
               fraction: float) -> float:
    train = train[train["training_iteration"] <= last_iteration]
    start = last_iteration * (1 - fraction)
    return float(train.loc[train["training_iteration"] > start,
                           "train"].mean())


# ---------------------------------------------------------------------- #
# Figures and report
# ---------------------------------------------------------------------- #
def plot_env(cluster_env: str, pair_curves: dict, path: str,
             smoothing: int):
    protocols = [p for p in PAIRS if pair_curves.get(p)]
    fig, axes = plt.subplots(len(protocols), 2, squeeze=False,
                             figsize=(12, 4 * len(protocols)))
    for row, protocol in zip(axes, protocols):
        curves = pair_curves[protocol]
        for color, side in zip(COLORS, ("ref", "rl4cc")):
            seeds = curves["seeds"]
            # Evaluation on the common grid.
            iterations = curves["common"]
            values = np.stack([
                curves["evals"][side][s].loc[iterations].to_numpy()
                for s in seeds
            ])
            episodes = _episodes(curves["trains"][side][seeds[0]], iterations)
            _band(row[0], episodes, values, color, curves["names"][side])
            # Training, smoothed, on the common prefix.
            frames = [curves["trains"][side][s] for s in seeds]
            length = min(len(f) for f in frames)
            values = np.stack([
                f["train"].rolling(smoothing, min_periods=1).mean()
                .to_numpy()[:length] for f in frames
            ])
            _band(row[1], frames[0]["episodes"].to_numpy()[:length], values,
                  color, curves["names"][side])
        style_axis(row[0], f"{curves['label']}\nevaluation min-accuracy",
                   "training episodes")
        style_axis(row[1], "training min-accuracy (smoothed)",
                   "training episodes")
        row[0].legend(frameon=False, fontsize=9)
    fig.suptitle(cluster_env, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _episodes(train: pd.DataFrame, iterations) -> np.ndarray:
    by_iteration = train.set_index("training_iteration")["episodes"]
    return by_iteration.reindex(iterations).to_numpy()


def _band(ax, x, values, color, label):
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(values) > 1 else 0 * mean
    ax.plot(x, mean, color=color, linewidth=1.8, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15,
                    linewidth=0)


def write_report(table: pd.DataFrame, args, out_dir: str):
    table.to_csv(os.path.join(out_dir, "equivalence.csv"), index=False)
    lines = [
        f"# RL4CC vs MultiClusterQ averaging{f' ({args.tag})' if args.tag else ''}",
        "",
        f"Paired TOST, margin ±{args.margin:g} min-accuracy, alpha {ALPHA}: "
        f"equivalent if the 90% CI of RL4CC − reference lies inside the "
        f"margin. `min margin`: smallest margin these runs would establish "
        f"equivalence for.",
        "",
        "| env | protocol | endpoint | seeds | reference | RL4CC | "
        "diff [90% CI] | p TOST | p t-test | min margin | verdict | "
        "Welch verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.cluster_env} | {r.protocol} | {r.endpoint} | {r.seeds} | "
            f"{r.ref_mean:.4f} ± {r.ref_std:.4f} | "
            f"{r.rl4cc_mean:.4f} ± {r.rl4cc_std:.4f} | "
            f"{r.diff:+.4f} [{r.ci90_low:+.4f}, {r.ci90_high:+.4f}] | "
            f"{r.p_tost:.3f} | {r.p_ttest:.3f} | {r.min_margin:.4f} | "
            f"{r.verdict} | {r.welch_verdict} |"
        )
    with open(os.path.join(out_dir, "equivalence.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="OUTPUT_RL4CC",
                        help="output root of run_rl4cc.sh")
    parser.add_argument("--reference-root", default=None,
                        help="output root of the MultiClusterQ runs "
                             "(default: --root), e.g. OUTPUT for the runs "
                             "of the final training")
    parser.add_argument("--cluster-env", nargs="+", default=CLUSTER_ENVS)
    parser.add_argument("--tag", default=None,
                        help="e.g. tuned: runs trained with --best-hparams")
    parser.add_argument("--margin", type=float, default=0.02,
                        help="equivalence margin, absolute min-accuracy")
    parser.add_argument("--last-evals", type=int, default=2)
    parser.add_argument("--train-fraction", type=float, default=0.1)
    parser.add_argument("--smoothing", type=int, default=50,
                        help="iterations of the training-curve smoothing")
    args = parser.parse_args()

    out_dir = os.path.join(
        args.root, "MultiClusterRL4CC",
        "comparison" + (f"_{args.tag}" if args.tag else "")
    )
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for cluster_env in args.cluster_env:
        pair_curves = {}
        for protocol in PAIRS:
            pair_rows, curves = compare_pair(args, cluster_env, protocol)
            rows += pair_rows
            pair_curves[protocol] = curves
        if any(pair_curves.values()):
            plot_env(cluster_env, pair_curves,
                     os.path.join(out_dir, f"curves_{cluster_env}.png"),
                     args.smoothing)
    if not rows:
        raise SystemExit(f"No paired runs under {args.root}")
    write_report(pd.DataFrame(rows), args, out_dir)
    print(f"\nOutput: {out_dir}")


if __name__ == "__main__":
    main()
