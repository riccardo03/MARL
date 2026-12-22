"""
Compare the modes of MultiClusterQ and MultiClusterPPO.

Reads every run in OUTPUT/MultiCluster/<cluster_env>/ with the given number of
clusters and writes to OUTPUT/MultiCluster/<cluster_env>/analysis/:
  - training_curves.png:   training min-accuracy, violation rate and return
                           per cluster vs episodes (mean +- std over seeds);
  - evaluation_curves.png: greedy evaluation on the fixed test set, with the
                           Pyomo reference;
  - *_ppo.png:             the same figures for MultiClusterPPO (separate vs
                           shared critic), with IQL as a gray reference;
  - *_params_variants.png: "params" vs its diagnostic variants (larger
                           replay buffer, Double DQN, episode-wide done
                           flag), on the episodes all of them reached;
  - convergence.csv:       per mode, episodes needed by each agent to reach
                           the target accuracy, and final evaluation results.

Convergence target: ``--target-fraction`` of the final smoothed training
min-accuracy of the "none" (IQL) baseline. An agent converges at the first
episode where its own smoothed min-accuracy reaches the target.

Runs with a tag in their name (e.g. ``none-tuned_n4_seed28``, trained with
--hparams or --best-hparams) are read only with ``--tag tuned``; their
figures go to ``analysis_tuned/``. The "average" modes may use any interval
(average-full10, average-ring5, ...): one series per topology.

Usage (from the repository root):
    python -m MultiCluster.analysis --cluster-env Combined_Reward --clusters 4
    python -m MultiCluster.analysis --cluster-env Delayed_Reward --tag tuned \
        --clusters 4 8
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

# Fixed order: it gives every mode its color.
Q_MODES = [
    "none", "params", "buffer", "average-full", "average-ring", "vdn", "qmix",
]
PPO_MODES = ["ppo-separate", "ppo-shared"]
MODES = Q_MODES + PPO_MODES
LABELS = {
    "none": "none (IQL)",
    "params": "shared network",
    "buffer": "shared buffer",
    "average-full": "average, federated",
    "average-ring": "average, gossip ring",
    "vdn": "VDN mixer",
    "qmix": "QMIX mixer",
    "ppo-separate": "PPO, separate critics",
    "ppo-shared": "PPO, shared critic",
    "params-buf400k": "shared network, 400k replay buffer",
    "params-ddqn": "shared network, Double DQN",
    "params-nocdone": "shared network, episode-wide done",
}
# Diagnostic variants of "params" (run with --replay-capacity, --double-q,
# --no-mask-inactive-agents); "params" itself is the first, reference series.
VARIANT_MODES = ["params", "params-buf400k", "params-ddqn", "params-nocdone"]
# Color of the n-th mode of a figure.
COLORS = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
    "#6250d6",
]
TEXT = "#52514e"
GRID = "#e4e3df"
PYOMO_COLOR = "#0b0b0b"
REFERENCE_COLOR = "#8c8b86"  # baseline of another algorithm, not a series
# One entry per figure: (file suffix, modes, reference mode drawn in gray, cut
# every series to the episodes reached by the shortest one).
FIGURES = [
    ("", Q_MODES, None, False),
    ("_ppo", PPO_MODES, "none", False),
    ("_params_variants", VARIANT_MODES, None, True),
]

TRAIN_PREFIX = "custom_metrics/train_"
RUN_PATTERN = re.compile(r"^(?P<mode>.+)_n(?P<clusters>\d+)_seed(?P<seed>\d+)$")
# average-<topology><interval>: one series per topology.
AVERAGE_PATTERN = re.compile(r"^(?P<key>average-(?:full|ring))(?P<interval>\d+)$")
KNOWN_TAGS = ("tuned",)
# Series key -> (run name, number of clusters), filled by find_runs.
RUN_INFO = {}


def find_runs(root: str, clusters: set, tag: str = None) -> dict:
    """
    Map series key -> {seed: latest output directory of that run}. With a
    tag, only the runs named <mode>-<tag>_n..., without it only untagged runs.
    """
    runs = {}
    for run_dir in sorted(glob.glob(os.path.join(root, "*"))):
        match = RUN_PATTERN.match(os.path.basename(run_dir))
        if not match or int(match["clusters"]) not in clusters:
            continue
        name, n = match["mode"], int(match["clusters"])
        if tag:
            if not name.endswith(f"-{tag}"):
                continue
            name = name[:-len(tag) - 1]
        elif any(name.endswith(f"-{t}") for t in KNOWN_TAGS):
            continue
        average = AVERAGE_PATTERN.match(name)
        key = average["key"] if average else name
        if RUN_INFO.get(key, (name, n)) != (name, n):
            raise SystemExit(
                f"Two runs for one series: {RUN_INFO[key]} and {(name, n)}; "
                f"pass a single --clusters value"
            )
        RUN_INFO[key] = (name, n)
        outputs = sorted(glob.glob(os.path.join(run_dir, "*", "progress.csv")))
        if outputs:
            runs.setdefault(key, {})[int(match["seed"])] = (
                os.path.dirname(outputs[-1])
            )
    return runs


def load_training(output_dir: str, smoothing: int) -> pd.DataFrame:
    progress = pd.read_csv(output_dir + "/progress.csv")
    columns = [c for c in progress.columns if c.startswith(TRAIN_PREFIX)]
    curves = (
        progress[columns]
        .rename(columns=lambda c: c[len(TRAIN_PREFIX):])
        # Full windows only: a few lucky early episodes must not count as
        # convergence.
        .rolling(smoothing, min_periods=smoothing)
        .mean()
    )
    curves["episodes"] = progress["custom_metrics/episodes_total"]
    curves["time_s"] = progress["time_total_s"]
    return curves


def load_evaluations(output_dir: str,
                     episodes_per_iteration: float) -> pd.DataFrame:
    """Evaluation results; empty if the run has not been evaluated yet."""
    path = output_dir + "/evaluations.json"
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as f:
        evaluations = json.load(f)["evaluations"]
    rows = []
    for evaluation in evaluations:
        metrics = evaluation["custom_metrics"]
        rows.append({
            "iteration": evaluation["after_training_iteration"],
            # The algorithms collect different numbers of episodes per
            # iteration: compare them on training episodes.
            "episodes": (
                evaluation["after_training_iteration"]
                * episodes_per_iteration
            ),
            "min_accuracy": np.mean(metrics["min_accuracy_mean"]),
            "violation_rate": np.mean(metrics["violation_rate"]),
            "pyomo_min_accuracy": np.mean(metrics["pyomo_min_accuracy_mean"]),
            "pyomo_violation_rate": np.mean(metrics["pyomo_violation_rate"]),
        })
    return pd.DataFrame(rows)


def seed_band(frames: list, x: str, y: str):
    """Mean and sample std over seeds, on the common prefix of the runs."""
    length = min(len(f) for f in frames)
    values = np.stack([f[y].to_numpy()[:length] for f in frames])
    mean = values.mean(axis=0)
    # ddof=1: the seeds are a sample of all the possible ones. The sample std
    # is undefined (NaN) with a single seed: no band in that case.
    std = (
        values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    )
    return frames[0][x].to_numpy()[:length], mean, std


def sample_std(values) -> float:
    """Sample std of the finite values; NaN if there are fewer than two."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.std(values, ddof=1) if len(values) > 1 else np.nan


def style_axis(ax, title: str, xlabel: str):
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_band(ax, frames: list, x: str, y: str, color: str, label: str,
              **kwargs):
    x, mean, std = seed_band(frames, x, y)
    ax.plot(x, mean, color=color, linewidth=2, label=label, **kwargs)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15,
                    linewidth=0)


def legend_label(mode: str) -> str:
    """
    Name of a mode in the legend, with its averaging interval and, if it
    differs from the baseline, its number of clusters.
    """
    name, n = RUN_INFO.get(mode, (mode, None))
    details = []
    average = AVERAGE_PATTERN.match(name)
    if average:
        details.append(f"interval {average['interval']}")
    usual = RUN_INFO.get("none", (None, n))[1]
    if n is not None and n != usual:
        details.append(f"{n} clusters")
    return LABELS[mode] + (f" ({', '.join(details)})" if details else "")


def series(modes: list, reference: str, available: dict):
    """(mode, color, label, line style) of every mode with data."""
    out = [
        (mode, color, legend_label(mode), "-")
        for mode, color in zip(modes, COLORS) if mode in available
    ]
    if reference in available:
        out.append((reference, REFERENCE_COLOR,
                    f"{legend_label(reference)} (reference)", ":"))
    return out


def plot_training(training: dict, modes: list, reference: str,
                  out_path: str):
    panels = [
        ("min_accuracy_mean", "Min-accuracy per workflow (violation = 0)"),
        ("violation_rate", "Violation rate"),
        ("return_mean", "Return per cluster"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, panels):
        for mode, color, label, style in series(modes, reference, training):
            plot_band(ax, training[mode], "episodes", metric, color, label,
                      linestyle=style)
        style_axis(ax, title, "training episodes (per cluster)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center",
               ncol=len(labels), frameon=False, labelcolor=TEXT)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_evaluation(evaluation: dict, modes: list, reference: str,
                    out_path: str):
    panels = [
        ("min_accuracy", "pyomo_min_accuracy",
         "Evaluation min-accuracy (test set)"),
        ("violation_rate", "pyomo_violation_rate",
         "Evaluation violation rate (test set)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, (metric, pyomo_metric, title) in zip(axes, panels):
        for mode, color, label, style in series(modes, reference, evaluation):
            plot_band(ax, evaluation[mode], "episodes", metric, color, label,
                      linestyle=style, marker="o", markersize=4)
        # The test set is the same for every mode: one Pyomo reference, from
        # the baseline when present (a different number of clusters samples
        # slightly different problems).
        ref = evaluation.get("none") or next(iter(evaluation.values()))
        pyomo = ref[0][pyomo_metric].mean()
        ax.axhline(pyomo, color=PYOMO_COLOR, linewidth=1.2,
                   linestyle="--", label="Pyomo (re-optimised)")
        style_axis(ax, title, "training episodes (per cluster)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center",
               ncol=4, frameon=False, labelcolor=TEXT)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def episodes_to_target(curves: pd.DataFrame, column: str, target: float):
    """Episodes and seconds at which a curve reaches the target (or NaN)."""
    reached = curves.index[curves[column] >= target]
    if len(reached) == 0:
        return np.nan, np.nan
    first = reached[0]
    return curves.loc[first, "episodes"], curves.loc[first, "time_s"]


def convergence_table(training: dict, evaluation: dict,
                      target_fraction: float) -> tuple:
    """Convergence and final evaluation of every mode, and the target used."""
    baseline_final = np.mean([
        curves["min_accuracy_mean"].iloc[-max(1, len(curves) // 20):].mean()
        for curves in training["none"]
    ])
    target = target_fraction * baseline_final
    rows = []
    for mode in MODES:
        if mode not in training:
            continue
        clusters = RUN_INFO[mode][1]
        per_agent = [
            episodes_to_target(curves, f"cluster_{k}_min_accuracy", target)
            for curves in training[mode]
            for k in range(clusters)
        ]
        episodes = np.array([e for e, _ in per_agent], dtype=float)
        seconds = np.array([s for _, s in per_agent], dtype=float)
        # The agents of one run are not independent: average them first, so
        # that the std is over seeds. Agents that did not converge are skipped.
        episodes_per_seed = pd.DataFrame(
            episodes.reshape(-1, clusters)
        ).mean(axis=1)
        final = [frame.iloc[-1] for frame in evaluation.get(mode, [])]
        if not final:  # not evaluated yet
            final = [pd.Series({"min_accuracy": np.nan,
                                "violation_rate": np.nan, "iteration": 0})]
        rows.append({
            "mode": RUN_INFO[mode][0],
            "clusters": clusters,
            "seeds": len(training[mode]),
            "agents_converged": f"{np.isfinite(episodes).sum()}/{len(episodes)}",
            "episodes_to_target_mean": np.nanmean(episodes),
            "episodes_to_target_std": sample_std(episodes_per_seed),
            "time_to_target_s_mean": np.nanmean(seconds),
            "final_eval_min_accuracy_mean": np.mean(
                [f["min_accuracy"] for f in final]),
            "final_eval_min_accuracy_std": sample_std(
                [f["min_accuracy"] for f in final]),
            "final_eval_violation_rate_mean": np.mean(
                [f["violation_rate"] for f in final]),
            "final_eval_iteration": int(min(f["iteration"] for f in final)),
        })
    return pd.DataFrame(rows), target


def main():
    parser = argparse.ArgumentParser(description="Compare the multi-cluster modes")
    parser.add_argument("--cluster-env", default="Combined_Reward")
    parser.add_argument("--clusters", type=int, nargs="+", default=[4],
                        help="cluster counts to read (e.g. 4 8 when the gossip "
                             "ring ran with 8 clusters)")
    parser.add_argument("--tag", default=None, choices=KNOWN_TAGS,
                        help="read only the runs with this tag (e.g. tuned)")
    parser.add_argument("--smoothing", type=int, default=100,
                        help="rolling window on training curves (iterations)")
    parser.add_argument("--target-fraction", type=float, default=0.95)
    args = parser.parse_args()

    root = os.path.join("OUTPUT", "MultiCluster", args.cluster_env)
    runs = find_runs(root, set(args.clusters), args.tag)
    if "none" not in runs:
        raise SystemExit(f"No 'none' (IQL) baseline run found in {root}")
    training = {
        mode: [load_training(d, args.smoothing) for d in seeds.values()]
        for mode, seeds in runs.items()
    }
    evaluation = {}
    for mode, seeds in runs.items():
        frames = [
            load_evaluations(d, curves["episodes"].iloc[-1] / len(curves))
            for d, curves in zip(seeds.values(), training[mode])
        ]
        frames = [frame for frame in frames if not frame.empty]
        if frames:
            evaluation[mode] = frames

    out_dir = os.path.join(
        root, f"analysis_{args.tag}" if args.tag else "analysis"
    )
    os.makedirs(out_dir, exist_ok=True)
    for suffix, modes, reference, same_range in FIGURES:
        present = [mode for mode in modes if mode in training]
        # A figure with only its first series (e.g. "params" without any
        # variant) compares nothing.
        if len(present) < (2 if same_range else 1):
            continue
        fig_training, fig_evaluation = training, evaluation
        if same_range:
            last = min(
                curves["episodes"].iloc[-1]
                for mode in present for curves in training[mode]
            )
            fig_training = {
                mode: [c[c["episodes"] <= last] for c in training[mode]]
                for mode in present
            }
            fig_evaluation = {
                mode: [e[e["episodes"] <= last] for e in evaluation[mode]]
                for mode in present if mode in evaluation
            }
        plot_training(fig_training, modes, reference, os.path.join(
            out_dir, f"training_curves{suffix}.png"))
        if any(mode in fig_evaluation for mode in modes):
            plot_evaluation(fig_evaluation, modes, reference, os.path.join(
                out_dir, f"evaluation_curves{suffix}.png"))
    table, target = convergence_table(
        training, evaluation, args.target_fraction
    )
    table.to_csv(os.path.join(out_dir, "convergence.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"Target min-accuracy: {target:.4f} "
          f"({args.target_fraction:.0%} of the final IQL value)\n")
    print(table.round(4).to_string(index=False))
    print(f"\nFigures and table in {out_dir}")


if __name__ == "__main__":
    main()
