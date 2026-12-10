"""
Curves of the validation runs of the hyperparameter search (tune.py), in the
style of MultiCluster/analysis.py.

Reads OUTPUT_TUNE/validation_runs.csv (one row per validation run) and
OUTPUT_TUNE/summary.csv (the configuration chosen for every study) and writes
to OUTPUT_TUNE/analysis/<cluster_env>/:
  - evaluation_curves.png / _ppo.png: greedy evaluation on the validation
    problems of the chosen configuration of every mode (mean +- std over the
    validation seeds; no Pyomo reference: the runs were evaluated without it);
  - training_curves.png / _ppo.png:   training min-accuracy, violation rate
    and return per cluster;
  - tuned_vs_default.png:             one panel per mode, evaluation
    min-accuracy of the chosen configuration and of the default one.

Usage (from the repository root):
    python -m MultiCluster.plot_validation
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import (  # noqa: E402
    COLORS, REFERENCE_COLOR, TEXT, TRAIN_PREFIX, plot_band, style_axis,
)

Q_MODES = ["none", "params", "buffer", "average-full", "average-ring", "vdn",
           "qmix"]
PPO_MODES = ["ppo-separate", "ppo-shared"]
MODES = Q_MODES + PPO_MODES
LABELS = {
    "none": "none (IQL)",
    "params": "shared network",
    "buffer": "shared buffer",
    "average-full": "average, federated",
    "average-ring": "average, gossip ring (8 clusters)",
    "vdn": "VDN mixer",
    "qmix": "QMIX mixer",
    "ppo-separate": "PPO, separate critics",
    "ppo-shared": "PPO, shared critic",
}
# Training curves: rolling mean over about this many episodes, whatever the
# episodes per iteration of the configuration.
SMOOTHING_EPISODES = 400


def output_dir(logdir: str) -> str:
    """Latest experiment directory (the one with progress.csv) of a run."""
    found = sorted(glob.glob(os.path.join(logdir, "*", "progress.csv")))
    return os.path.dirname(found[-1]) if found else ""


def load_run(logdir: str):
    """(training curves, evaluation curves) of one run, or None."""
    out = output_dir(logdir)
    if not out:
        return None
    progress = pd.read_csv(os.path.join(out, "progress.csv"))
    episodes = progress["custom_metrics/episodes_total"]
    per_iteration = episodes.iloc[-1] / len(progress)
    window = max(5, int(round(SMOOTHING_EPISODES / per_iteration)))
    columns = [c for c in progress.columns if c.startswith(TRAIN_PREFIX)]
    training = (progress[columns]
                .rename(columns=lambda c: c[len(TRAIN_PREFIX):])
                .rolling(window, min_periods=window).mean())
    training["episodes"] = episodes
    rows = []
    path = os.path.join(out, "evaluations.json")
    if os.path.exists(path):
        for evaluation in pd.read_json(path)["evaluations"]:
            metrics = evaluation["custom_metrics"]
            rows.append({
                "episodes": evaluation["after_training_iteration"]
                * per_iteration,
                "min_accuracy": np.mean(metrics["min_accuracy_mean"]),
                "violation_rate": np.mean(metrics["violation_rate"]),
            })
    return training, pd.DataFrame(rows)


def load(tune_root: str, cluster_env: str):
    """{mode: {"tuned": [runs], "default": [runs], "label": chosen label}}."""
    runs = pd.read_csv(os.path.join(tune_root, "validation_runs.csv"))
    runs = runs[(runs["cluster_env"] == cluster_env)
                & (runs["status"] == "complete")]
    summary = pd.read_csv(os.path.join(tune_root, "summary.csv"))
    summary = summary[summary["cluster_env"] == cluster_env]
    data = {}
    for _, row in summary.iterrows():
        mode, chosen = row["mode"], row["chosen"].split()[0]
        mode_runs = runs[runs["mode"] == mode]
        is_default = (mode_runs["label"] == "default") | (
            mode_runs["is_default"].astype(str) == "True")
        groups = {"tuned": mode_runs[mode_runs["label"] == chosen],
                  "default": mode_runs[is_default]}
        data[mode] = {"label": chosen}
        for key, group in groups.items():
            loaded = [load_run(d) for d in group.sort_values("seed")["logdir"]]
            data[mode][key] = [r for r in loaded if r is not None]
    return data


def legend_below(fig, axes, ncol):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol,
               frameon=False, labelcolor=TEXT)


def series(modes, reference, data):
    out = [(m, c, LABELS[m], "-") for m, c in zip(modes, COLORS)
           if data.get(m, {}).get("tuned")]
    if reference and data.get(reference, {}).get("tuned"):
        out.append((reference, REFERENCE_COLOR,
                    f"{LABELS[reference]} (reference)", ":"))
    return out


def plot_evaluation(data, modes, reference, path):
    panels = [("min_accuracy", "Evaluation min-accuracy (validation set)"),
              ("violation_rate", "Evaluation violation rate (validation set)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, panels):
        for mode, color, label, style in series(modes, reference, data):
            frames = [e for _, e in data[mode]["tuned"] if not e.empty]
            plot_band(ax, frames, "episodes", metric, color, label,
                      linestyle=style, marker="o", markersize=4)
        style_axis(ax, title, "training episodes (per cluster)")
    legend_below(fig, axes, 4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(data, modes, reference, path):
    panels = [("min_accuracy_mean", "Min-accuracy per workflow (violation = 0)"),
              ("violation_rate", "Violation rate"),
              ("return_mean", "Return per cluster")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, panels):
        for mode, color, label, style in series(modes, reference, data):
            frames = [t for t, _ in data[mode]["tuned"]]
            plot_band(ax, frames, "episodes", metric, color, label,
                      linestyle=style)
        style_axis(ax, title, "training episodes (per cluster)")
    legend_below(fig, axes, 5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tuned_vs_default(data, cluster_env, path):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (mode, color) in zip(axes.flat, zip(MODES, COLORS + COLORS)):
        entry = data.get(mode, {})
        for key, col, style, name in (
                ("default", REFERENCE_COLOR, "--", "default"),
                ("tuned", color, "-", f"tuned ({entry.get('label', '')})")):
            frames = [e for _, e in entry.get(key, []) if not e.empty]
            if frames:
                plot_band(ax, frames, "episodes", "min_accuracy", col,
                          f"{name}, {len(frames)} seeds", linestyle=style,
                          marker="o", markersize=3)
        style_axis(ax, LABELS[mode], "training episodes (per cluster)"
                   if ax in axes[-1] else "")
        ax.legend(loc="center right", frameon=False, fontsize=8,
                  labelcolor=TEXT)
    fig.suptitle(f"{cluster_env}: evaluation min-accuracy on the validation "
                 "set, tuned vs default (mean ± std over seeds)",
                 x=0.01, ha="left", fontsize=12, color="#0b0b0b")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--tune-root", default="OUTPUT_TUNE")
    args = parser.parse_args()
    for cluster_env in ("Combined_Reward", "Delayed_Reward"):
        data = load(args.tune_root, cluster_env)
        out = os.path.join(args.tune_root, "analysis", cluster_env)
        os.makedirs(out, exist_ok=True)
        for suffix, modes, reference in (("", Q_MODES, None),
                                         ("_ppo", PPO_MODES, "none")):
            plot_evaluation(data, modes, reference,
                            os.path.join(out, f"evaluation_curves{suffix}.png"))
            plot_training(data, modes, reference,
                          os.path.join(out, f"training_curves{suffix}.png"))
        plot_tuned_vs_default(data, cluster_env,
                              os.path.join(out, "tuned_vs_default.png"))
        print(f"{cluster_env}: figures in {out}")


if __name__ == "__main__":
    main()
