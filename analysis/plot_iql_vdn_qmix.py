"""
Learning curves of IQL (sharing "none"), VDN and QMIX (final tuned training)
against training episodes, one figure per cluster environment and metric:
test min-accuracy (a violated workflow counts 0) and violation rate (share
of test workflows that exceed the time or energy budget).
Line: mean over the 10 seeds (28-37); band: +-1 standard deviation across
seeds; gray line: Pyomo reference on the same test problems.

Usage (from the repository root):
    .venv/bin/python analysis/plot_iql_vdn_qmix.py
Output: OUTPUT/MultiCluster/plots/iql_vdn_qmix_<cluster_env>.png and
        iql_vdn_qmix_violations_<cluster_env>.png (and .pdf)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "OUTPUT", "MultiCluster")
OUT = os.path.join(RUNS, "plots")
SEEDS = range(28, 38)
EPISODES_PER_ITER = 4  # MultiClusterQ (config.TRAINING_CONFIG)
ENVS = {"Combined_Reward": "Combined reward", "Delayed_Reward": "Delayed reward"}
# Categorical slots 1-3 of the reference palette (validated all-pairs).
MODES = {"none": ("IQL", "#257de0"), "vdn": ("VDN", "#f47230"),
         "qmix": ("QMIX", "#00b894")}
# metric: (custom metric, Pyomo metric, y label, y limits, scale, unit,
#          legend position, file suffix)
METRICS = {
    "accuracy": ("min_accuracy_mean", "pyomo_min_accuracy_mean",
                 "Min-accuracy (violation = 0)", (0.2, 0.8), 1, "",
                 "lower right", ""),
    "violations": ("violation_rate", "pyomo_violation_rate",
                   "Violated workflows (%)", (0, 60), 100, "%",
                   "upper right", "_violations"),
}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def load(env, mode, key, pyomo_key):
    """(episodes, values[seed, eval]) and the Pyomo reference."""
    curves, pyomo, episodes = [], [], None
    for seed in SEEDS:
        path = glob.glob(os.path.join(
            RUNS, env, f"{mode}-tuned_n4_seed{seed}", "*", "evaluations.json"))
        if not path:
            raise FileNotFoundError(f"{env}/{mode} seed {seed}")
        evals = json.load(open(path[0]))["evaluations"]
        episodes = np.array([e["after_training_iteration"] for e in evals]) \
            * EPISODES_PER_ITER
        curves.append([np.mean(e["custom_metrics"][key])
                       for e in evals])
        pyomo += [np.mean(e["custom_metrics"][pyomo_key])
                  for e in evals if pyomo_key in e["custom_metrics"]]
    return episodes, np.array(curves), float(np.mean(pyomo))


def plot(env, title, metric):
    key, pyomo_key, ylabel, ylim, scale, unit, legend_loc, suffix = \
        METRICS[metric]
    decimals = 1 if unit == "%" else 3
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    pyomo_all, ends = [], []
    for mode, (label, color) in MODES.items():
        x, y, pyomo = load(env, mode, key, pyomo_key)
        y, pyomo = y * scale, pyomo * scale
        pyomo_all.append(pyomo)
        mean, std = y.mean(0), y.std(0)
        xk = x / 1000
        ax.fill_between(xk, mean - std, mean + std, color=color, alpha=0.15,
                        linewidth=0)
        ax.plot(xk, mean, color=color, linewidth=2, solid_capstyle="round",
                solid_joinstyle="round", label=f"{label} (mean ± 1 sd, 10 seeds)")
        ends.append([mean[-1], mean[-1], label, color, xk[-1]])
    pyomo = float(np.mean(pyomo_all))
    span = ylim[1] - ylim[0]
    ax.axhline(pyomo, color=REF, linewidth=1)
    # Label over a stretch where the curves have settled below the line.
    ax.text(14, pyomo + 0.01 * span, f"Pyomo {pyomo:.{decimals}f}{unit}",
            color=TEXT2, fontsize=9, va="bottom")
    # Direct labels at the line ends; when the lines end close together the
    # labels are spread apart and joined to their line by a leader.
    ends.sort()
    gap = 0.05 * span
    for _ in range(50):
        moved = False
        for a, b in zip(ends, ends[1:]):
            if b[1] - a[1] < gap - 1e-9:
                push = (gap - (b[1] - a[1])) / 2
                a[1] -= push
                b[1] += push
                moved = True
        if not moved:
            break
    for last, ypos, label, color, xe in ends:
        ax.annotate(f"{label} {last:.{decimals}f}{unit}", xy=(xe, last),
                    xytext=(xe + 1.2, ypos), color=TEXT, fontsize=9,
                    va="center",
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=1,
                                    shrinkA=0, shrinkB=2))

    ax.set_title(f"{title}: IQL, VDN and QMIX (test set, 4 clusters)", color=TEXT,
                 fontsize=12, loc="left")
    ax.set_xlabel("Training episodes (thousands)", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_xlim(0, 58)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.legend(loc=legend_loc, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"iql_vdn_qmix{suffix}_{env}.{ext}"))
    plt.close(fig)
    return os.path.join(OUT, f"iql_vdn_qmix{suffix}_{env}.png")


if __name__ == "__main__":
    for metric in METRICS:
        for env, title in ENVS.items():
            print(os.path.normpath(plot(env, title, metric)))
