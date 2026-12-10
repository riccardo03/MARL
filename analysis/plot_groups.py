"""
Learning curves of every mode of the final tuned training, in three groups,
for both cluster environments and two metrics: test min-accuracy (a violated
workflow counts 0) and violation rate (share of test workflows that exceed the
time or energy budget).

Groups:
  value_decomposition  IQL (sharing "none"), VDN, QMIX
  ppo                  PPO with shared critic, PPO with separate critics
  sharing              params, buffer, average-full, average-ring (8 clusters)

The x axis covers the whole training: 50 000 episodes for the Q modes,
100 000 for PPO. The y scale is the same for all groups of one environment
and metric, and fitted to that environment's curves, bands and Pyomo line.

Line: mean over the 10 seeds (28-37); band: +-1 standard deviation across
seeds (n-1); gray line: Pyomo on the same test problems. x = training
episodes = training iteration x episodes per iteration (4 for the Q modes,
episodes_per_iter of best_hparams.json for PPO).

Usage (from the repository root):
    .venv/bin/python analysis/plot_groups.py
Output: OUTPUT/MultiCluster/plots/groups/<group>_<metric>_<cluster_env>.png
        (and .pdf), 12 figures.
"""
import functools
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "OUTPUT", "MultiCluster")
OUT = os.path.join(RUNS, "plots", "groups")
HPARAMS = json.load(open(os.path.join(ROOT, "OUTPUT_TUNE", "best_hparams.json")))
SEEDS = range(28, 38)
ENVS = {"Combined_Reward": "Combined reward", "Delayed_Reward": "Delayed reward"}

# Run folder prefix where it is not "<mode>-tuned_n4" (the average modes were
# tuned to different averaging intervals, average-ring runs with 8 clusters).
RUN = {
    "Combined_Reward": {"average-full": "average-full10-tuned_n4",
                        "average-ring": "average-ring1-tuned_n8"},
    "Delayed_Reward": {"average-full": "average-full50-tuned_n4",
                       "average-ring": "average-ring5-tuned_n8"},
}
LABEL = {"none": "IQL", "vdn": "VDN", "qmix": "QMIX",
         "ppo-shared": "PPO shared critic", "ppo-separate": "PPO separate critics",
         "params": "params", "buffer": "buffer",
         "average-full": "average-full", "average-ring": "average-ring (8 clusters)"}
# Categorical slots 1-4 of the reference palette, in fixed order per group.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GROUPS = {
    "value_decomposition": ("IQL, VDN and QMIX", ["none", "vdn", "qmix"]),
    "ppo": ("PPO, shared critic and separate critics",
            ["ppo-shared", "ppo-separate"]),
    "sharing": ("Parameter, buffer and model sharing",
                ["params", "buffer", "average-full", "average-ring"]),
}
# Training length of each group (episodes): x axis range.
EPISODES = {"value_decomposition": 50_000, "ppo": 100_000, "sharing": 50_000}
# metric: (custom metric, Pyomo metric, y label, scale, unit, tick step)
METRICS = {
    "accuracy": ("min_accuracy_mean", "pyomo_min_accuracy_mean",
                 "Min-accuracy (violation = 0)", 1, "", 0.05),
    "violations": ("violation_rate", "pyomo_violation_rate",
                   "Violated workflows (%)", 100, "%", 10),
}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def episodes_per_iter(env, mode):
    if mode.startswith("ppo"):
        return HPARAMS[env][mode]["episodes_per_iter"]
    return 4  # MultiClusterQ (config.TRAINING_CONFIG)


@functools.lru_cache(maxsize=None)
def load(env, mode, metric):
    """(episodes, values[seed, eval]) scaled, and the Pyomo reference."""
    key, pyomo_key, _, scale, _, _ = METRICS[metric]
    prefix = RUN.get(env, {}).get(mode, f"{mode}-tuned_n4")
    curves, pyomo, episodes = [], [], None
    for seed in SEEDS:
        path = glob.glob(os.path.join(RUNS, env, f"{prefix}_seed{seed}", "*",
                                      "evaluations.json"))
        if not path:
            raise FileNotFoundError(f"{env}/{prefix} seed {seed}")
        evals = json.load(open(path[0]))["evaluations"]
        episodes = np.array([e["after_training_iteration"] for e in evals]) \
            * episodes_per_iter(env, mode)
        curves.append([np.mean(e["custom_metrics"][key]) for e in evals])
        pyomo += [np.mean(e["custom_metrics"][pyomo_key]) for e in evals]
    return episodes, np.array(curves) * scale, float(np.mean(pyomo)) * scale


def stats(env, mode, metric):
    x, y, pyomo = load(env, mode, metric)
    return x / 1000, y.mean(0), y.std(0, ddof=1), pyomo


def y_limits(env, metric):
    """Limits shared by every group of one environment and metric: the
    curves +- 1 sd and Pyomo, out to the next tick."""
    step = METRICS[metric][5]
    lo, hi = math.inf, -math.inf
    for _, modes in GROUPS.values():
        for mode in modes:
            _, mean, std, pyomo = stats(env, mode, metric)
            lo = min(lo, (mean - std).min(), pyomo)
            hi = max(hi, (mean + std).max(), pyomo)
    lo = max(0.0, math.floor(lo / step + 1e-9) * step)
    return lo, math.ceil(hi / step - 1e-9) * step


def spread(ends, gap):
    """Move label positions apart (ends: [y, label_y, ...], sorted by y)."""
    for _ in range(100):
        moved = False
        for a, b in zip(ends, ends[1:]):
            if b[1] - a[1] < gap - 1e-9:
                push = (gap - (b[1] - a[1])) / 2
                a[1] -= push
                b[1] += push
                moved = True
        if not moved:
            break


def plot(group, env, metric):
    title, modes = GROUPS[group]
    ylabel, unit = METRICS[metric][2], METRICS[metric][4]
    ylim = y_limits(env, metric)
    decimals = 1 if unit == "%" else 3
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
    pyomo_all, ends = [], []
    for mode, color in zip(modes, SLOTS):
        xk, mean, std, pyomo = stats(env, mode, metric)
        if mode != "average-ring":  # 8 clusters: other test draw
            pyomo_all.append(pyomo)
        ax.fill_between(xk, mean - std, mean + std, color=color, alpha=0.15,
                        linewidth=0)
        ax.plot(xk, mean, color=color, linewidth=2, solid_capstyle="round",
                solid_joinstyle="round", label=LABEL[mode])
        ends.append([mean[-1], mean[-1], LABEL[mode], color, xk[-1]])
    pyomo = float(np.mean(pyomo_all))
    span = ylim[1] - ylim[0]
    xmax = EPISODES[group] / 1000
    ax.axhline(pyomo, color=REF, linewidth=1, zorder=1,
               label=f"Pyomo {pyomo:.{decimals}f}{unit}")
    # Direct labels right of the line ends, spread apart and kept inside the
    # axes, joined to their line by a leader.
    ends.sort()
    spread(ends, 0.05 * span)
    shift = max(ylim[0] + 0.02 * span - ends[0][1], 0) \
        + min(ylim[1] - 0.02 * span - ends[-1][1], 0)
    for last, ypos, label, color, xe in ends:
        ax.annotate(f"{label} {last:.{decimals}f}{unit}", xy=(xe, last),
                    xytext=(xmax * 1.024, ypos + shift), color=TEXT,
                    fontsize=9, va="center",
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=1,
                                    shrinkA=0, shrinkB=2))

    ax.set_title(f"{ENVS[env]}: {title}", color=TEXT, fontsize=12, loc="left",
                 pad=44)
    ax.text(0, 1.105, "Test set, 4 clusters; mean of 10 seeds, band ± 1 sd",
            transform=ax.transAxes, color=TEXT2, fontsize=9, va="bottom")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(ends) + 1,
              frameon=False, fontsize=9, labelcolor=TEXT, handlelength=1.5,
              columnspacing=1.6, borderaxespad=0.2, borderpad=0,
              handletextpad=0.5)
    ax.set_xlabel("Training episodes (thousands)", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_xlim(0, xmax * 1.25)  # room for the direct labels
    ax.set_xticks(range(0, int(xmax) + 1, 10 if xmax <= 50 else 20))
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    name = f"{group}_{metric}_{env}"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    return os.path.join(OUT, f"{name}.png")


if __name__ == "__main__":
    for env in ENVS:
        for metric in METRICS:
            print(env, metric, "y", y_limits(env, metric))
    for group in GROUPS:
        for metric in METRICS:
            for env in ENVS:
                print(os.path.normpath(plot(group, env, metric)))
