"""
Test min-accuracy at the end of training against the checkpoint selected on
validation (MultiCluster/evaluate_checkpoints.py), per mode and cluster
environment: ring = end of training, dot = selected checkpoint (mean of the
10 seeds), ticks = single seeds of the selected checkpoint, dashed = Pyomo.
A mode far below the others is written as a value, off scale.

Usage (from the repository root):
    .venv/bin/python analysis/plot_checkpoint_selection.py
Output: OUTPUT/MultiCluster/plots/groups/checkpoint_selection.png (and .pdf)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_groups as p

INK, MUTED, GRID, ACC = "#14213D", "#4A5568", "#D3CEBF", "#B4431A"
NAME = {"none": "IQL", "vdn": "VDN", "qmix": "QMIX", "params": "params",
        "buffer": "buffer", "average-full": "average-full",
        "average-ring": "average-ring", "ppo-shared": "PPO shared",
        "ppo-separate": "PPO separate"}
LIMITS = {"Combined_Reward": (0.68, 0.735), "Delayed_Reward": (0.40, 0.75)}


def rows(env):
    out = []
    for _, modes in p.GROUPS.values():
        for mode in modes:
            prefix = p.RUN.get(env, {}).get(mode, f"{mode}-tuned_n4")
            res = [json.load(open(glob.glob(os.path.join(
                p.RUNS, env, f"{prefix}_seed{s}", "*",
                "checkpoint_eval.json"))[0])) for s in p.SEEDS]
            sel = np.array([r["test_selected"]["min_accuracy_mean"] for r in res])
            last = np.array([r["test_last"]["min_accuracy_mean"] for r in res])
            pyomo = np.mean([r["test_last"]["pyomo_min_accuracy_mean"] for r in res])
            out.append((mode, sel, last.mean(), pyomo))
    return sorted(out, key=lambda r: -r[1].mean())


fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.0), dpi=150)
for ax, env in zip(axes, p.ENVS):
    lo, hi = LIMITS[env]
    data = rows(env)
    for i, (mode, sel, last, pyomo) in enumerate(data):
        y = len(data) - 1 - i
        sm = sel.mean()
        if sm < lo:  # off scale
            ax.text(lo + 0.01 * (hi - lo), y,
                    f"← off scale: {sm:.3f} (end {last:.3f})",
                    va="center", fontsize=11, color=MUTED)
            continue
        ax.plot([last, sm], [y, y], color=ACC, alpha=0.55, linewidth=2,
                zorder=2)
        ax.plot(sel, [y] * len(sel), "|", color=ACC, alpha=0.45,
                markersize=12, markeredgewidth=1.5, zorder=2)
        ax.plot(last, y, "o", ms=10, mfc="white", mec=MUTED, mew=2, zorder=3)
        ax.plot(sm, y, "o", ms=11, color=ACC, mec="white", mew=1.5, zorder=4)
        tr = ax.get_yaxis_transform()  # x in axes fraction, y in data
        ax.text(1.03, y, f"{sm:.3f}", va="center", transform=tr,
                fontsize=13, color=INK, fontweight="bold")
        ax.text(1.03, y - 0.32, f"end {last:.3f}", va="center", transform=tr,
                fontsize=10.5, color=MUTED)
    ax.axvline(data[0][3], color=INK, linewidth=1.3, linestyle=(0, (5, 4)),
               zorder=1)
    ax.text(data[0][3], len(data) - 0.25, f"Pyomo {data[0][3]:.3f}",
            ha="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([NAME[r[0]] for r in data][::-1], fontsize=13,
                       color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, len(data))
    ax.set_title(p.ENVS[env], loc="left", fontsize=15, color=INK,
                 fontweight="bold", pad=22)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=11)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Test min-accuracy (violation = 0)", color=MUTED,
                  fontsize=12)
handles = [
    plt.Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=MUTED,
               mew=2, label="end of training"),
    plt.Line2D([], [], marker="o", ls="", ms=11, color=ACC,
               label="selected checkpoint (mean of 10 seeds)"),
    plt.Line2D([], [], marker="|", ls="", ms=12, color=ACC, alpha=0.5,
               markeredgewidth=1.5, label="single seeds"),
    plt.Line2D([], [], color=INK, ls=(0, (5, 4)), label="Pyomo"),
]
fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False,
           fontsize=12, labelcolor=INK, bbox_to_anchor=(0.01, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=5)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(p.OUT, f"checkpoint_selection.{ext}"))
print(os.path.join(p.OUT, "checkpoint_selection.png"))
