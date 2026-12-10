"""
Test min-accuracy during training for the Q modes that peak early and then
decline (IQL, VDN, QMIX, buffer), both cluster environments side by side.
Dot: the peak of the 10-seed mean; dotted vertical lines: the checkpoints
saved every 4 000 episodes; gray line: Pyomo.

Usage: .venv/bin/python analysis/plot_peak.py
Output: OUTPUT/MultiCluster/plots/groups/peak_accuracy.png (and .pdf)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_groups as p

MODES = ["none", "vdn", "qmix", "buffer"]
LIMITS = {"Combined_Reward": (0.58, 0.75), "Delayed_Reward": (0.50, 0.75)}

fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=150)
for ax, env in zip(axes, p.ENVS):
    for x in range(4, 51, 4):
        ax.axvline(x, color=p.GRID, linewidth=1, linestyle=(0, (2, 3)), zorder=0)
    pyomo = []
    for mode, color in zip(MODES, p.SLOTS):
        xk, mean, std, py = p.stats(env, mode, "accuracy")
        pyomo.append(py)
        i = mean.argmax()
        ax.fill_between(xk, mean - std, mean + std, color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(xk, mean, color=color, linewidth=2,
                label=f"{p.LABEL[mode]}: peak {mean[i]:.3f} at {xk[i]:.0f}k, "
                      f"end {mean[-1]:.3f}")
        ax.plot(xk[i], mean[i], "o", ms=8, color=color, mec="white", mew=2,
                zorder=5)
    ax.axhline(sum(pyomo) / len(pyomo), color=p.REF, linewidth=1, zorder=1,
               label=f"Pyomo {sum(pyomo) / len(pyomo):.3f}")
    ax.set_title(p.ENVS[env], color=p.TEXT, fontsize=11, loc="left")
    ax.set_xlim(0, 50)
    ax.set_xticks(range(0, 51, 4))
    ax.set_ylim(*LIMITS[env])
    ax.set_xlabel("Training episodes (thousands); dotted = checkpoint",
                  color=p.TEXT2)
    ax.grid(axis="y", color=p.GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(p.GRID)
    ax.tick_params(colors=p.TEXT2, labelsize=9)
    ax.legend(loc="lower right", frameon=True, facecolor="white",
              edgecolor="white", framealpha=0.9, fontsize=8.5,
              labelcolor=p.TEXT)
axes[0].set_ylabel("Test min-accuracy (violation = 0)", color=p.TEXT2)
fig.suptitle("Q modes: test min-accuracy peaks early, then declines "
             "(mean of 10 seeds, band ± 1 sd, dot = peak)",
             x=0.06, ha="left", color=p.TEXT, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(p.OUT, f"peak_accuracy.{ext}"))
print(os.path.join(p.OUT, "peak_accuracy.png"))
