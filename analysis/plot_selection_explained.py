"""
Where the "selected checkpoint" number sits on the training curves.

For one mode (default: buffer on Delayed reward), one panel per seed: that
seed's test curve (the evaluations made during training, every 2 000
episodes), the point at the checkpoint selected on the validation set
(filled) and the point at the end of training (hollow). The selected-
checkpoint result reported in the tables is the mean of the 10 filled points;
the end-of-training result is the mean of the 10 hollow points. A last
panel shows the mean curve of the usual plots with both means.

Usage (from the repository root):
    .venv/bin/python analysis/plot_selection_explained.py [ENV MODE]
Output: OUTPUT/MultiCluster/plots/groups/selection_explained_<env>_<mode>.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_groups as p

env, mode = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 \
    else ("Delayed_Reward", "buffer")
INK, MUTED, GRID, ACC, LINE = "#14213D", "#4A5568", "#D3CEBF", "#B4431A", "#257de0"

x, y, pyomo = p.load(env, mode, "accuracy")
prefix = p.RUN.get(env, {}).get(mode, f"{mode}-tuned_n4")
sel_x, sel_y = [], []
for seed in p.SEEDS:
    d = json.load(open(glob.glob(os.path.join(
        p.RUNS, env, f"{prefix}_seed{seed}", "*", "checkpoint_eval.json"))[0]))
    sel_x.append(d["selected"]["episodes"])
    sel_y.append(d["test_selected"]["min_accuracy_mean"])
sel_x, sel_y = np.array(sel_x), np.array(sel_y)
end_y = y[:, -1]
kx = x / 1000
lo = min(y.min(), pyomo) - 0.01
hi = max(y.max(), pyomo) + 0.01

fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharex=True, sharey=True)
axes = axes.ravel()
for i, seed in enumerate(p.SEEDS):
    ax = axes[i]
    ax.plot(kx, y[i], color=LINE, lw=1.6)
    ax.axhline(pyomo, color=MUTED, lw=1, ls="--")
    ax.plot(sel_x[i] / 1000, sel_y[i], "o", ms=9, color=ACC, zorder=5)
    ax.plot(kx[-1], end_y[i], "o", ms=9, mfc="white", mec=INK, mew=1.8,
            zorder=5)
    ax.annotate(f"scelto {sel_y[i]:.3f}\n(ep. {sel_x[i] // 1000}k)",
                (sel_x[i] / 1000, sel_y[i]), xytext=(6, 8),
                textcoords="offset points", color=ACC, fontsize=9,
                fontweight="bold")
    ax.annotate(f"fine {end_y[i]:.3f}", (kx[-1], end_y[i]), xytext=(-4, -16),
                textcoords="offset points", ha="right", color=INK, fontsize=9)
    ax.set_title(f"seme {seed}", color=INK, fontsize=11, loc="left")

# Panel 11: the mean curve, as in the usual plots.
ax = axes[10]
m = y.mean(0)
ax.plot(kx, m, color=LINE, lw=2.2)
ax.axhline(pyomo, color=MUTED, lw=1, ls="--")
ax.plot(kx[-1], m[-1], "o", ms=9, mfc="white", mec=INK, mew=1.8, zorder=5)
ax.axhline(sel_y.mean(), color=ACC, lw=1.6)
ax.text(kx[0], sel_y.mean() + 0.004,
        f"media dei 10 punti rossi = {sel_y.mean():.3f}",
        color=ACC, fontsize=9, fontweight="bold")
ax.annotate(f"media dei 10 punti\nbianchi = {m[-1]:.3f}", (kx[-1], m[-1]),
            xytext=(-4, -28), textcoords="offset points", ha="right",
            color=INK, fontsize=9)
ax.set_title("media dei 10 semi (curva dei plot)", color=INK, fontsize=11,
             loc="left")

ax = axes[11]
ax.axis("off")
ax.text(0, 0.95,
        "Linea blu: test set (300 problemi) giocato\n"
        "durante il training ogni 2.000 episodi.\n\n"
        "Punto rosso: il checkpoint che il validation\n"
        "set ha scelto per quel seme, rigiocato sul\n"
        "test. Cade sulla curva blu (±0.003).\n\n"
        "Punto bianco: fine del training.\n\n"
        f"Tratteggio grigio: Pyomo ({pyomo:.3f}).\n\n"
        "Ogni seme sceglie un episodio diverso,\n"
        "quindi il numero 'scelto' è la media di 10\n"
        "punti a x diverse: non è un punto della\n"
        "curva media.",
        va="top", color=INK, fontsize=10.5, transform=ax.transAxes)

for ax in axes[:11]:
    ax.set_ylim(lo, hi)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
for ax in axes[8:11]:
    ax.set_xlabel("episodi di training (k)", color=MUTED)
for ax in axes[::4]:
    ax.set_ylabel("min-accuracy sul test set", color=MUTED)
axes[7].xaxis.set_tick_params(labelbottom=True)
fig.suptitle(f"{p.LABEL[mode]}, {p.ENVS[env]}: da dove vengono "
             f"{end_y.mean():.3f} (fine) e {sel_y.mean():.3f} (scelto)",
             color=INK, fontsize=15, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(p.OUT, f"selection_explained_{env}_{mode}.png")
fig.savefig(out, dpi=110)
print(out)
