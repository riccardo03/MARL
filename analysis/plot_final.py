"""Plots for the final runs (Delayed vs Combined vs SAIMPS on the fixed S/M/L test sets).

Computed directly from the per-episode results of the 10 runs (same loading as
analyze_final.py), so every number comes from the raw data:

  final_violations_SML.png  violation rate per set: bars = mean over seeds,
                            dots = each seed (RL agents); SAIMPS is deterministic
  final_accuracy_SML.png    accuracy on non-violated episodes: mean ± std over seeds
  final_budget_used.png     time / energy budget used (real costs) on the episodes where
                            ALL four policies are within budget: mean ± std over seeds

Usage, from the repo root:
    python analysis/plot_final.py
Figures are written to OUTPUT/seed_plots/.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_final import LOG_PATTERN, load_run  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "OUTPUT", "seed_plots")

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
NAMES = ["Delayed (RL)", "Combined (RL)", "SAIMPS", "SAIMPS + 10% margin"]
COLORS = dict(zip(NAMES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
SETS = {"Test S\n(1–9 tasks)": (1, 9), "Test M\n(10–17)": (10, 17),
        "Test L\n(18–25, unseen)": (18, 25), "All\n(300 problems)": (1, 25)}

# keys in the per-episode results: (accuracy, violation, time fraction, energy fraction)
AGENT = ("final_min_accuracy", "violation", "time_budget_frac", "energy_budget_frac")
SAIMPS = ("pyomo_accuracy", "pyomo_violation", "pyomo_time_frac", "pyomo_energy_frac")
MARGIN = ("pyomo_margin_accuracy", "pyomo_margin_violation",
          "pyomo_margin_time_frac", "pyomo_margin_energy_frac")


def per_seed_policies(delayed, combined):
    """For one seed: dict name -> (run, keys). SAIMPS is taken from the Delayed run
    (it is identical in every run: same problems, same noise)."""
    return {"Delayed (RL)": (delayed, AGENT), "Combined (RL)": (combined, AGENT),
            "SAIMPS": (delayed, SAIMPS), "SAIMPS + 10% margin": (delayed, MARGIN)}


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=11, length=0)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK2, fontsize=11)
    ax.set_title(title, color=INK, fontsize=15, loc="left", pad=14, fontweight="bold")


def grouped(values, title, ylabel, fname, fmt, ylim, note, dots=False):
    """values[name] = array (n_seeds, n_sets)."""
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=SURFACE)
    x = np.arange(len(SETS))
    w = 0.19
    deterministic = {"SAIMPS", "SAIMPS + 10% margin"}
    for i, name in enumerate(NAMES):
        v = values[name]
        mean, std = v.mean(axis=0), v.std(axis=0)
        pos = x + (i - 1.5) * (w + 0.012)
        bars = ax.bar(pos, mean, w, color=COLORS[name], label=name, zorder=2)
        if name not in deterministic:
            if dots:
                for j in range(len(SETS)):
                    ax.scatter(np.full(v.shape[0], pos[j]), v[:, j], s=14, color=INK, alpha=0.55,
                               zorder=3, label="each seed" if (i == 0 and j == 0) else None)
            else:
                ax.errorbar(pos, mean, yerr=std, fmt="none", ecolor=INK, elinewidth=1,
                            capsize=3, zorder=3)
        for j, (b, m, s) in enumerate(zip(bars, mean, std)):
            # label just above the bar, or above the error bar / highest seed dot of THIS set
            top = m
            if name not in deterministic:
                top = v[:, j].max() if dots else m + s
            ax.text(b.get_x() + b.get_width() / 2, top + (ylim[1] - ylim[0]) * 0.012, fmt(m),
                    ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(list(SETS), color=INK)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax, title, ylabel)
    ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=10, labelcolor=INK)
    fig.text(0.01, 0.01, note, color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    runs = {pkg: [load_run(p) for p in sorted(glob.glob(LOG_PATTERN.format(pkg=pkg)))]
            for pkg in ["delayed", "combined"]}
    n_seeds = len(runs["delayed"])
    if n_seeds == 0 or n_seeds != len(runs["combined"]):
        sys.exit("Need the same number of Delayed and Combined runs")
    os.makedirs(OUT_DIR, exist_ok=True)

    viol = {n: np.zeros((n_seeds, len(SETS))) for n in NAMES}
    acc = {n: np.zeros((n_seeds, len(SETS))) for n in NAMES}
    tfrac = {n: np.zeros(n_seeds) for n in NAMES}
    efrac = {n: np.zeros(n_seeds) for n in NAMES}
    n_common = []

    for k in range(n_seeds):
        pols = per_seed_policies(runs["delayed"][k], runs["combined"][k])
        num_tasks = runs["delayed"][k]["num_tasks"]
        for j, (lo, hi) in enumerate(SETS.values()):
            in_set = (num_tasks >= lo) & (num_tasks <= hi)
            for name, (run, (ak, vk, _, _)) in pols.items():
                v = run[vk][in_set] > 0.5
                viol[name][k, j] = 100 * v.mean()
                acc[name][k, j] = run[ak][in_set][~v].mean()
        # episodes where all four policies are within budget (same problems in both runs)
        common = np.ones(len(num_tasks), dtype=bool)
        for run, (_, vk, _, _) in pols.values():
            common &= run[vk] < 0.5
        n_common.append(common.sum())
        for name, (run, (_, _, tk, ek)) in pols.items():
            tfrac[name][k] = 100 * run[tk][common].mean()
            efrac[name][k] = 100 * run[ek][common].mean()

    grouped(viol, "Violation rate on the fixed test sets", "violated episodes (%)",
            "final_violations_SML.png", lambda m: f"{m:.1f}%",
            (0, max(v.max() for v in viol.values()) * 1.18 + 1),
            f"RL agents: bar = mean over {n_seeds} seeds, dots = each seed. SAIMPS is deterministic. "
            "Same 300 problems and same noise (±10% uniform) for every model.", dots=True)
    lo = min(v.mean(axis=0).min() for v in acc.values())
    grouped(acc, "Accuracy on the fixed test sets (episodes within budget)", "final minimum accuracy",
            "final_accuracy_SML.png", lambda m: f"{m:.3f}", (np.floor(lo * 20) / 20 - 0.05, 0.97),
            f"Mean ± std over {n_seeds} seeds (RL agents). y-axis does not start at 0.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    for ax, data, title in zip(axes, [tfrac, efrac], ["Time budget used", "Energy budget used"]):
        y = np.arange(len(NAMES))[::-1]
        means = [data[n].mean() for n in NAMES]
        stds = [data[n].std() for n in NAMES]
        ax.barh(y, means, 0.6, xerr=stds, color=[COLORS[n] for n in NAMES], zorder=2,
                error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
        for yy, m, s in zip(y, means, stds):
            ax.text(m + s + 0.3, yy, f"{m:.1f}%", va="center", fontsize=10.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(NAMES, color=INK)
        ax.set_xlim(80, 100)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        style(ax, title, "")
        ax.set_xlabel("% of the problem's budget (real costs)", color=INK2, fontsize=10)
    fig.text(0.01, 0.01, f"Episodes where all four policies are within budget "
             f"({np.mean(n_common):.0f} of 300 per seed on average); mean ± std over {n_seeds} seeds. "
             "x-axis starts at 80%.", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, "final_budget_used.png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)

    print(f"Saved 3 figures to {OUT_DIR}")
    print(f"Common within-budget episodes per seed: {n_common}")


if __name__ == "__main__":
    main()
