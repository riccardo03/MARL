#!/usr/bin/env python3
"""
Seed-level stats across whatever methods are in data/seed_metrics.csv
(Federica-style ANOVA / Kruskal / ANCOVA).

Works with 2 methods (e.g. DQL vs MAJ) or 3+ (e.g. A1 vs DQL vs MAJ).
Empty method folders under data/raw/ are ignored by collect_seed_metrics.py.

Expects data/seed_metrics.csv from collect_seed_metrics.py.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
import seaborn as sns
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FIGURES_DIR,
    RESULTS_DIR,
    SEED_METRICS_CSV,
    ensure_dirs,
)

ALPHA = 0.05
METRICS = ["mean_rl_accuracy", "mean_strict_accuracy", "violation_rate"]


def load_df() -> pd.DataFrame:
    if not SEED_METRICS_CSV.exists():
        raise FileNotFoundError(
            f"Missing {SEED_METRICS_CSV}. Run collect_seed_metrics.py first."
        )
    return pd.read_csv(SEED_METRICS_CSV)


def overall_by_seed(df: pd.DataFrame) -> pd.DataFrame:
    """One row per method x seed (mean across task buckets) for omnibus tests."""
    return (
        df.groupby(["method", "seed"], as_index=False)[METRICS]
        .mean(numeric_only=True)
    )


def omnibus(df_overall: pd.DataFrame, metric: str) -> dict:
    methods = sorted(df_overall["method"].unique())
    groups = [g[metric].dropna().to_numpy() for _, g in df_overall.groupby("method")]
    n_seeds = df_overall.groupby("method")["seed"].nunique().to_dict()
    info = {"metric": metric, "n_seeds": n_seeds, "methods": methods, "unit": "seed"}

    # Prefer Kruskal when any group is tiny or normality fails
    use_kruskal = any(len(g) < 3 for g in groups)
    if not use_kruskal:
        for g in groups:
            if len(g) >= 3:
                _, p = stats.shapiro(g)
                if p < ALPHA:
                    use_kruskal = True
                    break

    if use_kruskal or len(methods) < 2:
        if len(groups) >= 2 and all(len(g) >= 1 for g in groups):
            h, p = stats.kruskal(*groups)
        else:
            h, p = float("nan"), float("nan")
        tab = pd.DataFrame([{"test": "kruskal", "H": h, "pvalue": p}])
        path = RESULTS_DIR / f"kruskal_{metric}.csv"
        tab.to_csv(path, index=False)
        info["test"] = "kruskal"
        info["table"] = str(path)
        try:
            dunn = sp.posthoc_dunn(
                df_overall, val_col=metric, group_col="method", p_adjust="holm"
            )
            dunn.to_csv(RESULTS_DIR / f"dunn_{metric}.csv")
        except Exception as exc:  # noqa: BLE001
            info["posthoc_error"] = str(exc)
    else:
        aov = pg.anova(data=df_overall, dv=metric, between="method", detailed=True)
        path = RESULTS_DIR / f"anova_{metric}.csv"
        aov.to_csv(path, index=False)
        info["test"] = "anova"
        info["table"] = str(path)
        try:
            pg.pairwise_tukey(data=df_overall, dv=metric, between="method").to_csv(
                RESULTS_DIR / f"tukey_{metric}.csv", index=False
            )
        except Exception as exc:  # noqa: BLE001
            info["posthoc_error"] = str(exc)
    return info


def ancova(df: pd.DataFrame, metric: str) -> None:
    if df["method"].nunique() < 2:
        return
    model = ols(f"{metric} ~ C(method) + task_mid", data=df).fit()
    anova_lm(model, typ=2).to_csv(RESULTS_DIR / f"ancova_{metric}.csv")
    try:
        pg.ancova(data=df, dv=metric, between="method", covar="task_mid").to_csv(
            RESULTS_DIR / f"ancova_pingouin_{metric}.csv", index=False
        )
    except Exception as exc:  # noqa: BLE001
        (RESULTS_DIR / f"ancova_pingouin_{metric}_error.txt").write_text(str(exc))


def figures(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, x="method", y=metric, hue="task_bucket", ax=ax)
        sns.stripplot(
            data=df, x="method", y=metric, hue="task_bucket",
            dodge=True, ax=ax, alpha=0.8, legend=False,
        )
        ax.set_title(f"Seed-level {metric}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"seed_boxplot_{metric}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    ensure_dirs()
    df = load_df()
    n_per = df.groupby("method")["seed"].nunique().to_dict()
    print(f"loaded {len(df)} rows; seeds per method: {n_per}")
    if any(v < 3 for v in n_per.values()):
        print(
            "WARNING: fewer than 3 seeds for at least one method — "
            "ANOVA/Kruskal will be weak. Add seeds via run_all_seeds.sh."
        )

    df_overall = overall_by_seed(df)
    df_overall.to_csv(RESULTS_DIR / "seed_means_overall.csv", index=False)

    summary = {
        "n_rows_bucket": int(len(df)),
        "n_rows_seed": int(len(df_overall)),
        "seeds_per_method": n_per,
        "omnibus": {},
    }
    for metric in METRICS:
        summary["omnibus"][metric] = omnibus(df_overall, metric)
        ancova(df, metric)  # bucket rows + task_mid covariate

    desc = (
        df.groupby(["method", "task_bucket"])[METRICS]
        .agg(["count", "mean", "std"])
    )
    desc.to_csv(RESULTS_DIR / "descriptive_seed_level.csv")
    figures(df)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    methods = sorted(n_per.keys())
    comparison = " vs ".join(methods) if methods else "(no methods)"
    (RESULTS_DIR / "REPORT.md").write_text(
        "\n".join(
            [
                f"# Multi-seed statistical report ({comparison})",
                "",
                f"Methods compared: `{methods}`",
                f"Seeds per method: `{n_per}`",
                "",
                "Omnibus tests are seed-level (one mean per method×seed).",
                "With 2 methods this is a pairwise comparison (Kruskal or ANOVA).",
                "Tables in `results/`, figures in `figures/`.",
                "",
                "Target for thesis claims: ≥3 seeds per method (5 preferred).",
            ]
        )
        + "\n"
    )
    print(f"results -> {RESULTS_DIR}")
    print(f"figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
