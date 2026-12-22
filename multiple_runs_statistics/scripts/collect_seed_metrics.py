#!/usr/bin/env python3
"""Aggregate per-seed means from data/raw/<METHOD>/seed_*/results_*.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    BUCKET_META,
    RAW_DIR,
    SEED_METRICS_CSV,
    bucket_from_name,
    ensure_dirs,
)


def collect() -> pd.DataFrame:
    rows = []
    for method_dir in sorted(RAW_DIR.glob("*")):
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        for seed_dir in sorted(method_dir.glob("seed_*")):
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            for path in sorted(seed_dir.glob("results_*.json")):
                if "leader_" in path.name:
                    continue
                bucket = bucket_from_name(path.name)
                if bucket is None:
                    continue
                data = json.loads(path.read_text())
                n = len(data)
                if n == 0:
                    continue
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "task_bucket": bucket,
                        "split": BUCKET_META[bucket]["split"],
                        "task_mid": BUCKET_META[bucket]["task_mid"],
                        "n_episodes": n,
                        "mean_rl_accuracy": sum(x["rl_accuracy"] for x in data) / n,
                        "mean_strict_accuracy": sum(x["strict_accuracy"] for x in data) / n,
                        "violation_rate": sum(1 for x in data if x.get("rl_violation")) / n,
                        "eval_dir": str(seed_dir),
                        "source_file": path.name,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    df = collect()
    if df.empty:
        print(
            f"No eval JSON found under {RAW_DIR}.\n"
            "Either run train/eval seeds, or:\n"
            "  python scripts/register_existing_big3.py"
        )
        sys.exit(1)
    df = df.sort_values(["method", "seed", "task_bucket"]).reset_index(drop=True)
    df.to_csv(SEED_METRICS_CSV, index=False)
    # overall per seed (mean across buckets)
    overall = (
        df.groupby(["method", "seed"], as_index=False)
        .agg(
            mean_rl_accuracy=("mean_rl_accuracy", "mean"),
            mean_strict_accuracy=("mean_strict_accuracy", "mean"),
            violation_rate=("violation_rate", "mean"),
        )
    )
    overall.to_csv(SEED_METRICS_CSV.with_name("seed_metrics_overall.csv"), index=False)
    print(f"wrote {SEED_METRICS_CSV} ({len(df)} rows)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
