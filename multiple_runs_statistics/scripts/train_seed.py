#!/usr/bin/env python3
"""
Train one VDN seed for A1 or MAJ without touching existing project files.

Usage:
  python scripts/train_seed.py --method A1 --seed 42
  MAX_ITERS=2000 python scripts/train_seed.py --method MAJ --seed 43

Writes checkpoints under multiple_runs_statistics/runs/<METHOD>/seed_<SEED>/.
Uses the selected project's code + its Python env (run from that project's venv
or ensure RL4CC / torch / ray are importable).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ensure_dirs, project_root, run_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("A1", "MAJ"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--max-iters",
        type=int,
        default=None,
        help="Override stopping max_iterations (default: project config, usually 100000).",
    )
    args = parser.parse_args()

    ensure_dirs()
    proj = project_root(args.method)
    out = run_dir(args.method, args.seed)
    out.mkdir(parents=True, exist_ok=True)

    os.chdir(proj)
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))

    # Patch seed before building env/generator config.
    import combined_reward.config as cfg

    cfg.SEED = int(args.seed)

    os.environ["MA_ALGO"] = "vdn"
    os.environ["MA_OUTPUT_ALGO"] = "vdn"

    from combined_reward.ma_adapters import build_qmix_family_config, run_training

    exp = build_qmix_family_config("vdn")
    exp["logdir"] = str(out)
    exp["env_config"]["seed"] = int(args.seed)

    max_iters = args.max_iters
    if max_iters is None and os.getenv("MAX_ITERS"):
        max_iters = int(os.environ["MAX_ITERS"])
    if max_iters is not None:
        exp.setdefault("stopping_criteria", {})["max_iterations"] = int(max_iters)

    print(
        f"[train_seed] method={args.method} seed={args.seed} "
        f"project={proj} logdir={out} max_iters={exp.get('stopping_criteria', {})}"
    )
    run_training(exp)
    print(f"[train_seed] done -> {out}")


if __name__ == "__main__":
    main()
