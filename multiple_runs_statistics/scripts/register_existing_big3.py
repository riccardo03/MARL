#!/usr/bin/env python3
"""
Copy (not move) the original single-run eval JSONs into
data/raw/<METHOD>/seed_<SEED>/ as an optional 5th replicate (default seed 28).

Sources (local thesis folders):
  MAJ  -> RL_AGENTIC_JAN_MAJ_big_3/MAJ_VDN_eval_results/
  DQL  -> RL_AGENTIC_JAN_DQL _big/DQL_eval_results/
  A1   -> RL_AGENTIC_JAN_A1_big_3/A1_VDN_eval_results/  (if present)

Does not overwrite existing seed_42–45 multiseed folders. Leaves the original
big_* project trees untouched.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ensure_dirs,
    raw_eval_dir,
    thesis_root,
)

# Original single-run (seed ~28) eval locations relative to THESIS_RUN_FOLDERS
BIG_SOURCES = {
    "MAJ": {
        "project": "RL_AGENTIC_JAN_MAJ_big_3",
        "eval_dir": "MAJ_VDN_eval_results",
        "glob": "results_VDN_eval_set_100_many_tasks_*.json",
    },
    "DQL": {
        "project": "RL_AGENTIC_JAN_DQL _big",  # note space before _big
        "eval_dir": "DQL_eval_results",
        "glob": "results_DQN_eval_set_100_many_tasks_*.json",
    },
    "A1": {
        "project": "RL_AGENTIC_JAN_A1_big_3",
        "eval_dir": "A1_VDN_eval_results",
        "glob": "results_VDN_eval_set_100_many_tasks_*.json",
    },
}


def copy_big_eval(method: str, seed: int) -> list[Path]:
    if method not in BIG_SOURCES:
        raise ValueError(f"Unknown method {method!r}; choose from {list(BIG_SOURCES)}")
    meta = BIG_SOURCES[method]
    src = thesis_root() / meta["project"] / meta["eval_dir"]
    if not src.is_dir():
        raise FileNotFoundError(f"Missing eval dir for {method}: {src}")

    dest = raw_eval_dir(method, seed)
    dest.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for f in sorted(src.glob(meta["glob"])):
        if "leader_" in f.name:
            continue
        target = dest / f.name
        shutil.copy2(f, target)
        copied.append(target)
    if not copied:
        raise FileNotFoundError(f"No files matched {meta['glob']} under {src}")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register original big_* evals as seed_28 (optional 5th replicate)"
    )
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["MAJ", "DQL"],
        help="Default: MAJ DQL (skip A1 until big_3 evals exist)",
    )
    args = parser.parse_args()
    ensure_dirs()
    print(f"thesis_root = {thesis_root()}")
    for method in args.methods:
        files = copy_big_eval(method, args.seed)
        print(f"[{method}] copied {len(files)} files -> {raw_eval_dir(method, args.seed)}")
        for f in files:
            print(f"  {f.name}")


if __name__ == "__main__":
    main()
