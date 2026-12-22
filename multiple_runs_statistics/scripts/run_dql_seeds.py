#!/usr/bin/env python3
"""
Train + evaluate several DQL (single-agent DQN) seeds.

Default seeds: 42 43 44 45 (the 4 new replicates; keep your prior run as the 5th).

Usage (from an env that can import the DQL project: torch / ray / RL4CC):

  cd ~/THESIS_RUN_FOLDERS/multiple_runs_statistics
  # prefer the DQL project's venv:
  #   source ../RL_AGENTIC_JAN_DQL_multiseed/.venv/bin/activate

  python scripts/run_dql_seeds.py
  python scripts/run_dql_seeds.py --seeds 42 43 44 45
  MAX_ITERS=2000 python scripts/run_dql_seeds.py --seeds 42   # smoke

  # If DQL_multiseed is not on the server yet, point at an existing DQL tree:
  python scripts/run_dql_seeds.py --project ~/THESIS_RUN_FOLDERS/RL_AGENTIC_JAN_DQL_multiseed

Writes:
  runs/DQL/seed_<N>/          checkpoints
  data/raw/DQL/seed_<N>/      eval JSON (does not overwrite old DQL_eval_results)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ensure_dirs,
    project_root,
    raw_eval_dir,
    run_dir,
    thesis_root,
)

DEFAULT_SEEDS = (42, 43, 44, 45)
METHOD = "DQL"


def _resolve_project(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"--project not found: {p}")
        return p
    # Prefer paths.yaml entry; fall back to sibling folder names.
    try:
        p = project_root(METHOD)
        if p.is_dir():
            return p
    except Exception:
        pass
    root = thesis_root()
    for name in (
        "RL_AGENTIC_JAN_DQL_multiseed",
        "RL_AGENTIC_JAN_DQL _big",
        "RL_AGENTIC_JAN_DQL",
    ):
        cand = root / name
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        "No DQL project found. Pass --project /path/to/RL_AGENTIC_JAN_DQL_multiseed"
    )


def _find_checkpoint(seed_run: Path) -> Path:
    candidates: list[Path] = []
    for pattern in ("**/policy.pt", "**/algorithm_state.pkl"):
        for hit in seed_run.glob(pattern):
            candidates.append(hit.parent)
    if not candidates:
        raise FileNotFoundError(f"No checkpoint under {seed_run}")

    def sort_key(p: Path) -> int:
        name = p.name
        if name.isdigit():
            return int(name)
        digits = "".join(ch for ch in name if ch.isdigit())
        return int(digits) if digits else 0

    return max(candidates, key=sort_key)


def train_one(project: Path, seed: int, max_iters: int | None) -> Path:
    out = run_dir(METHOD, seed)
    out.mkdir(parents=True, exist_ok=True)

    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    import combined_reward.config as cfg

    cfg.SEED = int(seed)

    os.environ["MA_ALGO"] = "dqn"
    os.environ["MA_OUTPUT_ALGO"] = "dqn"

    from combined_reward.ma_adapters import build_dqn_config, run_training

    exp = build_dqn_config()
    exp["logdir"] = str(out)
    exp["env_config"]["seed"] = int(seed)

    if max_iters is None and os.getenv("MAX_ITERS"):
        max_iters = int(os.environ["MAX_ITERS"])
    if max_iters is not None:
        exp.setdefault("stopping_criteria", {})["max_iterations"] = int(max_iters)

    print(
        f"[dql train] seed={seed} project={project} logdir={out} "
        f"stopping={exp.get('stopping_criteria')}"
    )
    run_training(exp)
    print(f"[dql train] done seed={seed} -> {out}")
    return out


def eval_one(project: Path, seed: int, checkpoint: str | None = None) -> Path:
    seed_run = run_dir(METHOD, seed)
    dest = raw_eval_dir(METHOD, seed)
    dest.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint) if checkpoint else _find_checkpoint(seed_run)

    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    os.environ["MA_ALGO"] = "dqn"
    os.environ["MA_OUTPUT_ALGO"] = "dqn"
    os.environ["CHECKPOINT_PATH"] = str(ckpt)

    import test_agent as ta

    ta.CHECKPOINT_PATH = str(ckpt)
    ta.RESULTS_DIR = str(dest)
    print(f"[dql eval] seed={seed} checkpoint={ckpt}")
    print(f"[dql eval] results -> {dest}")
    ta.run_evaluation()
    print(f"[dql eval] done seed={seed} -> {dest}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed DQL train + eval")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help=f"Seeds to run (default: {list(DEFAULT_SEEDS)})",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Path to DQL project root (default: paths.yaml / auto-detect)",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=None,
        help="Override max_iterations (or set env MAX_ITERS)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; only evaluate existing runs/DQL/seed_* checkpoints",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Skip evaluation after training",
    )
    args = parser.parse_args()

    ensure_dirs()
    project = _resolve_project(args.project)
    print(f"[dql] project={project}")
    print(f"[dql] seeds={args.seeds}")

    for seed in args.seeds:
        print(f"\n======== DQL seed={seed} ========")
        if not args.eval_only:
            train_one(project, seed, args.max_iters)
        if not args.train_only:
            eval_one(project, seed)

    print("\n[dql] all requested seeds finished.")
    print("Next (stats venv):")
    print("  python scripts/collect_seed_metrics.py")
    print("  python scripts/run_seed_level_tests.py")


if __name__ == "__main__":
    main()
