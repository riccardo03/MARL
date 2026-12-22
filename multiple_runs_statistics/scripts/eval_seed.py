#!/usr/bin/env python3
"""
Evaluate one trained seed. Patches RESULTS_DIR in-memory so existing
OUTPUT/.../eval_results JSONs under big_3 projects are never overwritten.

Usage:
  python scripts/eval_seed.py --method A1 --seed 42
  python scripts/eval_seed.py --method MAJ --seed 42 --checkpoint /path/to/ckpt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ensure_dirs, project_root, raw_eval_dir, run_dir  # noqa: E402


def _find_checkpoint(seed_run: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates: list[Path] = []
    for pattern in ("**/policy.pt", "**/algorithm_state.pkl"):
        for hit in seed_run.glob(pattern):
            candidates.append(hit.parent)
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint under {seed_run}. Pass --checkpoint or train first."
        )

    def sort_key(p: Path) -> int:
        name = p.name
        if name.isdigit():
            return int(name)
        digits = "".join(ch for ch in name if ch.isdigit())
        return int(digits) if digits else 0

    return max(candidates, key=sort_key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("A1", "MAJ"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    ensure_dirs()
    proj = project_root(args.method)
    seed_run = run_dir(args.method, args.seed)
    dest = raw_eval_dir(args.method, args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    ckpt = _find_checkpoint(seed_run, args.checkpoint)

    os.chdir(proj)
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))

    os.environ["MA_ALGO"] = "vdn"
    os.environ["MA_OUTPUT_ALGO"] = "vdn"
    os.environ["CHECKPOINT_PATH"] = str(ckpt)

    import test_agent_MA as tam

    # In-memory redirect: do not write into the project's existing eval_results.
    tam.CHECKPOINT_PATH = str(ckpt)
    tam.RESULTS_DIR = str(dest)
    print(f"[eval_seed] method={args.method} seed={args.seed}")
    print(f"[eval_seed] checkpoint={ckpt}")
    print(f"[eval_seed] results -> {dest}")
    tam.run_evaluation()
    print(f"[eval_seed] done -> {dest}")


if __name__ == "__main__":
    main()
