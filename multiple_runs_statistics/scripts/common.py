"""Shared paths/helpers for multi-seed A1 / MAJ statistics."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RUNS_DIR = ROOT / "runs"
SEED_METRICS_CSV = DATA_DIR / "seed_metrics.csv"
SEEDS_FILE = CONFIG_DIR / "seeds.txt"
PATHS_FILE = CONFIG_DIR / "paths.yaml"

BUCKET_RE = re.compile(r"many_tasks_(1_9|10_17|18_25)")
BUCKET_META = {
    "1_9": {"split": "S", "task_mid": 5.0},
    "10_17": {"split": "M", "task_mid": 13.5},
    "18_25": {"split": "L", "task_mid": 21.5},
}


def load_paths() -> dict:
    return yaml.safe_load(PATHS_FILE.read_text())


def read_seeds() -> list[int]:
    seeds: list[int] = []
    for line in SEEDS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        seeds.append(int(line))
    if not seeds:
        raise ValueError(f"No seeds found in {SEEDS_FILE}")
    return seeds


def thesis_root() -> Path:
    raw = str(load_paths().get("thesis_run_folders", "auto")).strip()
    if raw in ("", "auto", "."):
        # THESIS_RUN_FOLDERS = parent of multiple_runs_statistics/
        return ROOT.parent
    return Path(raw).expanduser().resolve()


def project_root(method: str) -> Path:
    meta = load_paths()["methods"][method]
    return thesis_root() / meta["project"]


def run_dir(method: str, seed: int) -> Path:
    return RUNS_DIR / method / f"seed_{seed}"


def raw_eval_dir(method: str, seed: int) -> Path:
    return RAW_DIR / method / f"seed_{seed}"


def bucket_from_name(name: str) -> str | None:
    m = BUCKET_RE.search(name)
    return m.group(1) if m else None


def ensure_dirs() -> None:
    for p in (DATA_DIR, RAW_DIR, RESULTS_DIR, FIGURES_DIR, RUNS_DIR):
        p.mkdir(parents=True, exist_ok=True)
