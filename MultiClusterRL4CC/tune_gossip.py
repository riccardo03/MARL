"""
Hyperparameter search of the RL4CC native gossip (GossipTrainingExperiment,
`python -m MultiClusterRL4CC --protocol gossip`) with Optuna, with the
procedure of MultiCluster/tune.py, whose functions are reused unchanged:

  - one study per cluster environment (study "<cluster_env>__gossip");
  - 8 clusters, as average-ring;
  - the search space of average-ring (MultiCluster/tune.py `suggest`), the
    first trial of each study is the default configuration;
  - objective: validation min-accuracy (validation_sets_SML.pkl, no Pyomo),
    mean of the last two of the evaluations every EVAL_EVERY_EPISODES, after
    TRIAL_EPISODES episodes with seed SEARCH_SEED;
  - same TPE sampler, percentile pruner, TOP_K + default validated with the
    VALIDATION_SEEDS, same report (best_hparams.json, summary.csv).

One difference: ``average_interval`` (the length of a round) is searched in
{5, 10, 25, 50}, without 1. RL4CC evaluates at the end of every round and
rewrites the whole evaluations.json each time (~0.27 MB per evaluation with 8
clusters): with rounds of one iteration a trial would make 2400 evaluations
(~6.5 s each, about 4.5 hours) and rewrite a file growing to ~650 MB 2400
times, which does not fit in the time of a search.

RL4CC writes one evaluation per round in evaluations.json: the objective and
the pruner use only the evaluations on the grid of EVAL_EVERY_EPISODES, as
for the MultiClusterQ studies.

Usage (from the repository root, see run_gossip_pipeline.sh):
    python -m MultiClusterRL4CC.tune_gossip worker --worker-id 0 \
        --search-until "2026-12-18 05:30" --validate-until "2026-12-18 09:00"
    python -m MultiClusterRL4CC.tune_gossip worker --worker-id 20 \
        --validate-only ...      (waits for the end of the search, validates)
    python -m MultiClusterRL4CC.tune_gossip status
    python -m MultiClusterRL4CC.tune_gossip report
Output: OUTPUT_TUNE_GOSSIP/ (separate from OUTPUT_TUNE/).
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np
import optuna

from MultiCluster import tune

MODE = "gossip"
REFERENCE_MODE = "average-ring"  # search space and default configuration
CLUSTERS = 8
INTERVALS = [5, 10, 25, 50]
Q_EPISODES_PER_ITER = tune.Q_EPISODES_PER_ITER

tune.TUNE_ROOT = os.environ.get(
    "TUNE_ROOT", os.path.join(tune.ROOT, "OUTPUT_TUNE_GOSSIP")
)
tune.MODES = {MODE: ["-m", "MultiClusterRL4CC", "--protocol", "gossip"]}
tune.MODE_CLUSTERS = {MODE: CLUSTERS}
_original_mode_defaults = tune.mode_defaults
_original_suggest = tune.suggest


def all_studies():
    return [(env, MODE) for env in tune.CLUSTER_ENVS]


def mode_defaults(mode: str, wide: bool = False) -> dict:
    return _original_mode_defaults(REFERENCE_MODE, wide)


def suggest(trial: optuna.Trial, mode: str, wide: bool = False) -> dict:
    """Space of average-ring, average_interval without 1."""
    # The Q space without average_interval ("none"), then the interval.
    p = _original_suggest(trial, "none", wide)
    p["average_interval"] = trial.suggest_categorical(
        "average_interval", INTERVALS)
    return p


_cache = {}


def read_evaluations(logdir: str) -> list:
    """
    Mean evaluation min-accuracy of the evaluations on the grid of
    EVAL_EVERY_EPISODES written so far (RL4CC also evaluates at the end of
    every round). None while the file is being written.
    """
    paths = [
        os.path.join(root, "evaluations.json")
        for root, _, files in os.walk(logdir) if "evaluations.json" in files
    ]
    if not paths:
        return []
    path = paths[0]
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (stat.st_mtime_ns, stat.st_size)
    if _cache.get(path, (None,))[0] == key:
        return list(_cache[path][1])
    try:
        with open(path) as f:
            evaluations = json.load(f)["evaluations"]
    except (json.JSONDecodeError, OSError, KeyError):
        return None
    grid = tune.EVAL_EVERY_EPISODES // Q_EPISODES_PER_ITER
    values = [
        float(np.mean(e["custom_metrics"]["min_accuracy_mean"]))
        for e in sorted(evaluations, key=lambda e: e["after_training_iteration"])
        if e["after_training_iteration"] % grid == 0
    ]
    _cache[path] = (key, values)
    return list(values)


def slim_run(logdir: str):
    """
    As tune.slim_run, plus the weights RL4CC writes every round, and only
    the grid evaluations kept in evaluations.json.
    """
    grid = tune.EVAL_EVERY_EPISODES // Q_EPISODES_PER_ITER
    for root, dirs, files in os.walk(logdir):
        for name in files:
            if name == "result.json" or name.startswith("events.out"):
                os.remove(os.path.join(root, name))
        for name in ("checkpoints", "federation_folder"):
            if name in dirs:
                shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        if "evaluations.json" in files:
            path = os.path.join(root, "evaluations.json")
            try:
                with open(path) as f:
                    data = json.load(f)
                data["evaluations"] = [
                    e for e in data["evaluations"]
                    if e["after_training_iteration"] % grid == 0
                ]
                with open(path, "w") as f:
                    json.dump(data, f)
            except (json.JSONDecodeError, OSError, KeyError):
                pass


def run_training(cluster_env, mode, params, seed, run_dir, log_path,
                 on_evaluation=None, deadline=None):
    """tune.run_training with `python -m MultiClusterRL4CC --protocol gossip`."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = [
        tune.PYTHON, *tune.MODES[mode],
        "--cluster-env", cluster_env, "--clusters", str(CLUSTERS),
        "--seed", str(seed),
        "--episodes", str(tune.TRIAL_EPISODES),
        "--eval-every-episodes", str(tune.EVAL_EVERY_EPISODES),
        "--checkpoint-every-episodes", str(10 * tune.TRIAL_EPISODES),
        "--eval-set", "validation", "--no-pyomo",
        "--hparams", json.dumps(tune.to_training_config(params)),
        "--output-root", os.path.dirname(run_dir),
        "--run-name", os.path.basename(run_dir),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "CUDA_VISIBLE_DEVICES": ""}
    logdir = os.path.join(os.path.dirname(run_dir), "MultiClusterRL4CC",
                          cluster_env, os.path.basename(run_dir))
    with open(log_path, "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=tune.ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)
    return tune.watch(proc, logdir, on_evaluation, deadline)


# The functions of tune.py look these names up at call time.
tune.all_studies = all_studies
tune.mode_defaults = mode_defaults
tune.suggest = suggest
tune.read_evaluations = read_evaluations
tune.slim_run = slim_run
tune.run_training = run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("worker", "status", "report"))
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--search-until", help='"YYYY-MM-DD HH:MM"')
    parser.add_argument("--validate-until", help='"YYYY-MM-DD HH:MM"')
    parser.add_argument("--hard-deadline", default=None)
    parser.add_argument("--validate-only", action="store_true",
                        help="no search trials: wait for the end of the "
                             "search, then validate")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    store = tune.storage()
    tune.ensure_studies(store)
    if args.command == "status":
        return tune.status(store)
    if args.command == "report":
        return tune.report(store)

    np.random.seed(os.getpid())
    search_until = tune.parse_time(args.search_until)
    validate_until = tune.parse_time(args.validate_until)
    hard_deadline = (tune.parse_time(args.hard_deadline) if args.hard_deadline
                     else validate_until + 20 * 60)
    if not args.validate_only:
        tune.search(store, args.worker_id, search_until)
    while time.time() < search_until:
        time.sleep(30)
    tune.validate(store, args.worker_id, validate_until, hard_deadline)
    print(f"[{tune.now()}] worker {args.worker_id}: done", flush=True)


if __name__ == "__main__":
    main()
