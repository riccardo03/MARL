"""
Hyperparameter search for every multi-cluster mode with Optuna.

One Optuna study per (cluster_env, mode): 2 environments x 9 modes (none,
params, buffer, average-full, average-ring, vdn, qmix, ppo-shared,
ppo-separate). The objective is the evaluation min-accuracy (a violated
workflow counts as 0) on the VALIDATION problems (validation_sets_SML.pkl),
never on the test set, averaged over the last two evaluations of a trial.
Every trial trains one run of `python -m MultiCluster` for
`TRIAL_EPISODES` episodes (seed `SEARCH_SEED`), evaluated every
`EVAL_EVERY_EPISODES` episodes without the Pyomo reference.

Phases (run by `worker`, many workers in parallel, see run_tune.sh):
  1. search, until --search-until: TPE sampler (the first trial of each study
     is the current default configuration), only the trials in the best
     quartile at the same evaluation go on from the 4th evaluation;
  2. validate, until --validate-until: the best `TOP_K` configurations of each
     study and the default one are retrained with the seeds
     `VALIDATION_SEEDS` (5 seeds), ranks first, so that the best of every
     study is validated before the runners-up;
  3. report: per study, the validated configuration with the best mean over
     the seeds -> best_hparams.json (input of `python -m MultiCluster
     --best-hparams`), plus summary.csv / summary.md.

Usage (from the repository root):
    python -m MultiCluster.tune worker --worker-id 0 \
        --search-until "2026-12-01 19:45" --validate-until "2026-12-01 23:15"
    python -m MultiCluster.tune status
    python -m MultiCluster.tune report
Output: OUTPUT_TUNE/ (journal, trial logs and runs, validation, report).
"""
import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The environment variables are for quick tests only.
TUNE_ROOT = os.environ.get("TUNE_ROOT", os.path.join(ROOT, "OUTPUT_TUNE"))
PYTHON = sys.executable

CLUSTER_ENVS = ("Combined_Reward", "Delayed_Reward")
MODES = {
    # mode: command-line options of `python -m MultiCluster`
    "none": ["--sharing", "none"],
    "params": ["--sharing", "params"],
    "buffer": ["--sharing", "buffer"],
    "average-full": ["--sharing", "average", "--average-topology", "full"],
    "average-ring": ["--sharing", "average", "--average-topology", "ring"],
    "vdn": ["--sharing", "mixer", "--mixer", "vdn"],
    "qmix": ["--sharing", "mixer", "--mixer", "qmix"],
    "ppo-shared": ["--algorithm", "ppo", "--critic", "shared"],
    "ppo-separate": ["--algorithm", "ppo", "--critic", "separate"],
}
CLUSTERS = 4
# Gossip (ring averaging) is searched with more clusters: with 4 a ring is
# almost a full graph (each cluster averages with 2 of the other 3).
MODE_CLUSTERS = {"average-ring": 8}
SEARCH_SEED = 28
VALIDATION_SEEDS = (101, 102, 103, 104, 105)
TOP_K = 2
# Training budget of a trial and evaluation grid, in episodes. Every
# episodes_per_iter of the search spaces divides both.
TRIAL_EPISODES = int(os.environ.get("TUNE_TRIAL_EPISODES", 9600))
EVAL_EVERY_EPISODES = int(os.environ.get("TUNE_EVAL_EVERY_EPISODES", 1200))
N_EVALS = TRIAL_EPISODES // EVAL_EVERY_EPISODES
# Objective: mean of the last OBJECTIVE_EVALS evaluations.
OBJECTIVE_EVALS = 2
# Pruning at the same evaluation, from the 4th one, once a study has
# PRUNER_STARTUP finished trials. Optuna's percentile is the share of trials to
# KEEP: 25 keeps the best quartile (75 would stop only the worst one).
PRUNER_PERCENTILE = 25.0
PRUNER_WARMUP_EVALS = 4
PRUNER_STARTUP = 8
TPE_STARTUP = 10
# First estimate of a trial duration, before any trial of the study ends.
DEFAULT_TRIAL_MINUTES = 35.0 * TRIAL_EPISODES / 9600
POLL_SECONDS = 15
HIDDEN = {"128-64": [128, 64], "256-128": [256, 128], "256-256": [256, 256],
          "64-32": [64, 32], "64-64": [64, 64]}
# Studies searched in a wider space (added during the search, after their
# first trials stayed at the level of the default): study "<env>__<mode>__wide".
# Every finished trial of the original study "<env>__<mode>" is copied into it,
# with WIDE_FIXED (the values those trials ran with) for the new parameters:
# the original choices are a subset of the wide ones.
WIDE = {("Delayed_Reward", "qmix"), ("Delayed_Reward", "ppo-shared"),
        ("Delayed_Reward", "ppo-separate")}
WIDE_FIXED = {"ppo": {"grad_clip": 0.5}, "q": {"grad_clip": 10.0}}
# Random trials of a wide study, copies included, before TPE.
WIDE_TPE_STARTUP = 18

# Current defaults (MultiCluster/config.py), in the search-space encoding:
# the first trial of every study.
Q_DEFAULTS = {
    "lr": 5e-4,
    "gamma": 0.975,
    "batch_size": 64,
    "gradient_steps_per_iter": 30,
    "epsilon_decay_episodes": 4000,
    "target_network_update_freq": 50,
    "replay_buffer_capacity": 100_000,
    "double_q": False,
    "hidden": "256-128",
}
PPO_DEFAULTS = {
    "lr": 3e-4,
    "critic_lr": 1e-3,
    "entropy_coeff": 0.01,
    "clip_param": 0.2,
    "lambda_": 0.95,
    "gamma": 0.975,
    "num_train_batches": 10,
    "batch_size": 64,
    "episodes_per_iter": 16,
    "hidden": "256-128",
}
Q_EPISODES_PER_ITER = 4


def is_wide(cluster_env: str, mode: str) -> bool:
    return (cluster_env, mode) in WIDE


def wide_fixed(mode: str) -> dict:
    return dict(WIDE_FIXED["ppo" if mode.startswith("ppo") else "q"])


def mode_defaults(mode: str, wide: bool = False) -> dict:
    if mode.startswith("ppo"):
        defaults = dict(PPO_DEFAULTS)
    else:
        defaults = dict(Q_DEFAULTS)
        if mode.startswith("average"):
            defaults["average_interval"] = 10
        if mode == "qmix":
            defaults["mixing_embed_dim"] = 32
    if wide:
        defaults.update(wide_fixed(mode))
    return defaults


def suggest(trial: optuna.Trial, mode: str, wide: bool = False) -> dict:
    """Search space of `mode`, in the encoding of `mode_defaults`."""
    if wide:
        return suggest_wide(trial, mode)
    p = {}
    if mode.startswith("ppo"):
        p["lr"] = trial.suggest_float("lr", 3e-5, 1e-3, log=True)
        p["critic_lr"] = trial.suggest_float("critic_lr", 1e-4, 3e-3, log=True)
        p["entropy_coeff"] = trial.suggest_float(
            "entropy_coeff", 1e-4, 5e-2, log=True)
        p["clip_param"] = trial.suggest_categorical("clip_param", [0.1, 0.2, 0.3])
        p["lambda_"] = trial.suggest_categorical("lambda_", [0.9, 0.95, 0.99])
        p["gamma"] = trial.suggest_categorical("gamma", [0.95, 0.975, 0.99])
        p["num_train_batches"] = trial.suggest_categorical(
            "num_train_batches", [3, 5, 10, 20])
        p["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        p["episodes_per_iter"] = trial.suggest_categorical(
            "episodes_per_iter", [8, 16, 24, 48])
    else:
        p["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        p["gamma"] = trial.suggest_categorical("gamma", [0.95, 0.975, 0.99])
        p["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        p["gradient_steps_per_iter"] = trial.suggest_categorical(
            "gradient_steps_per_iter", [10, 20, 30, 50])
        p["epsilon_decay_episodes"] = trial.suggest_categorical(
            "epsilon_decay_episodes", [1000, 2000, 4000, 8000])
        p["target_network_update_freq"] = trial.suggest_categorical(
            "target_network_update_freq", [10, 25, 50, 100, 200])
        p["replay_buffer_capacity"] = trial.suggest_categorical(
            "replay_buffer_capacity", [25_000, 100_000, 400_000])
        p["double_q"] = trial.suggest_categorical("double_q", [False, True])
        if mode.startswith("average"):
            p["average_interval"] = trial.suggest_categorical(
                "average_interval", [1, 5, 10, 25, 50])
        if mode == "qmix":
            p["mixing_embed_dim"] = trial.suggest_categorical(
                "mixing_embed_dim", [16, 32, 64])
    p["hidden"] = trial.suggest_categorical(
        "hidden", ["128-64", "256-128", "256-256"])
    return p


def suggest_wide(trial: optuna.Trial, mode: str) -> dict:
    """
    Wider space (WIDE studies): a superset of `suggest`, with the long
    horizons of a reward given only at the end of the episode (gamma and
    lambda up to 1), smaller networks and learning rates, and grad_clip.
    """
    p = {}
    if mode.startswith("ppo"):
        p["lr"] = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        p["critic_lr"] = trial.suggest_float("critic_lr", 3e-5, 1e-2, log=True)
        p["entropy_coeff"] = trial.suggest_float(
            "entropy_coeff", 1e-5, 5e-2, log=True)
        p["clip_param"] = trial.suggest_categorical(
            "clip_param", [0.05, 0.1, 0.2, 0.3])
        p["lambda_"] = trial.suggest_categorical(
            "lambda_", [0.9, 0.95, 0.99, 1.0])
        p["gamma"] = trial.suggest_categorical(
            "gamma", [0.95, 0.975, 0.99, 0.995, 1.0])
        p["num_train_batches"] = trial.suggest_categorical(
            "num_train_batches", [3, 5, 10, 20, 40])
        p["batch_size"] = trial.suggest_categorical(
            "batch_size", [16, 32, 64, 128, 256])
        p["episodes_per_iter"] = trial.suggest_categorical(
            "episodes_per_iter", [4, 8, 16, 24, 48])
        p["grad_clip"] = trial.suggest_categorical(
            "grad_clip", [0.5, 1.0, 5.0])
    else:
        p["lr"] = trial.suggest_float("lr", 3e-5, 3e-3, log=True)
        p["gamma"] = trial.suggest_categorical(
            "gamma", [0.95, 0.975, 0.99, 0.995, 1.0])
        p["batch_size"] = trial.suggest_categorical(
            "batch_size", [32, 64, 128, 256, 512])
        p["gradient_steps_per_iter"] = trial.suggest_categorical(
            "gradient_steps_per_iter", [10, 20, 30, 50])
        p["epsilon_decay_episodes"] = trial.suggest_categorical(
            "epsilon_decay_episodes", [1000, 2000, 4000, 8000])
        p["target_network_update_freq"] = trial.suggest_categorical(
            "target_network_update_freq", [10, 25, 50, 100, 200, 400])
        p["replay_buffer_capacity"] = trial.suggest_categorical(
            "replay_buffer_capacity", [10_000, 25_000, 100_000, 400_000])
        p["double_q"] = trial.suggest_categorical("double_q", [False, True])
        p["grad_clip"] = trial.suggest_categorical("grad_clip", [1.0, 10.0])
        if mode.startswith("average"):
            p["average_interval"] = trial.suggest_categorical(
                "average_interval", [1, 5, 10, 25, 50])
        if mode == "qmix":
            p["mixing_embed_dim"] = trial.suggest_categorical(
                "mixing_embed_dim", [8, 16, 32, 64])
    p["hidden"] = trial.suggest_categorical(
        "hidden", ["64-32", "64-64", "128-64", "256-128", "256-256"])
    return p


def space_distributions(mode: str, wide: bool) -> dict:
    """Optuna distributions of the search space of `mode`."""
    trial = optuna.create_study().ask()
    suggest(trial, mode, wide)
    return dict(trial.distributions)


def to_training_config(params: dict) -> dict:
    """Search-space encoding -> training-config overrides (--hparams)."""
    config = dict(params)
    config["model"] = {"fcnet_hiddens": HIDDEN[config.pop("hidden")]}
    if "epsilon_decay_episodes" in config:
        config["epsilon_decay_iters"] = (
            config.pop("epsilon_decay_episodes") // Q_EPISODES_PER_ITER
        )
    return config


# ---------------------------------------------------------------------- #
# Storage and studies
# ---------------------------------------------------------------------- #
def study_name(cluster_env: str, mode: str) -> str:
    name = f"{cluster_env}__{mode}"
    return name + "__wide" if is_wide(cluster_env, mode) else name


def all_studies():
    return [(env, mode) for env in CLUSTER_ENVS for mode in MODES]


def storage() -> JournalStorage:
    os.makedirs(TUNE_ROOT, exist_ok=True)
    return JournalStorage(
        JournalFileBackend(os.path.join(TUNE_ROOT, "optuna_journal.log"))
    )


def load_study(store, cluster_env: str, mode: str,
               name: str = None) -> optuna.Study:
    """The study of (cluster_env, mode), or the one called `name`."""
    wide = name is None and is_wide(cluster_env, mode)
    return optuna.create_study(
        study_name=name or study_name(cluster_env, mode),
        storage=store,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=WIDE_TPE_STARTUP if wide else TPE_STARTUP,
            multivariate=True,
            constant_liar=True,
        ),
        pruner=optuna.pruners.PercentilePruner(
            PRUNER_PERCENTILE, n_startup_trials=PRUNER_STARTUP,
            n_warmup_steps=PRUNER_WARMUP_EVALS,
        ),
    )


class FileLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def ensure_studies(store):
    """
    Create the studies once, each with the default configuration queued; a
    wide study starts instead from the copies of its original study's trials
    (`sync_wide`).
    """
    with FileLock(os.path.join(TUNE_ROOT, "studies.lock")):
        existing = set(optuna.get_all_study_names(storage=store))
        for env, mode in all_studies():
            if study_name(env, mode) in existing:
                continue
            study = load_study(store, env, mode)
            if not is_wide(env, mode) or f"{env}__{mode}" not in existing:
                study.enqueue_trial(mode_defaults(mode, is_wide(env, mode)),
                                    user_attrs={"is_default": True})
        sync_wide(store)


def sync_wide(store):
    """
    Copy into every wide study the trials of its original study finished
    since the last copy (trials still running there when the wide study was
    created). Called with the studies lock held.
    """
    existing = set(optuna.get_all_study_names(storage=store))
    for env, mode in sorted(WIDE):
        original = f"{env}__{mode}"
        if original not in existing:
            continue
        wide = load_study(store, env, mode)
        copied = {t.user_attrs.get("copied_from")
                  for t in wide.get_trials(deepcopy=False)}
        distributions = space_distributions(mode, wide=True)
        fixed = wide_fixed(mode)
        for t in load_study(store, env, mode, name=original).get_trials(
                deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)):
            if t.number in copied:
                continue
            params = {**fixed, **t.params}
            wide.add_trial(optuna.trial.FrozenTrial(
                number=0, trial_id=0, state=t.state, value=t.value,
                datetime_start=t.datetime_start,
                datetime_complete=t.datetime_complete,
                params=params,
                distributions={k: distributions[k] for k in params},
                user_attrs={**t.user_attrs, "copied_from": t.number},
                system_attrs={},
                intermediate_values=dict(t.intermediate_values),
            ))


# ---------------------------------------------------------------------- #
# Running one training
# ---------------------------------------------------------------------- #
def read_evaluations(logdir: str) -> list:
    """Mean evaluation min-accuracy of every evaluation written so far."""
    paths = [
        os.path.join(root, "evaluations.json")
        for root, _, files in os.walk(logdir) if "evaluations.json" in files
    ]
    if not paths:
        return []
    try:
        with open(paths[0]) as f:
            evaluations = json.load(f)["evaluations"]
    except (json.JSONDecodeError, OSError):  # being written
        return None
    return [
        float(np.mean(e["custom_metrics"]["min_accuracy_mean"]))
        for e in evaluations
    ]


def slim_run(logdir: str):
    """Keep progress.csv, evaluations.json and the configs of a finished run."""
    for root, dirs, files in os.walk(logdir):
        for name in files:
            if name == "result.json" or name.startswith("events.out"):
                os.remove(os.path.join(root, name))
        if "checkpoints" in dirs:
            shutil.rmtree(os.path.join(root, "checkpoints"))


def run_training(cluster_env, mode, params, seed, run_dir, log_path,
                 on_evaluation=None, deadline=None):
    """
    Train one configuration; returns (status, evaluations), status in
    "complete", "pruned", "failed". `on_evaluation(step, value)` returns True
    to stop the run (pruning).
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = [
        PYTHON, "-m", "MultiCluster", *MODES[mode],
        "--cluster-env", cluster_env, "--clusters", str(MODE_CLUSTERS.get(mode, CLUSTERS)),
        "--seed", str(seed),
        "--episodes", str(TRIAL_EPISODES),
        "--eval-every-episodes", str(EVAL_EVERY_EPISODES),
        "--checkpoint-every-episodes", str(10 * TRIAL_EPISODES),
        "--eval-set", "validation", "--no-pyomo",
        "--hparams", json.dumps(to_training_config(params)),
        "--output-root", os.path.dirname(run_dir),
        "--run-name", os.path.basename(run_dir),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "CUDA_VISIBLE_DEVICES": ""}
    # --output-root/MultiCluster/<env>/<run-name> is the run's logdir.
    logdir = os.path.join(os.path.dirname(run_dir), "MultiCluster",
                          cluster_env, os.path.basename(run_dir))
    with open(log_path, "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)
    return watch(proc, logdir, on_evaluation, deadline)


class Adopted:
    """A training started by a previous worker (not a child): Popen-like."""

    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        if self.pid is not None:
            try:
                with open(f"/proc/{self.pid}/stat") as f:
                    zombie = f.read().rsplit(")", 1)[1].split()[0] == "Z"
                if not zombie:
                    return None
            except OSError:
                pass
            self.pid = None
        self.returncode = 0  # unknown: judged by the evaluations written
        return 0

    def wait(self, timeout=None):
        end = time.time() + (timeout or 1e9)
        while self.poll() is None:
            if time.time() > end:
                raise subprocess.TimeoutExpired("adopted", timeout)
            time.sleep(1)


def watch(proc, logdir, on_evaluation=None, deadline=None, reported=0):
    """Follow a training until it ends (see run_training)."""
    status = None
    evaluations = []
    while status is None:
        if proc.poll() is None:
            time.sleep(POLL_SECONDS)
        finished = proc.poll() is not None
        values = read_evaluations(logdir)
        if values is not None:
            evaluations = values
        while reported < min(len(evaluations), N_EVALS):
            reported += 1
            if on_evaluation and on_evaluation(reported, evaluations[reported - 1]):
                status = "pruned"
                break
        if status is None and deadline and time.time() > deadline and not finished:
            status = "failed"  # past the hard deadline
        if status is not None and not finished:
            pid = proc.pid
            os.killpg(pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(pid, signal.SIGKILL)
                proc.wait()
        elif status is None and finished:
            values = read_evaluations(logdir)
            evaluations = values if values is not None else evaluations
            status = (
                "complete"
                if proc.returncode == 0 and len(evaluations) >= N_EVALS
                else "failed"
            )
    slim_run(logdir)
    return status, evaluations, logdir


def find_training(run_dir: str):
    """Pid of the `python -m MultiCluster` run writing to run_dir, or None."""
    output_root, name = os.path.dirname(run_dir), os.path.basename(run_dir)
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = f.read().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in args]
        if ("MultiCluster" in args and "--run-name" in args
                and args[args.index("--run-name") + 1] == name
                and "--output-root" in args
                and args[args.index("--output-root") + 1] == output_root):
            return int(pid)
    return None


def adopt(store, worker_id: int):
    """
    Finish the search trials left running by a previous worker with the same
    id (workers restarted while their trainings went on): follow the training
    if it still runs, then report and tell the result as `search` does.
    """
    names = set(optuna.get_all_study_names(storage=store))
    for study_name_ in sorted(names):
        env = study_name_.split("__")[0]
        study = load_study(store, env, None, name=study_name_)
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            if t.user_attrs.get("worker") != worker_id:
                continue
            name = f"trial{t.number:04d}"
            run_dir = os.path.join(TUNE_ROOT, "search", study_name_, name)
            logdir = os.path.join(TUNE_ROOT, "search", study_name_,
                                  "MultiCluster", env, name)
            pid = find_training(run_dir)
            print(f"[{now()}] worker {worker_id}: adopt {study_name_} "
                  f"#{t.number} (pid {pid})", flush=True)
            trial = optuna.trial.Trial(study, t._trial_id)

            def on_evaluation(step, value, trial=trial,
                              done=dict(t.intermediate_values)):
                if step not in done:
                    trial.report(value, step)
                return trial.should_prune()

            status, evaluations, logdir = watch(
                Adopted(pid), logdir, on_evaluation)
            finish(study, trial, status, evaluations, logdir, worker_id)


def finish(study, trial, status, evaluations, logdir, worker_id):
    trial.set_user_attr("evaluations", evaluations)
    trial.set_user_attr("logdir", logdir)
    if status == "complete":
        study.tell(trial, objective_value(evaluations))
    elif status == "pruned":
        study.tell(trial, state=TrialState.PRUNED)
    else:
        study.tell(trial, state=TrialState.FAIL)
    print(f"[{now()}] worker {worker_id}: {study.study_name} #{trial.number} "
          f"{status} {evaluations[-OBJECTIVE_EVALS:]}", flush=True)


def objective_value(evaluations: list) -> float:
    return float(np.mean(evaluations[:N_EVALS][-OBJECTIVE_EVALS:]))


# ---------------------------------------------------------------------- #
# Phase 1: search
# ---------------------------------------------------------------------- #
def expected_minutes(study: optuna.Study) -> float:
    durations = [
        t.duration.total_seconds() / 60 for t in study.get_trials(
            deepcopy=False, states=(TrialState.COMPLETE,))
        if t.duration is not None
    ]
    return float(np.median(durations)) if durations else DEFAULT_TRIAL_MINUTES


def pick_study(store, search_until: float):
    """Study with the fewest trials whose next trial ends before the deadline."""
    candidates = []
    for env, mode in all_studies():
        study = load_study(store, env, mode)
        minutes = expected_minutes(study)
        if time.time() + 1.15 * minutes * 60 > search_until:
            continue
        # Copies into a wide study do not count: the wide space gets its own
        # share of trials.
        n_trials = sum("copied_from" not in t.user_attrs
                       for t in study.get_trials(deepcopy=False))
        candidates.append((n_trials, np.random.rand(), env, mode, study))
    if not candidates:
        return None
    return min(candidates)[2:]


def search(store, worker_id: int, search_until: float):
    while time.time() < search_until:
        with FileLock(os.path.join(TUNE_ROOT, "studies.lock")):
            sync_wide(store)
        picked = pick_study(store, search_until)
        if picked is None:
            break
        env, mode, study = picked
        trial = study.ask()
        # The queued default trial gets its fixed values from `suggest` too.
        params = suggest(trial, mode, is_wide(env, mode))
        name = f"trial{trial.number:04d}"
        run_dir = os.path.join(TUNE_ROOT, "search", study.study_name, name)
        log_path = os.path.join(TUNE_ROOT, "logs", study.study_name, name + ".log")
        trial.set_user_attr("worker", worker_id)
        trial.set_user_attr("log", log_path)
        print(f"[{now()}] worker {worker_id}: {study.study_name} #{trial.number} "
              f"{json.dumps(params)}", flush=True)

        def on_evaluation(step, value):
            trial.report(value, step)
            return trial.should_prune()

        status, evaluations, logdir = run_training(
            env, mode, params, SEARCH_SEED, run_dir, log_path, on_evaluation
        )
        finish(study, trial, status, evaluations, logdir, worker_id)


# ---------------------------------------------------------------------- #
# Phase 2: validation with VALIDATION_SEEDS
# ---------------------------------------------------------------------- #
def candidates_path():
    return os.path.join(TUNE_ROOT, "validate", "candidates.json")


def build_candidates(store) -> list:
    """Jobs (rank-major): best TOP_K configurations and the default one."""
    path = candidates_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with FileLock(path + ".lock"):
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        per_study = {}
        for env, mode in all_studies():
            study = load_study(store, env, mode)
            done = sorted(
                (t for t in study.get_trials(deepcopy=False,
                                             states=(TrialState.COMPLETE,))),
                key=lambda t: t.value, reverse=True,
            )
            chosen, seen = [], set()
            for t in done:
                key = json.dumps(t.params, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                chosen.append({"label": f"rank{len(chosen) + 1}",
                               "trial": t.number, "search_value": t.value,
                               "params": t.params})
                if len(chosen) == TOP_K:
                    break
            default = mode_defaults(mode, is_wide(env, mode))
            if json.dumps(default, sort_keys=True) not in seen:
                default_trial = next(
                    (t for t in done if t.user_attrs.get("is_default")), None)
                chosen.append({
                    "label": "default",
                    "trial": default_trial.number if default_trial else None,
                    "search_value": default_trial.value if default_trial else None,
                    "params": default,
                })
            else:
                for c in chosen:
                    if json.dumps(c["params"], sort_keys=True) == json.dumps(
                            default, sort_keys=True):
                        c["is_default"] = True
            per_study[study_name(env, mode)] = (env, mode, chosen)
        # rank1 of every study, then default, then rank2, ...
        order = ["rank1", "default"] + [f"rank{k}" for k in range(2, TOP_K + 1)]
        jobs = []
        for label in order:
            for seed in VALIDATION_SEEDS:
                for name, (env, mode, chosen) in per_study.items():
                    for c in chosen:
                        if c["label"] == label:
                            jobs.append({"study": name, "cluster_env": env,
                                         "mode": mode, "seed": seed, **c})
        with open(path, "w") as f:
            json.dump(jobs, f, indent=2)
        return jobs


def job_id(job) -> str:
    return f"{job['study']}__{job['label']}__seed{job['seed']}"


def validate(store, worker_id: int, validate_until: float, hard_deadline: float):
    jobs = build_candidates(store)
    claims = os.path.join(TUNE_ROOT, "validate", "claims")
    results = os.path.join(TUNE_ROOT, "validate", "results")
    os.makedirs(claims, exist_ok=True)
    os.makedirs(results, exist_ok=True)
    minutes = {}
    for job in jobs:
        if time.time() >= validate_until:
            break
        key = (job["cluster_env"], job["mode"])
        if key not in minutes:
            minutes[key] = expected_minutes(load_study(store, *key))
        if time.time() + 1.15 * minutes[key] * 60 > validate_until:
            continue
        try:
            fd = os.open(os.path.join(claims, job_id(job)),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(worker_id).encode())
            os.close(fd)
        except FileExistsError:
            continue
        print(f"[{now()}] worker {worker_id}: validate {job_id(job)}", flush=True)
        run_dir = os.path.join(TUNE_ROOT, "validate", "runs", job["study"],
                               f"{job['label']}_seed{job['seed']}")
        log_path = os.path.join(TUNE_ROOT, "logs", "validate",
                                job_id(job) + ".log")
        status, evaluations, logdir = run_training(
            job["cluster_env"], job["mode"], job["params"], job["seed"],
            run_dir, log_path, deadline=hard_deadline,
        )
        with open(os.path.join(results, job_id(job) + ".json"), "w") as f:
            json.dump({**job, "status": status, "evaluations": evaluations,
                       "value": objective_value(evaluations)
                       if status == "complete" else None,
                       "logdir": logdir}, f, indent=2)
        print(f"[{now()}] worker {worker_id}: validate {job_id(job)} {status}",
              flush=True)


# ---------------------------------------------------------------------- #
# Phase 3: report
# ---------------------------------------------------------------------- #
def report(store):
    import pandas as pd

    rows = []
    results_dir = os.path.join(TUNE_ROOT, "validate", "results")
    if os.path.isdir(results_dir):
        for name in sorted(os.listdir(results_dir)):
            with open(os.path.join(results_dir, name)) as f:
                rows.append(json.load(f))
    validated = pd.DataFrame(rows)

    summary, best = [], {}
    for env, mode in all_studies():
        study = load_study(store, env, mode)
        trials = study.get_trials(deepcopy=False)
        counts = {s.name: sum(t.state == s for t in trials) for s in
                  (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL,
                   TrialState.RUNNING)}
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        default = next((t for t in complete if t.user_attrs.get("is_default")), None)
        top = max(complete, key=lambda t: t.value) if complete else None
        row = {
            "cluster_env": env, "mode": mode, **counts,
            "search_best": top.value if top else np.nan,
            "search_default": default.value if default else np.nan,
        }
        choice = None
        if len(validated):
            v = validated[(validated["study"] == study.study_name)
                          & (validated["status"] == "complete")]
            for label, group in v.groupby("label"):
                row[f"val_{label}_mean"] = group["value"].mean()
                row[f"val_{label}_std"] = (
                    group["value"].std(ddof=1) if len(group) > 1 else np.nan)
                row[f"val_{label}_seeds"] = len(group)
            tuned = v[v["label"] != "default"]
            # Only configurations validated on every seed compete (the
            # default included), so that the means are comparable.
            full = tuned.groupby("label").filter(
                lambda g: len(g) == len(VALIDATION_SEEDS))
            if len(full):
                label = full.groupby("label")["value"].mean().idxmax()
                choice = ("validated", label,
                          full[full["label"] == label].iloc[0]["params"])
                d = v[v["label"] == "default"]
                if (len(d) == len(VALIDATION_SEEDS)
                        and d["value"].mean() >= full[full["label"] == label]["value"].mean()):
                    choice = ("validated", "default",
                              mode_defaults(mode, is_wide(env, mode)))
        if choice is None and top is not None:
            choice = ("search only (1 seed)", "rank1", top.params)
        if choice is not None:
            row["chosen"] = f"{choice[1]} ({choice[0]})"
            best.setdefault(env, {})[mode] = to_training_config(choice[2])
            row["chosen_params"] = json.dumps(choice[2])
        summary.append(row)

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(TUNE_ROOT, "summary.csv"), index=False)
    with open(os.path.join(TUNE_ROOT, "best_hparams.json"), "w") as f:
        json.dump(best, f, indent=2)
    if len(validated):
        validated.drop(columns=["evaluations"]).to_csv(
            os.path.join(TUNE_ROOT, "validation_runs.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summary.drop(columns=["chosen_params"], errors="ignore")
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWritten {TUNE_ROOT}/summary.csv and best_hparams.json")


def status(store):
    print(f"[{now()}]")
    for env, mode in all_studies():
        study = load_study(store, env, mode)
        trials = study.get_trials(deepcopy=False)
        n = {s: sum(t.state == s for t in trials) for s in TrialState}
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        best = max((t.value for t in complete), default=float("nan"))
        default = next((t.value for t in complete
                        if t.user_attrs.get("is_default")), float("nan"))
        print(f"{study.study_name:32s} complete {n[TrialState.COMPLETE]:3d} "
              f"pruned {n[TrialState.PRUNED]:3d} running {n[TrialState.RUNNING]:2d} "
              f"failed {n[TrialState.FAIL]:2d}  best {best:.4f}  "
              f"default {default:.4f}  ~{expected_minutes(study):.0f} min/trial")
    claims = os.path.join(TUNE_ROOT, "validate", "claims")
    results = os.path.join(TUNE_ROOT, "validate", "results")
    if os.path.isdir(claims):
        print(f"validation: {len(os.listdir(results))} finished, "
              f"{len(os.listdir(claims))} started")


def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def parse_time(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%d %H:%M").timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("worker", "status", "report"))
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--search-until", help='"YYYY-MM-DD HH:MM"')
    parser.add_argument("--validate-until", help='"YYYY-MM-DD HH:MM"')
    parser.add_argument("--hard-deadline", default=None,
                        help='"YYYY-MM-DD HH:MM": validation runs still '
                             'running are stopped (default: validate-until '
                             '+ 20 min)')
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    store = storage()
    ensure_studies(store)
    if args.command == "status":
        return status(store)
    if args.command == "report":
        return report(store)

    np.random.seed(os.getpid())
    search_until = parse_time(args.search_until)
    validate_until = parse_time(args.validate_until)
    hard_deadline = (parse_time(args.hard_deadline) if args.hard_deadline
                     else validate_until + 20 * 60)
    adopt(store, args.worker_id)
    search(store, args.worker_id, search_until)
    # Every worker waits for the end of the search phase, so that the
    # candidates are chosen from all the trials finished by then.
    while time.time() < search_until:
        time.sleep(30)
    validate(store, args.worker_id, validate_until, hard_deadline)
    print(f"[{now()}] worker {args.worker_id}: done", flush=True)


if __name__ == "__main__":
    main()
