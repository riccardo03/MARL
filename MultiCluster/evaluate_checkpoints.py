"""
Checkpoint selection on the validation set, then one test evaluation of the
selected checkpoint.

For one finished run (OUTPUT/MultiCluster/<cluster_env>/<run>/<trial>/):
  1. every checkpoint saved during training (except the one of iteration 1,
     the untrained networks) is evaluated on the VALIDATION problems
     (validation_sets_SML.pkl, no Pyomo), greedy, weights frozen;
  2. the checkpoint with the best validation min-accuracy is selected (ties:
     the earliest);
  3. only that checkpoint, and the last one (end of training, for the
     comparison), are evaluated on the TEST problems (test_sets_SML.pkl, same
     fixed noise, Pyomo from the cache).
The test set plays no part in the choice.

Every evaluation uses a freshly built algorithm: RLlib keeps an episode
started at the end of an evaluation for the next one, which would shift the
problems by one. Built anew, the evaluation plays the problems of the set in
order from the first. The test evaluations of the training (evaluations.json)
play the same problems but start with such a carried-over episode, which is
sometimes counted as violated: they can differ from these by one episode in
300, so the end of training is re-evaluated here as well.

Usage (from the repository root):
    .venv/bin/python -m MultiCluster.evaluate_checkpoints RUN_DIR [RUN_DIR ...]
        RUN_DIR: OUTPUT/MultiCluster/<cluster_env>/<run> (or its trial folder)
    --force   recompute even if checkpoint_eval.json exists
Output: <trial folder>/checkpoint_eval.json
"""
import argparse
import glob
import json
import os
import random
import shutil
import tempfile
import time

import numpy as np
import ray
import torch
from RL4CC.algorithms.algorithm import Algorithm

import MultiCluster  # noqa: F401  (registers the env and the algorithms)
from Combined_Reward.generator import Generator

from .config import TEST_SET_PATH, VALIDATION_SET_PATH

METRICS = ("min_accuracy_mean", "violation_rate",
           "pyomo_min_accuracy_mean", "pyomo_violation_rate")


def trial_dir(path: str) -> str:
    if os.path.isdir(os.path.join(path, "checkpoints")):
        return path
    found = glob.glob(os.path.join(path, "*", "checkpoints"))
    if len(found) != 1:
        raise FileNotFoundError(f"{path}: expected one trial folder, "
                                f"found {len(found)}")
    return os.path.dirname(found[0])


def build(exp: dict, eval_set: str, logdir: str) -> Algorithm:
    """The run's algorithm, with its evaluation environment on `eval_set`."""
    env_config = dict(exp["env_config"])
    # The training problems as __main__ generated them (the JSON copy turns
    # tuples into lists).
    env_config["data"] = Generator(seed=env_config["seed"]).generate_data()
    if eval_set == "validation":
        env_config["test_set_path"] = VALIDATION_SET_PATH
        env_config["pyomo_reference"] = False
    else:
        env_config["test_set_path"] = TEST_SET_PATH
    algo = Algorithm(
        algo_name=exp["algorithm"],
        env_config=env_config,
        ray_config=exp["ray_config"],
        logdir=logdir,
        eval_interval=exp["evaluation_interval"],
        multiagent=True,
    )
    algo.build()
    return algo


def evaluate(exp: dict, eval_set: str, checkpoint: str, logdir: str) -> dict:
    seed = int(exp["env_config"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    algo = build(exp, eval_set, logdir)
    try:
        algo.algo.restore(checkpoint)
        result = algo.evaluate()
    finally:
        algo.stop()
    custom = (result.get("evaluation", result).get("custom_metrics")
              or result["env_runner_results"]["custom_metrics"])
    return {m: float(np.mean(custom[m])) for m in METRICS if m in custom}


def run(path: str, force: bool):
    trial = trial_dir(path)
    out = os.path.join(trial, "checkpoint_eval.json")
    if os.path.exists(out) and not force:
        print(f"skip (done): {out}", flush=True)
        return
    exp = json.load(open(os.path.join(trial, "complete_config",
                                      "exp_config.json")))
    per_iter = int(exp["ray_config"]["training"]["episodes_per_iter"])
    checkpoints = sorted(
        (int(os.path.basename(c)), c)
        for c in glob.glob(os.path.join(trial, "checkpoints", "*"))
        if os.path.basename(c).isdigit() and int(os.path.basename(c)) > 1
    )
    tmp = tempfile.mkdtemp(prefix="ckpt_eval_")
    t0 = time.time()
    result = {"trial": os.path.abspath(trial), "episodes_per_iter": per_iter,
              "validation": [], "selection": "max validation min-accuracy"}
    try:
        for it, ckpt in checkpoints:
            t = time.time()
            metrics = evaluate(exp, "validation", ckpt, tmp)
            result["validation"].append(
                {"iteration": it, "episodes": it * per_iter, **metrics})
            print(f"  validation {it * per_iter:>7} episodes: min-accuracy "
                  f"{metrics['min_accuracy_mean']:.4f}, violations "
                  f"{metrics['violation_rate']:.3f} ({time.time() - t:.1f}s)",
                  flush=True)
        best = max(result["validation"],
                   key=lambda r: (r["min_accuracy_mean"], -r["iteration"]))
        result["selected"] = {"iteration": best["iteration"],
                              "episodes": best["episodes"]}

        ckpt = dict(checkpoints)
        t = time.time()
        result["test_selected"] = evaluate(exp, "test", ckpt[best["iteration"]], tmp)
        print(f"  test of {best['episodes']} episodes: "
              f"{json.dumps(result['test_selected'])} "
              f"({time.time() - t:.1f}s)", flush=True)
        last_it = checkpoints[-1][0]
        result["last"] = {"iteration": last_it, "episodes": last_it * per_iter}
        result["test_last"] = evaluate(exp, "test", ckpt[last_it], tmp)
        print(f"  test of last checkpoint ({last_it * per_iter}): "
              f"{json.dumps(result['test_last'])}", flush=True)
        # The training's own last test evaluation, for reference.
        evals = json.load(open(os.path.join(trial, "evaluations.json")))
        last = evals["evaluations"][-1]
        result["test_training_last"] = {
            "iteration": last["after_training_iteration"],
            **{m: float(np.mean(last["custom_metrics"][m]))
               for m in METRICS if m in last["custom_metrics"]},
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    result["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"done in {result['seconds']}s: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False)
    for path in args.runs:
        print(f"[evaluate_checkpoints] {path}", flush=True)
        run(path, args.force)


if __name__ == "__main__":
    main()
