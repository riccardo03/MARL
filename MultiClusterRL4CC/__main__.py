"""
Train n clusters with the federated or gossip experiment of RL4CC.

The RL4CC classes are used unchanged, with their default settings:
  - federated (FederatedTrainingExperiment): at the end of every round the
    weights of all clusters are averaged and every cluster starts the next
    round from the mean;
  - gossip (GossipTrainingExperiment): at the end of every round each cluster
    takes the mean of ``n_models_to_share`` neighbours drawn at random (RL4CC
    default: 1, so it takes the model of one random neighbour), on a fully
    connected neighbourhood (``--neighborhood full``, default) or on the ring
    of MultiClusterQ (``--neighborhood ring``: neighbours k-1 and k+1); with
    ``--merge-strategy average`` the cluster's own model is part of the mean.
    On the ring, ``--n-models-to-share 2 --merge-strategy average`` is the
    averaging of MultiClusterQ ``--average-topology ring``.

A round lasts ``--average-interval`` training iterations, as the interval
between two averages of MultiClusterQ ``--sharing average``; the algorithm is
MultiClusterQ with ``sharing="none"`` (see algorithm.py) and the same
environment, training configuration and seeding as ``python -m MultiCluster``.

Usage (from the repository root):
    python -m MultiClusterRL4CC --protocol federated --clusters 4 --seed 28
    python -m MultiClusterRL4CC --protocol gossip --clusters 8 --seed 28 \
        --best-hparams OUTPUT_TUNE/best_hparams.json
    python -m MultiClusterRL4CC --protocol gossip --clusters 8 --seed 28 \
        --neighborhood ring --n-models-to-share 2 --merge-strategy average

Output: <output-root>/MultiClusterRL4CC/<cluster_env>/<run name>/
"""
import argparse
import json
import math
import os
import random
from argparse import Namespace

import numpy as np
import ray
import torch
from RL4CC.experiments import gossip_train
from RL4CC.experiments.federated_train import FederatedTrainingExperiment
from RL4CC.experiments.gossip_train import GossipTrainingExperiment

from Combined_Reward.generator import Generator
from MultiCluster.__main__ import load_hparams
from MultiCluster.config import (
    CLUSTER_ENV_CONFIG,
    TEST_SET_SIZE,
    TRAINING_CONFIG,
    VALIDATION_SET_PATH,
)
from MultiCluster.env import CLUSTER_ENVS

from .algorithm import ALGORITHM_NAME

PROTOCOLS = {
    # protocol: (experiment class, short name, MultiClusterQ mode whose
    # tuned hyperparameters are used with --best-hparams)
    "federated": (FederatedTrainingExperiment, "fed", "average-full"),
    "gossip": (GossipTrainingExperiment, "gossip", "average-ring"),
}
NEIGHBORHOODS = ("full", "ring")
# Same numbers of clusters as the MultiClusterQ averaging runs
# (run_multicluster.sh): 4 for full averaging, 8 for gossip.
DEFAULT_CLUSTERS = {"federated": 4, "gossip": 8}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Federated / gossip training with the RL4CC experiments"
    )
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), required=True)
    parser.add_argument("--cluster-env", choices=tuple(CLUSTER_ENVS),
                        default="Combined_Reward")
    parser.add_argument("--clusters", type=int, default=None,
                        help="default: 4 (federated), 8 (gossip)")
    parser.add_argument("--seed", type=int, default=28,
                        help="training problems, initialisation, "
                             "exploration, sampling and, for gossip, the "
                             "draw of the neighbours")
    parser.add_argument("--average-interval", type=int, default=None,
                        help="training iterations per round (the interval "
                             "between two averages; default: the tuned value "
                             "with --best-hparams/--hparams, else 10; when "
                             "given, it replaces the tuned value)")
    parser.add_argument("--n-models-to-share", type=int, default=None,
                        help="gossip only; default: the RL4CC default (1)")
    parser.add_argument("--merge-strategy", choices=("overwrite", "average"),
                        default=None,
                        help="gossip only; overwrite: mean of the drawn "
                             "neighbours; average: the cluster's own model "
                             "is included in the mean; default: the RL4CC "
                             "default (overwrite)")
    parser.add_argument("--neighborhood", choices=NEIGHBORHOODS,
                        default=None,
                        help="gossip only: full (default, every other "
                             "cluster) or ring (clusters k-1 and k+1, the "
                             "ring of MultiClusterQ --average-topology ring)")
    parser.add_argument("--episodes", type=int, default=20000,
                        help="training budget in episodes")
    parser.add_argument("--eval-every-episodes", type=int, default=2000)
    parser.add_argument("--checkpoint-every-episodes", type=int, default=4000)
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="default: one pass over the test set")
    parser.add_argument("--hparams", default=None,
                        help="training-config overrides, as a JSON object or "
                             "the path of a JSON file")
    parser.add_argument("--best-hparams", default=None,
                        help="best_hparams.json of MultiCluster/tune.py: the "
                             "entry of average-full (federated) or "
                             "average-ring (gossip) is applied")
    parser.add_argument("--eval-set", choices=("test", "validation"),
                        default="test")
    parser.add_argument("--no-pyomo", action="store_true",
                        help="skip the Pyomo reference at evaluation")
    parser.add_argument("--no-prune", action="store_true",
                        help="keep the weights of every round and every "
                             "checkpoint written by RL4CC (10-20 GB per "
                             "run, see callbacks.py)")
    parser.add_argument("--output-root", default="OUTPUT_RL4CC")
    parser.add_argument("--run-name", default=None,
                        help="default: derived from the options")
    args = parser.parse_args()
    if args.clusters is None:
        args.clusters = DEFAULT_CLUSTERS[args.protocol]
    if args.protocol != "gossip" and args.n_models_to_share is not None:
        parser.error("--n-models-to-share is a gossip option")
    if args.protocol != "gossip" and args.merge_strategy is not None:
        parser.error("--merge-strategy is a gossip option")
    if args.protocol != "gossip" and args.neighborhood is not None:
        parser.error("--neighborhood is a gossip option")
    return args


def neighborhood(agents: list, topology: str) -> dict:
    """Neighbours of every cluster, as GossipTrainingExperiment reads them.

    full: every other cluster, as the example of the RL4CC documentation;
    ring: clusters k-1 and k+1 (modulo n), the neighbours of cluster k in
          MultiClusterQ ``--average-topology ring`` (one neighbour with 2
          clusters).
    """
    n = len(agents)
    if topology == "full":
        return {agent: [other for other in agents if other != agent]
                for agent in agents}
    return {
        agents[k]: [agents[j] for j in sorted({(k - 1) % n, (k + 1) % n} - {k})]
        for k in range(n)
    }


def run_name(args: argparse.Namespace) -> str:
    name = f"rl4cc-{PROTOCOLS[args.protocol][1]}{args.average_interval}"
    if args.neighborhood == "ring":
        name += "-ring"  # part of the variant in compare.py, not a tag
    if args.n_models_to_share is not None:
        name += f"-m{args.n_models_to_share}"
    if args.merge_strategy == "average":
        name += "-avg"  # part of the variant in compare.py, not a tag
    if args.hparams or args.best_hparams:
        name += "-tuned"
    return f"{name}_n{args.clusters}_seed{args.seed}"


def tuned_hparams(args: argparse.Namespace) -> dict:
    """--best-hparams / --hparams, read as `python -m MultiCluster` does."""
    topology = "full" if args.protocol == "federated" else "ring"
    return load_hparams(Namespace(
        best_hparams=args.best_hparams, hparams=args.hparams,
        cluster_env=args.cluster_env, algorithm="q", sharing="average",
        average_topology=topology,
    ))


def build_exp_config(args: argparse.Namespace) -> dict:
    hparams = dict(tuned_hparams(args))
    tuned_interval = hparams.pop("average_interval", None)
    if args.average_interval is None:
        args.average_interval = int(tuned_interval or 10)
    elif tuned_interval is not None:
        print(f"[MultiClusterRL4CC] --average-interval {args.average_interval} "
              f"replaces the tuned value {tuned_interval}", flush=True)
    agents = [f"cluster_{k}" for k in range(args.clusters)]
    eval_episodes = args.eval_episodes or TEST_SET_SIZE // args.clusters

    env_config = {
        "env_name": "MultiClusterEnv",
        "agents": agents,
        "cluster_env": args.cluster_env,
        "data": Generator(seed=args.seed).generate_data(),
        "seed": args.seed,
        **CLUSTER_ENV_CONFIG,
    }
    if args.protocol == "gossip":
        env_config["neighborhood"] = neighborhood(
            agents, args.neighborhood or "full")
    if args.eval_set == "validation":
        env_config["test_set_path"] = VALIDATION_SET_PATH
    if args.no_pyomo:
        env_config["pyomo_reference"] = False

    # MultiClusterQ defaults with sharing="none": the experiment does the
    # sharing. Same handling of the tuned hyperparameters as MultiCluster.
    training_config = {
        **TRAINING_CONFIG, "sharing": "none", "mixer": "vdn",
        "mask_inactive_agents": True,
    }
    model = {**training_config["model"], **hparams.pop("model", {})}
    training_config.update(hparams)
    training_config["model"] = model
    if hparams:
        print(f"[MultiClusterRL4CC] hyperparameters: {json.dumps(hparams)}",
              flush=True)

    per_iter = int(training_config["episodes_per_iter"])
    iterations = max(1, args.episodes // per_iter)
    interval = args.average_interval
    if iterations % interval:
        raise SystemExit(
            f"{iterations} iterations ({args.episodes} episodes / "
            f"{per_iter}) are not a whole number of rounds of {interval}"
        )
    rounds = iterations // interval
    eval_interval = max(1, args.eval_every_episodes // per_iter)
    checkpoint_interval = max(1, args.checkpoint_every_episodes // per_iter)
    if not args.no_prune:
        # Read by MultiClusterRL4CCCallbacks (ignored by the environment):
        # the round weights and checkpoints are kept every checkpoint
        # interval, see callbacks.py.
        env_config["rl4cc_keep_rounds_every"] = (
            math.lcm(interval, checkpoint_interval) // interval
        )
        env_config["rl4cc_keep_checkpoints_every"] = checkpoint_interval
    print(f"[MultiClusterRL4CC] {args.protocol}: {rounds} rounds x "
          f"{interval} iterations = {iterations} iterations "
          f"({iterations * per_iter} episodes)", flush=True)

    # Same Ray configuration as `python -m MultiCluster`.
    ray_config = {
        "resources": {
            "num_gpus_master": int(torch.cuda.is_available()),
            "num_cpus_master": 1,
        },
        "rollouts": {"num_rollout_workers": 0},
        "training": training_config,
        "exploration": {"explore": False},
        "evaluation": {
            "evaluation_duration_per_worker": eval_episodes,
            "evaluation_duration_unit": "episodes",
            "always_attach_evaluation_results": False,
        },
        "reporting": {"keep_per_episode_custom_metrics": True},
        # MultiClusterCallbacks, plus pruning of the per-round files.
        "callbacks": "MultiClusterRL4CC.callbacks.MultiClusterRL4CCCallbacks",
    }

    exp_config = {
        "algorithm": ALGORITHM_NAME,
        "env_config": env_config,
        "ray_config": ray_config,
        "logdir": os.path.join(
            args.output_root, __package__, args.cluster_env,
            args.run_name or run_name(args)
        ),
        "evaluation_interval": eval_interval,
        "checkpoint_interval": checkpoint_interval,
        "stopping_criteria": {
            "max_federation_rounds": rounds,
            "max_iterations": interval,
        },
    }
    if args.protocol == "gossip":
        # Seed of the neighbour draws (RL4CC default: 4850 for every run).
        exp_config["exp_seed"] = args.seed
        if args.n_models_to_share is not None:
            exp_config["n_models_to_share"] = args.n_models_to_share
        if args.merge_strategy is not None:
            # Older versions of RL4CC ignore the option and overwrite.
            if (args.merge_strategy != "overwrite"
                    and not hasattr(gossip_train, "MERGE_STRATEGIES")):
                raise SystemExit(
                    f"--merge-strategy {args.merge_strategy}: not supported "
                    f"by the installed RL4CC ({gossip_train.__file__}); "
                    f"install a version with `merge_strategy`"
                )
            exp_config["merge_strategy"] = args.merge_strategy
    return exp_config


def main():
    args = parse_args()
    # Before seeding: ray.init() draws its ports from Python's global `random`,
    # and draws again if a port is taken (parallel runs), which would change
    # the random stream of training from run to run.
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False)
    # Same seeding as `python -m MultiCluster`: training runs in this process.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    exp_config = build_exp_config(args)
    experiment_class = PROTOCOLS[args.protocol][0]
    experiment_class(exp_config=exp_config).run()


if __name__ == "__main__":
    main()
