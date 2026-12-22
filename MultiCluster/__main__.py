"""
Train n independent clusters, choosing what the clusters share during
learning.

Usage (from the repository root):
    python -m MultiCluster --sharing none                  # IQL baseline
    python -m MultiCluster --sharing params                # one shared network
    python -m MultiCluster --sharing buffer                # shared experience
    python -m MultiCluster --sharing average --average-topology ring
    python -m MultiCluster --sharing mixer --mixer qmix    # VDN / QMIX
    python -m MultiCluster --algorithm ppo --critic shared    # shared critic
    python -m MultiCluster --algorithm ppo --critic separate  # IPPO baseline

Output: OUTPUT/MultiCluster/<cluster_env>/<run name>/
"""
import argparse
import json
import os
import random

import numpy as np
import ray
import torch
from RL4CC.experiments.train import TrainingExperiment

from Combined_Reward.generator import Generator

from .algorithms import ALGORITHM_NAME, AVERAGE_TOPOLOGIES, SHARING_MODES
from .config import (
    CLUSTER_ENV_CONFIG,
    PPO_TRAINING_CONFIG,
    TEST_SET_SIZE,
    TRAINING_CONFIG,
    VALIDATION_SET_PATH,
)
from .env import CLUSTER_ENVS
from .ppo import CRITIC_MODES, PPO_ALGORITHM_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train n clusters with the chosen sharing mode"
    )
    parser.add_argument("--algorithm", choices=("q", "ppo"), default="q",
                        help="q: MultiClusterQ (--sharing, --mixer, "
                             "--average-*); ppo: MultiClusterPPO (--critic)")
    parser.add_argument("--critic", choices=CRITIC_MODES, default="shared",
                        help="used only with --algorithm ppo")
    parser.add_argument("--sharing", choices=SHARING_MODES, default="none")
    parser.add_argument("--mixer", choices=("vdn", "qmix"), default="vdn",
                        help="used only with --sharing mixer")
    parser.add_argument("--average-interval", type=int, default=None,
                        help="iterations between weight averages (default: "
                             "the tuned value with --best-hparams/--hparams, "
                             "else 10; when given, it replaces the tuned "
                             "value)")
    parser.add_argument("--average-topology", choices=AVERAGE_TOPOLOGIES,
                        default="full")
    parser.add_argument("--replay-capacity", type=int, default=None,
                        help="replay buffer size in transitions (default: "
                             "TRAINING_CONFIG)")
    parser.add_argument("--double-q", action="store_true",
                        help="Double DQN target (every sharing mode)")
    parser.add_argument("--mask-inactive-agents",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="per-cluster terminal transitions, no-op steps "
                             "left out of the loss and, with a mixer, out of "
                             "Q_tot (default); --no-mask-inactive-agents "
                             "uses the episode-wide done flag")
    parser.add_argument("--cluster-env", choices=tuple(CLUSTER_ENVS),
                        default="Combined_Reward")
    parser.add_argument("--clusters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="default: one pass over the test set")
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--episodes", type=int, default=None,
                        help="training budget in episodes: overrides "
                             "--iterations (iterations = episodes / "
                             "episodes_per_iter of the algorithm)")
    parser.add_argument("--eval-every-episodes", type=int, default=None,
                        help="with --episodes: overrides --eval-interval")
    parser.add_argument("--checkpoint-every-episodes", type=int, default=None,
                        help="with --episodes: overrides "
                             "--checkpoint-interval")
    parser.add_argument("--hparams", default=None,
                        help="training-config overrides, as a JSON object or "
                             "the path of a JSON file (MultiCluster/tune.py)")
    parser.add_argument("--best-hparams", default=None,
                        help="JSON file {cluster_env: {mode: hparams}} "
                             "written by MultiCluster/tune.py: the entry of "
                             "this run's mode is applied as --hparams")
    parser.add_argument("--eval-set", choices=("test", "validation"),
                        default="test",
                        help="validation: problems used for hyperparameter "
                             "search, never the test set")
    parser.add_argument("--no-pyomo", action="store_true",
                        help="skip the Pyomo reference at evaluation")
    parser.add_argument("--output-root", default="OUTPUT")
    parser.add_argument("--run-name", default=None,
                        help="default: derived from the options")
    return parser.parse_args()


def mode_key(args: argparse.Namespace) -> str:
    """Name of the sharing mode, without its tunable options."""
    if args.algorithm == "ppo":
        return f"ppo-{args.critic}"
    if args.sharing == "mixer":
        return args.mixer
    if args.sharing == "average":
        return f"average-{args.average_topology}"
    return args.sharing


def load_hparams(args: argparse.Namespace) -> dict:
    """Hyperparameters of --best-hparams, then those of --hparams."""
    hparams = {}
    if args.best_hparams:
        with open(args.best_hparams) as f:
            best = json.load(f)
        entry = best.get(args.cluster_env, {}).get(mode_key(args))
        if entry is None:
            raise KeyError(f"no hyperparameters for {args.cluster_env}/"
                           f"{mode_key(args)} in {args.best_hparams}")
        hparams.update(entry)
    if args.hparams:
        if os.path.exists(args.hparams):
            with open(args.hparams) as f:
                hparams.update(json.load(f))
        else:
            hparams.update(json.loads(args.hparams))
    return hparams


def run_name(args: argparse.Namespace) -> str:
    sharing = args.sharing
    if args.algorithm == "ppo":
        sharing = f"ppo-{args.critic}"
    elif args.sharing == "mixer":
        sharing = args.mixer
    elif args.sharing == "average":
        sharing = f"average-{args.average_topology}{args.average_interval}"
    if args.algorithm == "q":
        if args.replay_capacity is not None:
            sharing += f"-buf{args.replay_capacity // 1000}k"
        if args.double_q:
            sharing += "-ddqn"
        if not args.mask_inactive_agents:
            sharing += "-nocdone"  # from cluster_done, its former name
    if args.hparams or args.best_hparams:
        sharing += "-tuned"
    return f"{sharing}_n{args.clusters}_seed{args.seed}"


def main():
    args = parse_args()
    hparams = dict(load_hparams(args))
    # --average-interval, when given, replaces the tuned value (removed from
    # hparams, which would otherwise overwrite it in the training config).
    tuned_interval = hparams.pop("average_interval", None)
    if args.average_interval is None:
        args.average_interval = int(tuned_interval or 10)
    elif tuned_interval is not None:
        print(f"[MultiCluster] --average-interval {args.average_interval} "
              f"replaces the tuned value {tuned_interval}", flush=True)
    # One local Ray instance per run, and many runs share the machine: left
    # to RLlib, ray.init() reserves every core and pre-starts one idle worker
    # process per core (48 per run). Training and evaluation run in this
    # process (no rollout or evaluation workers), so 2 CPUs are enough.
    # Before seeding: ray.init() draws its ports from Python's global `random`,
    # and draws again if a port is taken (parallel runs), which would change
    # the random stream of training from run to run.
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False)
    # Training runs in this process (no rollout workers): seeding here makes
    # network initialisation, exploration and minibatch sampling depend on
    # --seed, not only the environment data.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # The GPU is chosen with CUDA_VISIBLE_DEVICES (run_multicluster.sh): the
    # networks go on the GPU whenever one is visible, on the CPU otherwise.
    use_gpu = torch.cuda.is_available()
    print(f"[MultiCluster] device: "
          f"{torch.cuda.get_device_name(0) if use_gpu else 'cpu'}", flush=True)
    agents = [f"cluster_{k}" for k in range(args.clusters)]
    # Every cluster gets 1/n of the test set: by default one pass over it.
    eval_episodes = args.eval_episodes or TEST_SET_SIZE // args.clusters

    env_config = {
        "env_name": "MultiClusterEnv",
        "agents": agents,
        "cluster_env": args.cluster_env,
        "data": Generator(seed=args.seed).generate_data(),
        "seed": args.seed,
        **CLUSTER_ENV_CONFIG,
    }
    if args.eval_set == "validation":
        env_config["test_set_path"] = VALIDATION_SET_PATH
    if args.no_pyomo:
        env_config["pyomo_reference"] = False

    if args.algorithm == "ppo":
        algorithm = PPO_ALGORITHM_NAME
        training_config = {**PPO_TRAINING_CONFIG, "critic": args.critic}
    else:
        algorithm = ALGORITHM_NAME
        training_config = {
            **TRAINING_CONFIG,
            "sharing": args.sharing,
            "mixer": args.mixer if args.sharing == "mixer" else "vdn",
            "average_interval": args.average_interval,
            "average_topology": args.average_topology,
            "double_q": args.double_q,
            "mask_inactive_agents": args.mask_inactive_agents,
        }
        if args.replay_capacity is not None:
            training_config["replay_buffer_capacity"] = args.replay_capacity
    # Tuned hyperparameters (the network options are merged into "model").
    hparams = dict(hparams)
    model = {**training_config["model"], **hparams.pop("model", {})}
    training_config.update(hparams)
    training_config["model"] = model
    if hparams:
        print(f"[MultiCluster] hyperparameters: {json.dumps(hparams)}",
              flush=True)

    if args.episodes is not None:
        per_iter = int(training_config["episodes_per_iter"])
        args.iterations = max(1, args.episodes // per_iter)
        if args.eval_every_episodes:
            args.eval_interval = max(1, args.eval_every_episodes // per_iter)
        if args.checkpoint_every_episodes:
            args.checkpoint_interval = max(
                1, args.checkpoint_every_episodes // per_iter
            )

    ray_config = {
        "resources": {
            "num_gpus_master": int(use_gpu),
            "num_cpus_master": 1,
        },
        # MultiClusterQ and MultiClusterPPO sample in the local process.
        "rollouts": {
            "num_rollout_workers": 0,
        },
        "training": training_config,
        # Greedy policies at evaluation time. Training is not affected: the
        # MultiClusterQ loop applies its own epsilon schedule and the
        # MultiClusterPPO loop samples from its actors.
        "exploration": {
            "explore": False,
        },
        "evaluation": {
            "evaluation_duration_per_worker": eval_episodes,
            "evaluation_duration_unit": "episodes",
            # By default RLlib copies the latest evaluation into the result
            # of every iteration (~200 KB each, written to result.json and
            # TensorBoard): several GB per run. Evaluations are still saved
            # by RL4CC in evaluations.json.
            "always_attach_evaluation_results": False,
        },
        "reporting": {
            "keep_per_episode_custom_metrics": True,
        },
        "callbacks": "MultiCluster.callbacks.MultiClusterCallbacks",
    }

    exp_config = {
        "algorithm": algorithm,
        "env_config": env_config,
        "ray_config": ray_config,
        "logdir": os.path.join(
            args.output_root, __package__, args.cluster_env,
            args.run_name or run_name(args)
        ),
        "evaluation_interval": args.eval_interval,
        "checkpoint_interval": args.checkpoint_interval,
        "stopping_criteria": {"max_iterations": args.iterations},
    }
    TrainingExperiment(exp_config=exp_config).run()


if __name__ == "__main__":
    main()
