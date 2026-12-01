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
import os
import random

import numpy as np
import torch
from RL4CC.experiments.train import TrainingExperiment

from Combined_Reward.generator import Generator

from .algorithms import ALGORITHM_NAME, AVERAGE_TOPOLOGIES, SHARING_MODES
from .config import (
    CLUSTER_ENV_CONFIG,
    PPO_TRAINING_CONFIG,
    TEST_SET_SIZE,
    TRAINING_CONFIG,
)
from .env import CLUSTER_ENVS
from .ppo import CRITIC_MODES, PPO_ALGORITHM_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-cluster Q-learning with configurable sharing"
    )
    parser.add_argument("--algorithm", choices=("q", "ppo"), default="q",
                        help="q: MultiClusterQ (--sharing, --mixer, "
                             "--average-*); ppo: MultiClusterPPO (--critic)")
    parser.add_argument("--critic", choices=CRITIC_MODES, default="shared",
                        help="used only with --algorithm ppo")
    parser.add_argument("--sharing", choices=SHARING_MODES, default="none")
    parser.add_argument("--mixer", choices=("vdn", "qmix"), default="vdn",
                        help="used only with --sharing mixer")
    parser.add_argument("--average-interval", type=int, default=10,
                        help="iterations between weight averages")
    parser.add_argument("--average-topology", choices=AVERAGE_TOPOLOGIES,
                        default="full")
    parser.add_argument("--replay-capacity", type=int, default=None,
                        help="replay buffer size in transitions (default: "
                             "TRAINING_CONFIG)")
    parser.add_argument("--double-q", action="store_true",
                        help="Double DQN target (every sharing mode)")
    parser.add_argument("--cluster-done", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="per-cluster terminal transitions, no-op steps "
                             "left out of the loss and, with a mixer, out of "
                             "Q_tot (default); --no-cluster-done uses the "
                             "episode-wide done flag")
    parser.add_argument("--cluster-env", choices=tuple(CLUSTER_ENVS),
                        default="Combined_Reward")
    parser.add_argument("--clusters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-episodes", type=int, default=None,
                        help="default: one pass over the test set")
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    return parser.parse_args()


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
        if not args.cluster_done:
            sharing += "-nocdone"
    return f"{sharing}_n{args.clusters}_seed{args.seed}"


def main():
    args = parse_args()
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
            "cluster_done": args.cluster_done,
        }
        if args.replay_capacity is not None:
            training_config["replay_buffer_capacity"] = args.replay_capacity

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
            "OUTPUT", __package__, args.cluster_env, run_name(args)
        ),
        "evaluation_interval": args.eval_interval,
        "checkpoint_interval": args.checkpoint_interval,
        "stopping_criteria": {"max_iterations": args.iterations},
    }
    TrainingExperiment(exp_config=exp_config).run()


if __name__ == "__main__":
    main()
