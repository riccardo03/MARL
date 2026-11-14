"""
Train n independent clusters with MultiClusterQ, choosing what the clusters
share during learning.

Usage (from the repository root):
    python -m MultiCluster --sharing none                  # IQL baseline
    python -m MultiCluster --sharing params                # one shared network
    python -m MultiCluster --sharing buffer                # shared experience
    python -m MultiCluster --sharing average --average-topology ring
    python -m MultiCluster --sharing mixer --mixer qmix    # VDN / QMIX

Output: OUTPUT/MultiCluster/<cluster_env>/<run name>/
"""
import argparse
import os

from RL4CC.experiments.train import TrainingExperiment

from Combined_Reward.generator import Generator

from .algorithms import ALGORITHM_NAME, AVERAGE_TOPOLOGIES, SHARING_MODES
from .config import CLUSTER_ENV_CONFIG, TEST_SET_SIZE, TRAINING_CONFIG
from .env import CLUSTER_ENVS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-cluster Q-learning with configurable sharing"
    )
    parser.add_argument("--sharing", choices=SHARING_MODES, default="none")
    parser.add_argument("--mixer", choices=("vdn", "qmix"), default="vdn",
                        help="used only with --sharing mixer")
    parser.add_argument("--average-interval", type=int, default=10,
                        help="iterations between weight averages")
    parser.add_argument("--average-topology", choices=AVERAGE_TOPOLOGIES,
                        default="full")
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
    if args.sharing == "mixer":
        sharing = args.mixer
    elif args.sharing == "average":
        sharing = f"average-{args.average_topology}{args.average_interval}"
    return f"{sharing}_n{args.clusters}_seed{args.seed}"


def main():
    args = parse_args()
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

    training_config = {
        **TRAINING_CONFIG,
        "sharing": args.sharing,
        "mixer": args.mixer if args.sharing == "mixer" else "vdn",
        "average_interval": args.average_interval,
        "average_topology": args.average_topology,
    }

    ray_config = {
        "resources": {
            "num_gpus_master": 1,
            "num_cpus_master": 1,
        },
        # MultiClusterQ samples in the local process.
        "rollouts": {
            "num_rollout_workers": 0,
        },
        "training": training_config,
        # Greedy policies at evaluation time. Training is not affected: the
        # MultiClusterQ loop applies its own epsilon schedule.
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
        "algorithm": ALGORITHM_NAME,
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
