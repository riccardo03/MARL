"""
Short deterministic checks of the RL4CC federated and gossip runs, before the
grid.

federated: the same seed and configuration are trained twice for
``--rounds`` x ``--average-interval`` iterations,
  (a) with MultiClusterQ ``--sharing average --average-topology full``, the
      reference;
  (b) with FederatedTrainingExperiment and MultiClusterQRL4CC;
and the weights of (a) after its last average are compared with the
aggregated weights of the last round of (b) (agg_weights.json). With
``--control``, (b) is repeated with MultiClusterQ itself (``sharing="none"``),
which shows that without MultiClusterQRL4CC the aggregated weights are lost.

gossip: one run of GossipTrainingExperiment; for every round and cluster the
aggregated weights must be those of the neighbour it received from
(who_receives_from_whom.json) and that neighbour must be one of its own. With
``--merge-strategy average``, they must be the mean of the cluster's own
weights and of those it received. With ``--neighborhood ring
--n-models-to-share 2 --merge-strategy average``, every cluster must also
average exactly the group of MultiClusterQ ``--average-topology ring``
(itself and clusters k-1, k+1).

Evaluations draw from Python's global `random`, which MultiClusterQ also uses
for exploration and minibatch sampling, and FederatedTrainingExperiment
evaluates at the end of every round: from the second round on, (a) and (b)
would follow different random streams. By default the pilot restores the
state of `random` after every evaluation, in both runs, so that the two
implementations can be compared exactly; ``--no-isolate-eval-rng`` turns
this off and shows the effect of the different streams. The grid
(`python -m MultiClusterRL4CC`) is never patched.

Both report the size on disk of a round folder and of a checkpoint.

Usage (from the repository root):
    python -m MultiClusterRL4CC.pilot federated --control
    python -m MultiClusterRL4CC.pilot gossip
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys

import numpy as np
import ray
import torch
from ray.rllib.algorithms.algorithm import Algorithm as RayAlgorithm
from RL4CC.experiments.federated_train import FederatedTrainingExperiment
from RL4CC.experiments.gossip_train import GossipTrainingExperiment
from RL4CC.experiments.train import TrainingExperiment
from RL4CC.utilities.common import json_to_array_dict

from .__main__ import build_exp_config

TOLERANCE = 1e-6


def isolate_evaluation_rng():
    """Evaluations leave Python's `random` as they found it (pilot only)."""
    evaluate = RayAlgorithm.evaluate

    def isolated(self, *args, **kwargs):
        state = random.getstate()
        try:
            return evaluate(self, *args, **kwargs)
        finally:
            random.setstate(state)

    RayAlgorithm.evaluate = isolated


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main_args(args, protocol: str, run_name: str) -> argparse.Namespace:
    """Arguments of `python -m MultiClusterRL4CC` for a short run."""
    return argparse.Namespace(
        protocol=protocol, cluster_env=args.cluster_env,
        clusters=args.clusters, seed=args.seed,
        average_interval=args.average_interval,
        n_models_to_share=args.n_models_to_share,
        merge_strategy=args.merge_strategy,
        neighborhood=args.neighborhood,
        episodes=args.rounds * args.average_interval * 4,
        # One evaluation at the end of the reference run; the RL4CC
        # experiments evaluate at the end of every round anyway.
        eval_every_episodes=10 ** 9, checkpoint_every_episodes=10 ** 9,
        eval_episodes=args.eval_episodes, hparams=None, best_hparams=None,
        eval_set="test", no_pyomo=True, no_prune=True,
        output_root=args.output_root,
        run_name=run_name,
    )


def run(experiment_class, exp_config: dict, seed: int):
    """Train in this process; return the RLlib algorithm and the logdir."""
    seed_all(seed)
    experiment = experiment_class(exp_config=exp_config)
    algo = experiment.run()
    return algo.algo, experiment.logdir


def folder_size_mb(path: str) -> float:
    total = sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, files in os.walk(path) for name in files
    )
    return total / 2 ** 20


def report_sizes(logdir: str):
    rounds = sorted(glob.glob(os.path.join(logdir, "federation_folder", "*")))
    checkpoints = sorted(glob.glob(os.path.join(logdir, "checkpoints", "*")))
    if rounds:
        print(f"  round folder: {folder_size_mb(rounds[-1]):.1f} MB "
              f"({len(rounds)} rounds)")
    if checkpoints:
        print(f"  checkpoint:   {folder_size_mb(checkpoints[-1]):.1f} MB "
              f"({len(checkpoints)} checkpoints)")


def max_difference(nets, weights: dict, agents: list) -> float:
    diff = 0.0
    for net, agent in zip(nets, agents):
        for key, value in net.state_dict().items():
            diff = max(diff, float(np.max(np.abs(
                value.cpu().numpy() - np.asarray(weights[agent][key])
            ))))
    return diff


def federated(args) -> bool:
    # (a) reference: MultiClusterQ with sharing="average", topology "full"
    ref_config = build_exp_config(
        main_args(args, "federated", "pilot-reference")
    )
    ref_config["algorithm"] = "MultiClusterQ"
    ref_config["ray_config"]["training"].update(
        sharing="average", average_topology="full",
        average_interval=args.average_interval,
    )
    ref_config["stopping_criteria"] = {
        "max_iterations": args.rounds * args.average_interval
    }
    reference, ref_logdir = run(TrainingExperiment, ref_config, args.seed)
    agents = reference._agents

    def compare(label: str, algorithm: str) -> float:
        config = build_exp_config(main_args(args, "federated", f"pilot-{label}"))
        config["algorithm"] = algorithm
        _, logdir = run(FederatedTrainingExperiment, config, args.seed)
        last_round = os.path.join(
            logdir, "federation_folder", f"round_{args.rounds}"
        )
        aggregated = json_to_array_dict(
            os.path.join(last_round, "agg_weights.json")
        )
        diff = max_difference(reference.q_nets, aggregated, agents)
        print(f"\n[pilot] {label}: max |reference - RL4CC| after "
              f"{args.rounds} rounds of {args.average_interval} iterations "
              f"= {diff:.3e}")
        report_sizes(logdir)
        return diff

    diff = compare("rl4cc", "MultiClusterQRL4CC")
    ok = diff <= TOLERANCE
    print(f"[pilot] federated: {'SAME WEIGHTS' if ok else 'DIFFERENT'} "
          f"(tolerance {TOLERANCE:g})")
    if args.control:
        control = compare("control", "MultiClusterQ")
        print(f"[pilot] control with MultiClusterQ sharing='none': "
              f"{'same' if control <= TOLERANCE else 'different'} weights "
              f"(expected: different)")
    return ok


def gossip(args) -> bool:
    config = build_exp_config(main_args(args, "gossip", "pilot-gossip"))
    _, logdir = run(GossipTrainingExperiment, config, args.seed)
    neighborhood = config["env_config"]["neighborhood"]
    own_model = args.merge_strategy == "average"
    # On the ring, with both neighbours and the cluster's own model, the
    # merge is the averaging of MultiClusterQ --average-topology ring.
    ring_average = (args.neighborhood == "ring" and own_model
                    and args.n_models_to_share == 2)
    agents = sorted(neighborhood, key=lambda a: int(a.rsplit("_", 1)[1]))
    n = len(agents)
    ok = True
    for k in range(1, args.rounds + 1):
        folder = os.path.join(logdir, "federation_folder", f"round_{k}")
        weights = json_to_array_dict(os.path.join(folder, "weights.json"))
        aggregated = json_to_array_dict(
            os.path.join(folder, "agg_weights.json")
        )
        with open(os.path.join(folder, "who_receives_from_whom.json")) as f:
            pairs = json.load(f)
        for agent, senders in pairs.items():
            merged = [agent] * own_model + senders
            expected = {
                key: np.mean([weights[s][key] for s in merged], axis=0)
                for key in weights[agent]
            }
            diff = max(
                float(np.max(np.abs(aggregated[agent][key] - value)))
                for key, value in expected.items()
            )
            valid = set(senders) <= set(neighborhood[agent])
            if ring_average:
                i = agents.index(agent)
                ring_group = {agents[(i - 1) % n], agent, agents[(i + 1) % n]}
                valid &= set(merged) == ring_group
            ok &= diff <= TOLERANCE and valid
        print(f"[pilot] gossip round {k}: {pairs}")
    expected_mean = ("the cluster itself and the sampled neighbours"
                     if own_model else "the sampled neighbours")
    if ring_average:
        expected_mean += " (= MultiClusterQ ring group k-1, k, k+1)"
    print(f"\n[pilot] gossip: aggregated weights "
          f"{f'= mean of {expected_mean}' if ok else 'WRONG'}")
    report_sizes(logdir)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("protocol", choices=("federated", "gossip"))
    parser.add_argument("--cluster-env", default="Combined_Reward")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--average-interval", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--n-models-to-share", type=int, default=None,
                        help="gossip only, as in python -m MultiClusterRL4CC")
    parser.add_argument("--merge-strategy", choices=("overwrite", "average"),
                        default=None,
                        help="gossip only, as in python -m MultiClusterRL4CC")
    parser.add_argument("--neighborhood", choices=("full", "ring"),
                        default=None,
                        help="gossip only, as in python -m MultiClusterRL4CC")
    parser.add_argument("--control", action="store_true",
                        help="federated: also run RL4CC with MultiClusterQ")
    parser.add_argument("--isolate-eval-rng",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="restore Python's random after every evaluation "
                             "(default); --no-isolate-eval-rng: as in the grid")
    parser.add_argument("--output-root", default="OUTPUT_RL4CC_PILOT")
    parser.add_argument("--keep", action="store_true",
                        help="keep the output folder")
    args = parser.parse_args()
    if args.isolate_eval_rng:
        isolate_evaluation_rng()
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False)
    ok = federated(args) if args.protocol == "federated" else gossip(args)
    if not args.keep:
        shutil.rmtree(args.output_root, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
