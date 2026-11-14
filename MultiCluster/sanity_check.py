"""
Sanity checks for MultiClusterEnv (no learning involved).

1. Equivalence: with one cluster the environment must reproduce the
   single-agent AgentSelectionEnv step by step.
2. Independence: with n clusters, cluster k must behave exactly as a
   single-agent environment seeded like cluster k, whatever the other
   clusters do.
3. Reference policies: a random and a greedy policy, to check rewards,
   violations and episode termination.

Usage (from the repository root):
    python -m MultiCluster.sanity_check --clusters 2 --episodes 200
"""
import argparse

import numpy as np

from Combined_Reward.generator import Generator

from .config import CLUSTER_ENV_CONFIG
from .env import CLUSTER_ENVS, CLUSTER_SEED_STRIDE, MultiClusterEnv


def make_env_config(cluster_env: str, num_clusters: int, seed: int) -> dict:
    return {
        "agents": [f"cluster_{k}" for k in range(num_clusters)],
        "cluster_env": cluster_env,
        "data": Generator(seed=seed).generate_data(),
        "seed": seed,
        **CLUSTER_ENV_CONFIG,
    }


def check_cluster_matches_single_env(
    cluster_env: str, num_clusters: int, seed: int, episodes: int
):
    """Cluster 0 must match a single-agent env, while the others act randomly."""
    config = make_env_config(cluster_env, num_clusters, seed)
    multi = MultiClusterEnv(config)
    single = CLUSTER_ENVS[cluster_env]({
        k: v for k, v in config.items() if k not in ("agents", "cluster_env")
    })
    rng = np.random.default_rng(seed)
    n_actions = single.action_space.n
    for episode in range(episodes):
        episode_seed = seed + episode * CLUSTER_SEED_STRIDE * num_clusters
        multi_obs, _ = multi.reset(seed=episode_seed)
        single_obs, _ = single.reset(seed=episode_seed)
        single_done = False
        multi_done = False
        while not multi_done:
            if not single_done:
                for key, value in single_obs.items():
                    assert np.allclose(multi_obs["cluster_0"][key], value), key
            actions = {
                agent: int(rng.integers(n_actions)) for agent in multi.agents
            }
            multi_obs, rewards, terminateds, _, _ = multi.step(actions)
            if not single_done:
                single_obs, reward, single_done, _, _ = single.step(
                    actions["cluster_0"]
                )
                assert np.isclose(rewards["cluster_0"], reward)
            else:
                assert rewards["cluster_0"] == 0.0
            multi_done = terminateds["__all__"]
        assert single_done
    print(f"[OK] {cluster_env}: cluster 0 of {num_clusters} == single-agent "
          f"env ({episodes} episodes)")


def random_policy(env: MultiClusterEnv, obs: dict) -> dict:
    return {agent: env.action_space[agent].sample() for agent in env.agents}


def greedy_policy(env: MultiClusterEnv, obs: dict) -> dict:
    """Most accurate action whose nominal costs fit the per-task budget share."""
    actions = {}
    for agent in env.agents:
        o = obs[agent]
        remaining_tasks = max(float(o["remaining_tasks"][0]), 1.0)
        fits = (
            (o["energy_profiles"] <= o["energy_remaining"][0] / remaining_tasks)
            & (o["time_profiles"] <= o["time_remaining"][0] / remaining_tasks)
        )
        if fits.any():
            actions[agent] = int(
                np.argmax(np.where(fits, o["accuracy_profiles"], -np.inf))
            )
        else:  # nothing fits: take the cheapest action
            actions[agent] = int(np.argmin(o["energy_profiles"]))
    return actions


def evaluate_policy(env: MultiClusterEnv, policy, episodes: int) -> dict:
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, terminateds, _, _ = env.step(policy(env, obs))
            done = terminateds["__all__"]
    summaries = env.pop_completed_episodes()
    assert len(summaries) == episodes
    return {key: np.mean([s[key] for s in summaries]) for key in summaries[0]}


def main():
    parser = argparse.ArgumentParser(description="MultiClusterEnv sanity checks")
    parser.add_argument("--clusters", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=28)
    args = parser.parse_args()

    for cluster_env in CLUSTER_ENVS:
        check_cluster_matches_single_env(cluster_env, 1, args.seed, 20)
        check_cluster_matches_single_env(
            cluster_env, args.clusters, args.seed, 20
        )

    print(f"\n{args.clusters} clusters, {args.episodes} episodes per row")
    print(f"{'cluster env':<17}{'policy':<8}{'return':>8}{'viol':>7}"
          f"{'min_acc':>9}{'E_frac':>8}{'T_frac':>8}{'len':>6}")
    for cluster_env in CLUSTER_ENVS:
        env = MultiClusterEnv(
            make_env_config(cluster_env, args.clusters, args.seed)
        )
        for name, policy in (("random", random_policy),
                             ("greedy", greedy_policy)):
            m = evaluate_policy(env, policy, args.episodes)
            print(f"{cluster_env:<17}{name:<8}{m['return_mean']:>8.3f}"
                  f"{m['violation_rate']:>7.1%}{m['min_accuracy_mean']:>9.3f}"
                  f"{m['energy_budget_frac_mean']:>8.2f}"
                  f"{m['time_budget_frac_mean']:>8.2f}"
                  f"{m['episode_length']:>6.1f}")


if __name__ == "__main__":
    main()
