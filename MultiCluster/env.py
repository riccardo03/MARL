"""
Multi-cluster environment.

Each agent controls one cluster, i.e. one instance of the single-agent
`AgentSelectionEnv` solving its own stream of workflows. Clusters are
homogeneous (same model configurations) and fully independent: every
workflow has its own time and energy budget and every agent receives the
reward of its own workflow (Delayed_Reward or Combined_Reward). Whatever the
clusters share happens in the learning algorithm, not in the environment.
"""
import numpy as np
from gymnasium.spaces import Dict
from gymnasium.spaces.utils import flatten
from ray.rllib.env.env_context import EnvContext
from RL4CC.environment import BaseMultiAgentEnvironment

from Combined_Reward.Env import AgentSelectionEnv as CombinedRewardEnv
from Delayed_Reward.Env import AgentSelectionEnv as DelayedRewardEnv


CLUSTER_ENVS = {
    "Combined_Reward": CombinedRewardEnv,
    "Delayed_Reward": DelayedRewardEnv,
}

# Offset between the seeds of two clusters, so that they draw different
# workflows while staying reproducible.
CLUSTER_SEED_STRIDE = 100_000

# Keys consumed by MultiClusterEnv and not forwarded to the clusters.
MULTI_CLUSTER_KEYS = ("agents", "cluster_env", "exp_logdir")


class MultiClusterEnv(BaseMultiAgentEnvironment):
    """
    n clusters acting simultaneously: at every step each active cluster
    assigns a model configuration to the current task of its workflow.

    A cluster becomes inactive when its workflow is completed or violated;
    from then on its action is ignored (no-op), its reward is 0 and its
    observation is frozen, so that all agents are present at every step, as
    the value-decomposition algorithms require. The episode ends when no
    cluster is active.
    """

    def load_configuration(self, env_config: EnvContext) -> int:
        self.agents = list(env_config["agents"])
        self._agent_ids = set(self.agents)
        self.num_clusters = len(self.agents)
        self.exp_logdir = env_config.get("exp_logdir")
        cluster_env = env_config.get("cluster_env", "Combined_Reward")
        if cluster_env not in CLUSTER_ENVS:
            raise ValueError(
                f"Unknown cluster_env '{cluster_env}', "
                f"expected one of {tuple(CLUSTER_ENVS)}"
            )

        # Same seeding scheme as AgentSelectionEnv.
        seed = (
            env_config.get("seed", 42)
            + getattr(env_config, "worker_index", 0) * 1000
            + getattr(env_config, "vector_index", 0)
        )
        cluster_config = {
            key: value
            for key, value in env_config.items()
            if key not in MULTI_CLUSTER_KEYS
        }
        self.clusters = [
            CLUSTER_ENVS[cluster_env](
                {**cluster_config, "seed": seed + k * CLUSTER_SEED_STRIDE}
            )
            for k in range(self.num_clusters)
        ]
        # Fixed test set: cluster k plays problems k, k + n, k + 2n, ... so
        # that every evaluation uses the same problems for every cluster.
        for k, cluster in enumerate(self.clusters):
            if cluster.test_set is not None:
                cluster.test_set = cluster.test_set[k::self.num_clusters]

        self.is_eval = False
        self.completed_episodes = []
        return seed

    # ------------------------------------------------------------------ #
    # Spaces: every agent has the observation and action space of a cluster
    # ------------------------------------------------------------------ #
    def define_observation_spaces(self):
        self._observation_space = Dict({
            agent: cluster.observation_space
            for agent, cluster in zip(self.agents, self.clusters)
        })

    def define_action_spaces(self):
        self._action_space = Dict({
            agent: cluster.action_space
            for agent, cluster in zip(self.agents, self.clusters)
        })

    # ------------------------------------------------------------------ #
    # Evaluation mode (toggled by the callbacks on evaluation workers)
    # ------------------------------------------------------------------ #
    @property
    def is_eval(self) -> bool:
        return self._is_eval

    @is_eval.setter
    def is_eval(self, value: bool):
        self._is_eval = value
        for cluster in self.clusters:
            cluster.is_eval = value

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int = None, options: dict = None):
        super(BaseMultiAgentEnvironment, self).reset(seed=seed)
        for k, cluster in enumerate(self.clusters):
            cluster.reset(
                seed=None if seed is None else seed + k * CLUSTER_SEED_STRIDE
            )
        self.active = {agent: True for agent in self.agents}
        self.violated = {agent: False for agent in self.agents}
        self.returns = np.zeros(self.num_clusters)
        self.time_used = np.zeros(self.num_clusters)
        self.energy_used = np.zeros(self.num_clusters)
        self.pyomo_infos = [None] * self.num_clusters
        self.episode_length = 0
        return self.observation()

    def step(self, action_dict):
        rewards = {agent: 0.0 for agent in self.agents}
        for k, (agent, cluster) in enumerate(zip(self.agents, self.clusters)):
            if not self.active[agent]:
                continue
            _, reward, terminated, _, info = cluster.step(
                int(action_dict[agent])
            )
            rewards[agent] = float(reward)
            self.returns[k] += reward
            self.time_used[k] += info["time_cost"]
            self.energy_used[k] += info["energy_cost"]
            if terminated:
                self.active[agent] = False
                self.violated[agent] = bool(info["is_violation"])
                self.pyomo_infos[k] = info

        self.episode_length += 1
        done = not any(self.active.values())
        if done:
            self.completed_episodes.append(self._episode_summary())

        obs, _ = self.observation()
        terminateds = {agent: done for agent in self.agents}
        terminateds["__all__"] = done
        truncateds = {agent: False for agent in self.agents}
        truncateds["__all__"] = False
        infos = {
            agent: {
                "is_violation": self.violated[agent],
                "active": self.active[agent],
            }
            for agent in self.agents
        }
        return obs, rewards, terminateds, truncateds, infos

    def observation(self):
        obs = {
            agent: cluster.observation()[0]
            for agent, cluster in zip(self.agents, self.clusters)
        }
        return obs, {}

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def build_global_state(self) -> np.ndarray:
        """Global state for the QMIX mixer: all agents' observations."""
        obs, _ = self.observation()
        return np.concatenate([
            flatten(self._observation_space[agent], obs[agent])
            for agent in self.agents
        ]).astype(np.float32)

    def pop_completed_episodes(self) -> list:
        """Return and clear the summaries of the episodes completed so far."""
        episodes, self.completed_episodes = self.completed_episodes, []
        return episodes

    def _episode_summary(self) -> dict:
        violated = np.array([self.violated[agent] for agent in self.agents])
        # A violated workflow counts as accuracy 0, as in the single-agent
        # analysis.
        min_accuracy = np.array([
            0.0 if failed else cluster.min_accuracy_so_far
            for failed, cluster in zip(violated, self.clusters)
        ])
        time_budgets = np.array(
            [cluster.not_noised_data["T"] for cluster in self.clusters]
        )
        energy_budgets = np.array(
            [cluster.not_noised_data["E"] for cluster in self.clusters]
        )
        summary = {
            "episode_length": self.episode_length,
            "return_mean": float(self.returns.mean()),
            "violation_rate": float(violated.mean()),
            "min_accuracy_mean": float(min_accuracy.mean()),
            "time_budget_frac_mean": float(
                (self.time_used / time_budgets).mean()
            ),
            "energy_budget_frac_mean": float(
                (self.energy_used / energy_budgets).mean()
            ),
            "num_tasks_mean": float(
                np.mean([cluster.tasks for cluster in self.clusters])
            ),
        }
        for k, (agent, cluster) in enumerate(zip(self.agents, self.clusters)):
            summary[f"{agent}_return"] = float(self.returns[k])
            summary[f"{agent}_min_accuracy"] = float(min_accuracy[k])
            summary[f"{agent}_violation"] = float(violated[k])
            # Workflow length and test problem of the cluster's episode, for
            # the accuracy by workflow length and to match problems across
            # runs (-1: a generated problem, not one of the test set).
            summary[f"{agent}_num_tasks"] = float(cluster.tasks)
            test_problem = getattr(cluster, "test_problem", None)
            summary[f"{agent}_test_problem_id"] = float(
                test_problem["id"] if test_problem is not None else -1
            )

        # Pyomo reference (computed by the clusters at the end of evaluation
        # episodes): same accounting as the RL agent.
        if all(
            info is not None and info["pyomo_solution"] is not None
            for info in self.pyomo_infos
        ):
            pyomo_violated = np.array(
                [bool(info["pyomo_violation"]) for info in self.pyomo_infos]
            )
            pyomo_accuracy = np.array([
                0.0 if failed else info["pyomo_solution"]
                for failed, info in zip(pyomo_violated, self.pyomo_infos)
            ])
            summary["pyomo_violation_rate"] = float(pyomo_violated.mean())
            summary["pyomo_min_accuracy_mean"] = float(pyomo_accuracy.mean())
            for k, agent in enumerate(self.agents):
                summary[f"{agent}_pyomo_min_accuracy"] = float(pyomo_accuracy[k])
                summary[f"{agent}_pyomo_violation"] = float(pyomo_violated[k])
        return summary
