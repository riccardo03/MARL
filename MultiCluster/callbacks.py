"""
Metrics for the multi-cluster experiments.

- Evaluation (RLlib sampler): the episode summary computed by
  `MultiClusterEnv` is added to the episode custom metrics.
- Training: MultiClusterQ and MultiClusterPPO collect the episodes in their own
  loop, without the RLlib episode callbacks. `on_train_result` therefore takes
  the summaries from the training environment and logs their mean as
  ``train_*`` metrics, with the cumulative number of episodes and env steps.
"""
from typing import Dict

import numpy as np
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.policy import Policy
from RL4CC.callbacks.base_callbacks import BaseCallbacks


def _set_eval_mode(algorithm, value: bool):
    if algorithm.evaluation_workers:
        algorithm.evaluation_workers.foreach_env(
            lambda env: setattr(env, "is_eval", value)
        )


class MultiClusterCallbacks(BaseCallbacks):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-cluster values come from the episode summary of the
        # environment, so BaseCallbacks does not need to track step infos.
        self.RELEVANT_KEYS = []
        self.episodes_total = 0
        self.env_steps_total = 0

    def on_episode_end(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        policies: Dict[str, Policy],
        episode: Episode,
        env_index: int,
        **kwargs,
    ):
        super().on_episode_end(
            worker=worker,
            base_env=base_env,
            policies=policies,
            episode=episode,
            env_index=env_index,
            **kwargs,
        )
        env = base_env.get_sub_environments()[env_index]
        episode.custom_metrics.update(env.pop_completed_episodes()[-1])

    def on_evaluate_start(self, *, algorithm, **kwargs):
        _set_eval_mode(algorithm, True)

    def on_evaluate_end(self, *, algorithm, **kwargs):
        _set_eval_mode(algorithm, False)

    def on_train_result(self, *, algorithm, result: dict, **kwargs):
        super().on_train_result(algorithm=algorithm, result=result, **kwargs)
        episodes = [
            summary
            for env_episodes in algorithm.workers.local_worker().foreach_env(
                lambda env: env.pop_completed_episodes()
            )
            for summary in env_episodes
        ]
        self.episodes_total += len(episodes)
        self.env_steps_total += sum(e["episode_length"] for e in episodes)

        metrics = result.setdefault("custom_metrics", {})
        metrics["episodes_total"] = self.episodes_total
        metrics["env_steps_total"] = self.env_steps_total
        if episodes:
            for key in episodes[0]:
                metrics[f"train_{key}"] = float(
                    np.mean([e[key] for e in episodes])
                )
