import RL4CC.callbacks.base_callbacks as callbacks
import numpy as np
from typing import Dict
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.policy import Policy



class CustomMetricsCallbacks(callbacks.BaseCallbacks):

    def __init__(self, *args, **kwargs):
        super().__init__( *args, **kwargs)


    def on_episode_start(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        policies: Dict[str, Policy],
        episode: Episode,
        env_index: int,
        **kwargs,
    ):

        episode.user_data["accuracies"] = []
        episode.user_data["time_costs"] = []
        episode.user_data["energy_costs"] = []


    def on_episode_step(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        episode: Episode,
        env_index: int,
        **kwargs,
    ):
        info = episode.last_info_for()
        if info:
            episode.user_data["accuracies"].append(info.get("accuracy", 0))
            episode.user_data["time_costs"].append(info.get("time_cost", 0))
            episode.user_data["energy_costs"].append(info.get("energy_cost", 0))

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

        #is_violation = 1 if episode.total_reward==0 else 0
        info = episode.last_info_for()
        if info is None:
            return
        is_violation = int(info.get("is_violation", False))
        episode.custom_metrics["violation"] = is_violation


        if not is_violation:

            info = episode.last_info_for()
            if info and "min_accuracy_so_far" in info:
                episode.custom_metrics["final_min_accuracy"] = info["min_accuracy_so_far"]

            else:
                episode.custom_metrics["final_min_accuracy"] = 0.0

        else :
            episode.custom_metrics["final_min_accuracy"] = 0.0
        episode.custom_metrics["total_time_cost"] = float(
            np.sum(
                episode.user_data["time_costs"]
            )
        )

        episode.custom_metrics["total_energy_cost"] = float(
            np.sum(
                episode.user_data["energy_costs"]
            )
        )

        episode.custom_metrics["episode_reward"] = episode.total_reward
        # Pyomo is always an evaluation baseline,
        # independently of whether it is in the RL state.
        if getattr(
            worker.config,
            "in_evaluation",
            False
        ):

            pyomo_accuracy = info.get(
                "pyomo_solution",
                None
            )

            if pyomo_accuracy is None:
                raise RuntimeError(
                    "Evaluation episode ended without "
                    "a Pyomo baseline result."
                )

            episode.custom_metrics[
                "pyomo_accuracy"
            ] = float(pyomo_accuracy)
            episode.custom_metrics["pyomo_violation"] = float(
                bool(info.get("pyomo_violation"))
            )
            margin_accuracy = info.get("pyomo_margin_accuracy", None)
            if margin_accuracy is not None:
                episode.custom_metrics["pyomo_margin_accuracy"] = float(margin_accuracy)
                episode.custom_metrics["pyomo_margin_violation"] = float(
                    bool(info.get("pyomo_margin_violation"))
                )
                episode.custom_metrics["pyomo_margin_plan_infeasible"] = float(
                    bool(info.get("pyomo_margin_plan_infeasible"))
                )
            T_budget = float(info.get("budget_T"))
            episode.custom_metrics["num_tasks"] = float(info.get("num_tasks"))
            episode.custom_metrics["test_problem_id"] = float(info.get("test_problem_id"))
            E_budget = float(info.get("budget_E"))
            agent_time = float(sum(episode.user_data["time_costs"]))
            agent_energy = float(sum(episode.user_data["energy_costs"]))
            episode.custom_metrics["time_budget_frac"] = agent_time / T_budget
            episode.custom_metrics["energy_budget_frac"] = agent_energy / E_budget
            episode.custom_metrics["pyomo_time_cost"] = float(info.get("pyomo_time_used"))
            episode.custom_metrics["pyomo_energy_cost"] = float(info.get("pyomo_energy_used"))
            episode.custom_metrics["pyomo_time_frac"] = float(info.get("pyomo_time_used")) / T_budget
            episode.custom_metrics["pyomo_energy_frac"] = float(info.get("pyomo_energy_used")) / E_budget
            if info.get("pyomo_margin_time_used") is not None:
                episode.custom_metrics["pyomo_margin_time_cost"] = float(info.get("pyomo_margin_time_used"))
                episode.custom_metrics["pyomo_margin_energy_cost"] = float(info.get("pyomo_margin_energy_used"))
                episode.custom_metrics["pyomo_margin_time_frac"] = float(info.get("pyomo_margin_time_used")) / T_budget
                episode.custom_metrics["pyomo_margin_energy_frac"] = float(info.get("pyomo_margin_energy_used")) / E_budget

    def on_evaluate_start(
            self,
            *,
            algorithm,
            metrics_logger=None,
            **kwargs,
        ):

            if algorithm.evaluation_workers:
                algorithm.evaluation_workers.foreach_env(
                    lambda env: setattr(
                        env,
                        "is_eval",
                        True
                    )
                )
    def on_evaluate_end(
            self,
            *,
            algorithm,
            metrics_logger=None,
            evaluation_metrics=None,
            **kwargs,
        ):

            if algorithm.evaluation_workers:
                algorithm.evaluation_workers.foreach_env(
                    lambda env: setattr(
                        env,
                        "is_eval",
                        False
                    )
                )
            
                
    def on_learn_on_batch(self, *, policy, train_batch, result, **kwargs):
        result["sum_actions_in_train_batch"] = (
            train_batch["actions"].sum().item()
        )