import RL4CC.callbacks.base_callbacks as callbacks
import numpy as np
import os
import pickle
from typing import Dict, Optional, List, Any
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.policy import Policy
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
import json
import fcntl
from . import config


class CustomMetricsCallbacks(callbacks.BaseCallbacks):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_dataset_path = getattr(config, "EVAL_DATASET_PATH", "eval_set_100.pkl")
        self.eval_problems_cache = []
        self._load_eval_cache()

    # ------------------------------------------------------------------
    # Evaluation dataset handling
    # ------------------------------------------------------------------

    def _resolve_eval_dataset_path(self) -> str:
        """Find eval_set_100.pkl in the same locations used by generator.py."""
        candidates = []

        configured = os.path.expanduser(str(self.eval_dataset_path))
        if os.path.isabs(configured):
            candidates.append(configured)
        else:
            package_dir = os.path.dirname(os.path.abspath(__file__))
            candidates.extend([
                os.path.abspath(configured),
                os.path.join(package_dir, configured),
                os.path.join(os.path.dirname(package_dir), configured),
            ])

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate

        # Return the first candidate for a useful error message.
        return candidates[0]

    def _load_eval_cache(self) -> None:
        path = self._resolve_eval_dataset_path()
        self.eval_problems_cache = []

        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    problems = pickle.load(f)

                # Keep the order explicitly defined in config.EVAL_PROMPT_IDS.
                expected_order = list(config.EVAL_PROMPT_IDS)
                order = {prompt_id: i for i, prompt_id in enumerate(expected_order)}

                def prompt_id_of(pack):
                    return int(pack.get("problem_data", {}).get("prompt_id", pack.get("id", -1)))

                problems = sorted(problems, key=lambda pack: order.get(prompt_id_of(pack), 10**9))
                found = [prompt_id_of(pack) for pack in problems]

                if found != expected_order:
                    raise RuntimeError(
                        f"Evaluation dataset must contain prompts {expected_order} in that order, "
                        f"but found {found}. Delete stale eval_set_100.pkl and rerun."
                    )

                self.eval_problems_cache = problems
                print(
                    f"[Callbacks] Loaded fixed evaluation prompts {found} "
                    f"from {path}."
                )
            except Exception as e:
                print(f"[Callbacks] ERROR loading evaluation dataset: {e}")
        else:
            print(f"[Callbacks] ATTENTION: {path} not found")

    # ------------------------------------------------------------------
    # RLlib evaluation-worker callbacks
    # ------------------------------------------------------------------

    def on_evaluate_start(
        self,
        *,
        algorithm,
        metrics_logger: Optional[MetricsLogger] = None,
        **kwargs,
    ) -> None:
        """
        Keep this only as a best-effort setup for RLlib's own evaluation.

        The reliable metrics written to evaluations.json are produced in
        on_train_result() by _run_manual_fixed_evaluation(), using a fresh
        environment. This avoids RLlib sampler state leakage between evaluation
        iterations.
        """
        if algorithm.evaluation_workers:

            def setup_eval_env(env):
                env.is_eval = True
                if self.eval_problems_cache:
                    env.eval_problems_list = self.eval_problems_cache
                env.eval_problem_idx = 0

            algorithm.evaluation_workers.foreach_env(setup_eval_env)

    def on_evaluate_end(
        self,
        *,
        algorithm,
        metrics_logger: Optional[MetricsLogger] = None,
        evaluation_metrics: dict,
        **kwargs,
    ) -> None:
        # Do not switch evaluation workers back to training mode.
        pass

    # ------------------------------------------------------------------
    # Per-episode logging used by RLlib's own evaluation. These fields are also
    # useful for debugging, but the final result is overwritten by the fixed
    # manual evaluator in on_train_result().
    # ------------------------------------------------------------------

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
        episode.user_data["eval_step_records"] = []
        episode.user_data["is_eval_episode"] = False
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
        if not info:
            return

        episode.user_data["accuracies"].append(info.get("accuracy", 0.0))
        episode.user_data["time_costs"].append(info.get("time_cost", 0.0))
        episode.user_data["energy_costs"].append(info.get("energy_cost", 0.0))

        if info.get("is_eval", False):
            episode.user_data["is_eval_episode"] = True
            episode.user_data["eval_step_records"].append(self._info_to_step_record(info))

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
        info = episode.last_info_for()

        is_violation = info.get("is_violation", False) if info else False
        episode.custom_metrics["violation"] = 1 if is_violation else 0
        episode.custom_metrics["pyomo_accuracy"] = info.get("pyomo_solution", 0.0) if info else 0.0
        episode.custom_metrics["final_min_accuracy"] = (
            info.get("min_accuracy_so_far", 0.0) if info else 0.0
        )

        if episode.user_data["time_costs"]:
            episode.custom_metrics["total_time_cost"] = float(np.sum(episode.user_data["time_costs"]))
        if episode.user_data["energy_costs"]:
            episode.custom_metrics["total_energy_cost"] = float(np.sum(episode.user_data["energy_costs"]))

        episode.custom_metrics["episode_reward"] = float(episode.total_reward)

        eval_steps = episode.user_data.get("eval_step_records", [])
        if eval_steps:
            self._add_eval_steps_to_episode_hist(episode, eval_steps)

            for rec in eval_steps:
                step_idx = rec["step_index"]
                if step_idx is not None:
                    episode.custom_metrics[f"eval_step_{int(step_idx)}_action_index"] = float(
                        rec["action_index"]
                    )

    # ------------------------------------------------------------------
    # Reliable fixed evaluation
    # ------------------------------------------------------------------

    def on_train_result(self, *, algorithm, result: dict, **kwargs):
        """
        Replace RLlib's stateful evaluation result with a deterministic fresh
        evaluation over exactly P7, P10, P12, and P18.

        RLlib keeps evaluation environments alive between evaluation iterations.
        In this project that can leave an already-reset episode in the sampler,
        so later evaluations may start from a stale prompt. Creating a fresh env
        here avoids that problem completely.
        """
        # Preserve BaseCallbacks behaviour such as callback_ok and aggregate
        # custom metrics on the training result.
        try:
            super().on_train_result(algorithm=algorithm, result=result, **kwargs)
        except Exception:
            # Do not let logging aggregation break the real training result.
            result["callback_ok"] = True

        # Only overwrite when RLlib has actually performed an evaluation in this
        # train result. RL4CC writes evaluations.json only at these iterations.
        if "evaluation" not in result:
            return

        if not self.eval_problems_cache:
            self._load_eval_cache()

        fixed_eval = self._run_manual_fixed_evaluation(algorithm)
        result["evaluation"] = fixed_eval

        iteration = int(result.get("training_iteration", -1))
        self._write_manual_eval_actions_json(iteration, fixed_eval)

    def _run_manual_fixed_evaluation(self, algorithm) -> dict:
        if not self.eval_problems_cache:
            raise RuntimeError("Cannot run fixed evaluation: evaluation cache is empty.")

        from ray.rllib.env.env_context import EnvContext
        from .Env import AgentSelectionEnv

        # Build a fresh environment. It is intentionally constructed as a normal
        # env first, then switched to evaluation mode after construction, because
        # AgentSelectionEnv.__init__ calls reset().
        env_config = dict(algorithm.config.env_config)
        env_config["is_eval"] = False
        env_config["percentage"] = 0.0

        env = AgentSelectionEnv(
            EnvContext(
                env_config,
                worker_index=0,
                vector_index=0,
                num_workers=0,
                remote=False,
            )
        )
        env.is_eval = True
        env.eval_problems_list = self.eval_problems_cache
        env.eval_problem_idx = 0

        episode_records: List[dict] = []
        for _ in range(len(self.eval_problems_cache)):
            obs, _ = env.reset()
            terminated = False
            truncated = False
            episode_reward = 0.0
            steps: List[dict] = []
            last_info: dict = {}

            while not (terminated or truncated):
                action = algorithm.compute_single_action(obs, explore=False)
                action = self._normalize_action(action)

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                last_info = info
                steps.append(self._info_to_step_record(info))

            prompt_id = steps[0]["prompt_id"] if steps else None
            difficulty = steps[0]["difficulty"] if steps else None
            episode_records.append(
                {
                    "prompt_id": prompt_id,
                    "difficulty": difficulty,
                    "episode_reward": float(episode_reward),
                    "episode_length": len(steps),
                    "violation": 1 if last_info.get("is_violation", False) else 0,
                    "pyomo_accuracy": float(last_info.get("pyomo_solution", 0.0)),
                    "pyomo_steps": last_info.get("pyomo_selected_actions", []),
                    "final_min_accuracy": float(last_info.get("min_accuracy_so_far", 0.0)),
                    "total_time_cost": float(sum(s["observed_time"] for s in steps)),
                    "total_energy_cost": float(sum(s["observed_energy"] for s in steps)),
                    "steps": steps,
                }
            )

        try:
            env.close()
        except Exception:
            pass

        return self._manual_records_to_metrics(episode_records)

    @staticmethod
    def _normalize_action(action: Any) -> int:
        # algorithm.compute_single_action may return an int, ndarray, or a tuple
        # depending on the Ray version and options.
        if isinstance(action, tuple):
            action = action[0]
        if isinstance(action, np.ndarray):
            return int(action.item())
        if isinstance(action, (list, tuple)):
            return int(action[0])
        return int(action)

    @staticmethod
    def _info_to_step_record(info: dict) -> dict:
        return {
            "prompt_id": info.get("prompt_id"),
            "difficulty": info.get("difficulty"),
            "step_index": info.get("step_index"),
            "task": info.get("task"),
            "action_index": info.get("action_index"),
            "agent": info.get("agent"),
            "model": info.get("model"),
            "configuration": info.get("configuration"),
            "accuracy": info.get("accuracy"),
            "estimated_time": info.get("estimated_time_cost"),
            "observed_time": info.get("time_cost"),
            "estimated_energy": info.get("estimated_energy_cost"),
            "observed_energy": info.get("energy_cost"),
            "time_estimation_error": info.get("time_estimation_error"),
            "energy_estimation_error": info.get("energy_estimation_error"),
        }

    @staticmethod
    def _add_eval_steps_to_episode_hist(episode: Episode, eval_steps: List[dict]) -> None:
        episode.hist_data.setdefault("eval_action_sequence_json", []).append(json.dumps(eval_steps))
        for rec in eval_steps:
            episode.hist_data.setdefault("eval_prompt_id", []).append(rec["prompt_id"])
            episode.hist_data.setdefault("eval_difficulty", []).append(rec["difficulty"])
            episode.hist_data.setdefault("eval_step_index", []).append(rec["step_index"])
            episode.hist_data.setdefault("eval_task", []).append(rec["task"])
            episode.hist_data.setdefault("eval_action_index", []).append(rec["action_index"])
            episode.hist_data.setdefault("eval_selected_model", []).append(rec["model"])
            episode.hist_data.setdefault("eval_selected_configuration", []).append(rec["configuration"])
            episode.hist_data.setdefault("eval_accuracy", []).append(rec["accuracy"])
            episode.hist_data.setdefault("eval_estimated_time", []).append(rec["estimated_time"])
            episode.hist_data.setdefault("eval_observed_time", []).append(rec["observed_time"])
            episode.hist_data.setdefault("eval_estimated_energy", []).append(rec["estimated_energy"])
            episode.hist_data.setdefault("eval_observed_energy", []).append(rec["observed_energy"])

    def _manual_records_to_metrics(self, episode_records: List[dict]) -> dict:
        rewards = [r["episode_reward"] for r in episode_records]
        lengths = [r["episode_length"] for r in episode_records]

        custom_metrics = {
            "violation": [r["violation"] for r in episode_records],
            "pyomo_accuracy": [r["pyomo_accuracy"] for r in episode_records],
            "final_min_accuracy": [r["final_min_accuracy"] for r in episode_records],
            "total_time_cost": [r["total_time_cost"] for r in episode_records],
            "total_energy_cost": [r["total_energy_cost"] for r in episode_records],
            "episode_reward": rewards,
        }

        hist_stats = {
            "eval_action_sequence_json": [json.dumps(r["steps"]) for r in episode_records],
            "pyomo_action_sequence_json": [
                json.dumps(r.get("pyomo_steps", []))
                for r in episode_records
            ],
            "episode_reward": rewards,
            "episode_lengths": lengths,
        }

        for r in episode_records:
            for rec in r["steps"]:
                hist_stats.setdefault("eval_prompt_id", []).append(rec["prompt_id"])
                hist_stats.setdefault("eval_difficulty", []).append(rec["difficulty"])
                hist_stats.setdefault("eval_step_index", []).append(rec["step_index"])
                hist_stats.setdefault("eval_task", []).append(rec["task"])
                hist_stats.setdefault("eval_action_index", []).append(rec["action_index"])
                hist_stats.setdefault("eval_selected_model", []).append(rec["model"])
                hist_stats.setdefault("eval_selected_configuration", []).append(rec["configuration"])
                hist_stats.setdefault("eval_accuracy", []).append(rec["accuracy"])
                hist_stats.setdefault("eval_estimated_time", []).append(rec["estimated_time"])
                hist_stats.setdefault("eval_observed_time", []).append(rec["observed_time"])
                hist_stats.setdefault("eval_estimated_energy", []).append(rec["estimated_energy"])
                hist_stats.setdefault("eval_observed_energy", []).append(rec["observed_energy"])

                step_idx = rec["step_index"]
                if step_idx is not None and rec["action_index"] is not None:
                    custom_metrics.setdefault(f"eval_step_{int(step_idx)}_action_index", []).append(
                        float(rec["action_index"])
                    )
            for rec in r.get("pyomo_steps", []):
                hist_stats.setdefault("pyomo_prompt_id", []).append(r["prompt_id"])
                hist_stats.setdefault("pyomo_difficulty", []).append(r["difficulty"])
                hist_stats.setdefault("pyomo_step_index", []).append(rec.get("step_index"))
                hist_stats.setdefault("pyomo_task", []).append(rec.get("task"))
                hist_stats.setdefault("pyomo_action_index", []).append(rec.get("action_index"))
                hist_stats.setdefault("pyomo_selected_model", []).append(rec.get("model"))
                hist_stats.setdefault("pyomo_selected_configuration", []).append(
                    rec.get("configuration")
                )
                hist_stats.setdefault("pyomo_accuracy_per_step", []).append(
                    rec.get("accuracy")
                )
                hist_stats.setdefault("pyomo_estimated_time", []).append(
                    rec.get("estimated_time")
                )
                hist_stats.setdefault("pyomo_observed_time", []).append(
                    rec.get("observed_time")
                )
                hist_stats.setdefault("pyomo_estimated_energy", []).append(
                    rec.get("estimated_energy")
                )
                hist_stats.setdefault("pyomo_observed_energy", []).append(
                    rec.get("observed_energy")
                )

                step_idx = rec.get("step_index")
                action_idx = rec.get("action_index")
                if step_idx is not None and action_idx is not None:
                    custom_metrics.setdefault(
                        f"pyomo_step_{int(step_idx)}_action_index", []
                    ).append(float(action_idx))
        metrics = {
            "episode_reward_max": float(np.max(rewards)) if rewards else 0.0,
            "episode_reward_min": float(np.min(rewards)) if rewards else 0.0,
            "episode_reward_mean": float(np.mean(rewards)) if rewards else 0.0,
            "episode_len_mean": float(np.mean(lengths)) if lengths else 0.0,
            "episode_media": {},
            "episodes_timesteps_total": int(np.sum(lengths)) if lengths else 0,
            "policy_reward_min": {},
            "policy_reward_max": {},
            "policy_reward_mean": {},
            "custom_metrics": custom_metrics,
            "hist_stats": hist_stats,
            "sampler_perf": {},
            "num_faulty_episodes": 0,
            "connector_metrics": {},
            "num_episodes": len(episode_records),
            "episode_return_max": float(np.max(rewards)) if rewards else 0.0,
            "episode_return_min": float(np.min(rewards)) if rewards else 0.0,
            "episode_return_mean": float(np.mean(rewards)) if rewards else 0.0,
            "episodes_this_iter": len(episode_records),
        }

        expected = list(config.EVAL_PROMPT_IDS)
        found = [r["prompt_id"] for r in episode_records]
        if found != expected:
            raise RuntimeError(
                f"Manual fixed evaluation produced prompts {found}, expected {expected}."
            )

        return metrics

    @staticmethod
    def _write_manual_eval_actions_json(
        iteration: int,
        fixed_eval: dict,
        path: str = "evaluation_actions.json",
    ) -> None:
        hist_stats = fixed_eval.get("hist_stats", {})

        rl_json_list = hist_stats.get("eval_action_sequence_json", [])
        pyomo_json_list = hist_stats.get("pyomo_action_sequence_json", [])

        record = {
            "after_training_iteration": iteration,
            "num_episodes": fixed_eval.get("num_episodes", 0),
            "eval_prompt_id": hist_stats.get("eval_prompt_id", []),
            "episodes": [],
        }

        for idx, episode_json in enumerate(rl_json_list):
            steps = json.loads(episode_json)

            pyomo_steps = []
            if idx < len(pyomo_json_list):
                pyomo_steps = json.loads(pyomo_json_list[idx])

            record["episodes"].append(
                {
                    "prompt_id": steps[0].get("prompt_id") if steps else None,
                    "difficulty": steps[0].get("difficulty") if steps else None,
                    "rl_steps": steps,
                    "pyomo_steps": pyomo_steps,
                }
            )

        # Use an absolute path to avoid ambiguity from Ray worker directories.
        output_path = os.path.abspath(path)
        output_dir = os.path.dirname(output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        lock_path = output_path + ".lock"

        # Use a process-specific tmp file to avoid collisions.
        tmp_path = (
            output_path
            + f".tmp.{os.getpid()}.{iteration}"
        )

        # File lock prevents two processes from reading/writing the JSON at the same time.
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)

            try:
                existing = {"evaluations": []}

                if os.path.exists(output_path):
                    try:
                        with open(output_path, "r") as f:
                            loaded = json.load(f)

                        if isinstance(loaded, dict) and "evaluations" in loaded:
                            existing = loaded

                    except Exception:
                        existing = {"evaluations": []}

                existing["evaluations"].append(record)

                with open(tmp_path, "w") as f:
                    json.dump(existing, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())

                os.replace(tmp_path, output_path)

            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

                fcntl.flock(lock_file, fcntl.LOCK_UN)
    
    def on_learn_on_batch(self, *, policy, train_batch, result, **kwargs):
        # .item(): the tensor lives on the GPU and RLlib cannot convert it to numpy
        result["sum_actions_in_train_batch"] = (
            train_batch["actions"].sum().item()
        )
