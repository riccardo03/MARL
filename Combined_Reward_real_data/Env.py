from ray.rllib.env.env_context import EnvContext
import RL4CC.environment.base_environment as environment
from gymnasium.spaces import Discrete, Box, Dict
import gymnasium as gym
import numpy as np
import random
from .generator import Generator
import copy
from typing import List, Tuple, Dict as TypingDic
from .Pyomo_model import pyomo_solver as solver
import traceback
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "debug_logs"
data_file_salvare={}
class AgentSelectionEnv(environment.BaseEnvironment):


    def __init__(self, env_config: EnvContext):
        self.KEY_TASK_INDEX = 3
        # --- Config ---

        self.generator = Generator()
        self.load_configuration(env_config)

        # for logging
        self.worker_index = env_config.get("worker_index", "unknown")
        
        self.remaining_tasks = 0

        random.seed(self.seed)
        # generate the problem with the value specified in the config

        self._initial_reset_done = False
        # internal state
        self.current_task_index = 0
        self.time_remaining = 0.0
        self.energy_remaining = 0.0
        self.min_accuracy_so_far = 1.0
        self.task_difficulty = 0.0
        self.accuracies = []
        self.times = []
        self.energies = []
        self.step_rewards = []

        self.energy_profiles = np.zeros(self.num_combinations, dtype=np.float32)
        self.time_profiles = np.zeros(self.num_combinations, dtype=np.float32)

        self.py_Energy = 0.0
        self.py_Time = 0.0

        self.problem_data = None
        self.pyomo_solution = None

        #collect noises
        self.e_noises = []
        self.t_noises = []


        self.define_action_space()
        self.define_observation_space()


        self.reset(seed=self.seed)
        
    def _debug_log(self, msg):
        worker_id = getattr(self, "worker_index", "unknown")
        pid = os.getpid()

        os.makedirs(LOG_DIR, exist_ok=True)

        log_path = os.path.join(LOG_DIR, f"env_worker_{worker_id}_pid_{pid}.log")

        with open(log_path, "a") as f:
            f.write(str(msg) + "\n")
            f.flush()

    def load_configuration(self, env_config: EnvContext) :
        #data just store the combinations and skill for each comb
        self.data = env_config.get('data', None)


        #fixed parameter
        self.num_combinations = len(self.data["combinations"])
        self.agents = len(set(c[0] for c in self.data["combinations"]))
        self.models = len(set(c[1] for c in self.data["combinations"]))
        self.parameters = len(set(c[2] for c in self.data["combinations"]))

        # parameters for the reward function
        self.alpha = env_config.get('alpha',10)
        self.tau = env_config.get('tau',1.5)

        self.lam = env_config.get('lam',1.0)
        self.k = env_config.get('k',10.0)

        # ------------------------------------------------------------------
        # Combined per-step reward parameters.
        # alpha_reward, beta_reward, and gamma_reward weight the immediate
        # accuracy/time/energy factors. delta and eta weight the final
        # combined reward.
        # ------------------------------------------------------------------
        self.alpha_reward = env_config.get("alpha_reward", 0.2)
        self.beta_reward = env_config.get("beta_reward", 0.4)
        self.gamma_reward = env_config.get("gamma_reward", 0.4)
        self.delta = env_config.get("delta", 0.5)
        self.eta = env_config.get("eta", 0.5)

        self.seed = env_config.get("seed", 42)
        self.percentage = env_config.get("percentage",0.1)
        self.noise_factor = env_config.get("noise_factor",0.0)
        self.min_time = 0.0
        self.max_time = float('inf')
        self.time_step = 1.0

        # If Evaluation set to True to compute pyomo with reopt
        #self.is_eval = False
        self.is_eval = bool(env_config.get("is_eval", False))


        if hasattr(self.generator, 'seed'):
            random.seed(self.seed)
            self.generator.seed = self.seed


    def define_action_space(self):
        self.action_space = Discrete(self.num_combinations)

    def define_observation_space(self):

        comb = self.num_combinations

        self.observation_space = Dict({

            "time_remaining": Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
            "energy_remaining": Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
            "min_accuracy_so_far": Box(low=0, high=1.0, shape=(1,), dtype=np.float32),
            "task_difficulty":Box(low=0, high=1.0, shape=(1,), dtype=np.float32),
            "energy_profiles": Box(low=-np.inf, high=np.inf, shape=(comb,), dtype=np.float32),
            "time_profiles": Box(low=-np.inf, high=np.inf, shape=(comb,), dtype=np.float32),
            "py_Energy":Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32),
            "py_Time":Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
        })

    def observation(self) :

        obs = {
            "time_remaining": np.array([self.time_remaining], dtype=np.float32),
            "energy_remaining": np.array([self.energy_remaining], dtype=np.float32),
            "min_accuracy_so_far": np.array([self.min_accuracy_so_far], dtype=np.float32),
            "task_difficulty": np.array([self.task_difficulty],dtype=np.float32),
            "energy_profiles":self.energy_profiles,
            "time_profiles":self.time_profiles,
            "py_Energy":np.array([self.py_Energy], dtype=np.float32),
            "py_Time":np.array([self.py_Time], dtype=np.float32)
        }
        
        # for logging
        for key, value in obs.items():
            value = np.asarray(value, dtype=np.float32)
            obs[key] = value

            if np.any(np.isnan(value)) or np.any(np.isinf(value)):
                self._debug_log(f"ERROR: NaN/Inf observation field: {key}")
                self._debug_log(f"value={value}")
                raise RuntimeError(f"NaN/Inf observation field: {key}")

        if not self.observation_space.contains(obs):
            self._debug_log("ERROR: invalid Dict observation")
            for key, value in obs.items():
                self._debug_log(
                    f"{key}: value={value}, shape={value.shape}, dtype={value.dtype}, "
                    f"space={self.observation_space.spaces[key]}"
                )
            raise RuntimeError("Invalid Dict observation")

        return obs, {}


    def reset(self, *, seed: int = None, options: dict = None):
        if not self._initial_reset_done:
          super().reset(seed=seed)

          if seed is not None:
            np.random.seed(seed)
          self._initial_reset_done = True
        else :
            super().reset()

        if hasattr(self, "is_eval") and self.is_eval and hasattr(self, "eval_problems_list"):

            problems_list = self.eval_problems_list
            idx = getattr(self, "eval_problem_idx", 0)

            episode_pack = problems_list[idx % len(problems_list)]

            self.problem_data = episode_pack["problem_data"]
            self.pyomo_solution = episode_pack["pyomo_solution"]

            self.eval_problem_idx = idx + 1
            
            self._debug_log(
                "[EVAL RESET] "
                f"idx={idx}, "
                f"selected_idx={idx % len(problems_list)}, "
                f"prompt_id={self.problem_data.get('prompt_id')}, "
                f"difficulty={self.problem_data.get('difficulty')}, "
                f"next_eval_problem_idx={self.eval_problem_idx}"
            )

        else:
            self.problem_data = self.generator.generate_new_problem(self.data)
                # solve the new problem with pyomo and collect the solution
            self.pyomo_solution = solver.solve_new_problem(self.problem_data)


        #get std for new problem
        #self.data_std = self.get_data_std(self.problem_data["energy_usage"], self.problem_data["time_usage"])

       

        self.task_map = self.problem_data["task_map"]
        self.tasks = len(self.task_map)

        self.remaining_tasks = self.tasks
        self.current_task_index = 0
        self.time_remaining = self.problem_data["T"]
        self.energy_remaining = self.problem_data["E"]
        self.min_accuracy_so_far = 1.0
        self.task_difficulty = self.problem_data["task_complexity"][self.task_map[self.current_task_index]]
        self.accuracies = []
        self.times = []
        self.energies = []
        self.step_rewards = []

        self.e_noises = []
        self.t_noises = []


        self.update_profiles()

        self.py_Energy = sum(self.pyomo_solution["energy_usage"])
        self.py_Time = sum(self.pyomo_solution["time_usage"])

        return self.observation()

    def step(self, action: int):
        """Execute one task.

        During training, ``time_usage`` and ``energy_usage`` are both the
        policy-visible estimates and the bases for the configured runtime
        noise. During evaluation, the policy still sees those estimated
        profiles, but the budget is charged using the exact held-out values in
        ``observed_time_usage`` and ``observed_energy_usage``.
        """
        chosen_triplet = self.data["combinations"][action]
        current_task = self.task_map[self.current_task_index]

        agent, model, param = chosen_triplet
        key = f"{agent},{model},{param},{current_task}"

        estimated_time = float(self.problem_data["time_usage"][key])
        estimated_energy = float(self.problem_data["energy_usage"][key])
        accuracy = float(self.problem_data["accuracy"][key])
        previous_min_accuracy = float(self.min_accuracy_so_far)

        has_exact_eval_observations = (
            self.is_eval
            and "observed_time_usage" in self.problem_data
            and "observed_energy_usage" in self.problem_data
        )

        if has_exact_eval_observations:
            # Deterministic held-out observation: no additional evaluation
            # noise is applied. The deltas are retained for backward
            # compatibility with the re-optimization interface.
            actual_time = float(self.problem_data["observed_time_usage"][key])
            actual_energy = float(self.problem_data["observed_energy_usage"][key])
            t_noise = actual_time - estimated_time
            e_noise = actual_energy - estimated_energy
        else:
            # Original training behavior.
            t_noise = self.pick_time_noise(estimated_time)
            e_noise = self.pick_energy_noise(estimated_energy)
            actual_time = estimated_time + t_noise
            actual_energy = estimated_energy + e_noise

        actual_time = max(0.0, actual_time)
        actual_energy = max(0.0, actual_energy)

        self.t_noises.append(t_noise)
        self.e_noises.append(e_noise)

        self.time_remaining -= actual_time
        self.energy_remaining -= actual_energy
        self.min_accuracy_so_far = min(previous_min_accuracy, accuracy)
        self.accuracies.append(accuracy)

        # Store actual consumed values.
        # During evaluation these are the exact held-out observations.
        self.times.append(actual_time)
        self.energies.append(actual_energy)

        task_idx = self.current_task_index
        if task_idx < len(self.pyomo_solution.get("energy_usage", [])):
            self.py_Energy -= self.pyomo_solution["energy_usage"][task_idx]
        if task_idx < len(self.pyomo_solution.get("time_usage", [])):
            self.py_Time -= self.pyomo_solution["time_usage"][task_idx]

        self.remaining_tasks -= 1
        self.current_task_index += 1

        truncated = self.time_remaining < 0.0 or self.energy_remaining < 0.0
        terminated = self.remaining_tasks == 0
        is_violation = truncated

        # ------------------------------------------------------------------
        # Combined reward:
        #   - if a violation happens: reward = 0
        #   - if intermediate feasible step: reward = single-step reward
        #   - if final feasible step: reward = final combined reward
        # ------------------------------------------------------------------
        if truncated:
            reward = 0.0
        else:
            step_reward = self.compute_single_step_reward(
                task_id=current_task,
                accuracy=accuracy,
                actual_time=actual_time,
                actual_energy=actual_energy,
                previous_min_accuracy=previous_min_accuracy,
            )
            self.step_rewards.append(step_reward)

            if terminated:
                reward = self.compute_final_reward()
            else:
                reward = step_reward

        if not terminated and not truncated:
            next_task = self.task_map[self.current_task_index]
            self.task_difficulty = self.problem_data["task_complexity"][next_task]
            self.update_profiles()
        else:
            self.task_difficulty = 0.0
            self.time_profiles = np.zeros(
                self.num_combinations, dtype=np.float32
            )
            self.energy_profiles = np.zeros(
                self.num_combinations, dtype=np.float32
            )

            if self.is_eval:
                # The updated solver reads the exact observed dictionaries
                # directly when they are present. Noise arrays are kept only
                # for compatibility with legacy evaluation datasets.
                self.pyomo_solution = solver.solve_with_reopt(
                    self.problem_data,
                    self.e_noises,
                    self.t_noises,
                )

        obs, _ = self.observation()

        obs_info = {
            #"chosen_triplet": chosen_triplet,
             "action_index": int(action),
            "chosen_triplet": tuple(str(x) for x in chosen_triplet),
            "agent": str(agent),
            "model": str(model),
            "configuration": str(param),
            "task": str(current_task),
            "step_index": int(task_idx),
            "is_eval": bool(self.is_eval),
            "accuracy": accuracy,
            # Callbacks should report what was actually consumed.
            "time_cost": actual_time,
            "energy_cost": actual_energy,
            # Keep estimates too for evaluation-error analysis.
            "estimated_time_cost": estimated_time,
            "estimated_energy_cost": estimated_energy,
            "time_estimation_error": actual_time - estimated_time,
            "energy_estimation_error": actual_energy - estimated_energy,
            "min_accuracy_so_far": self.min_accuracy_so_far,
            "reward": reward,
            "pyomo_solution": self.pyomo_solution.get("accuracy", 0.0),
            "pyomo_selected_actions": self.pyomo_solution.get("selected_actions", []),
            "is_violation": is_violation,
            "prompt_id": self.problem_data.get("prompt_id"),
            "difficulty": self.problem_data.get("difficulty"),
        }

        if reward is None or not np.isfinite(reward):
            self._debug_log("ERROR: invalid reward in step")
            self._debug_log(
                f"prompt_id={self.problem_data.get('prompt_id')}"
            )
            self._debug_log(
                f"difficulty={self.problem_data.get('difficulty')}"
            )
            self._debug_log(f"action={action}")
            self._debug_log(
                f"chosen_triplet={chosen_triplet}"
            )
            self._debug_log(f"reward={reward}")
            self._debug_log(
                f"estimated_time={estimated_time}"
            )
            self._debug_log(
                f"actual_time={actual_time}"
            )
            self._debug_log(
                f"estimated_energy={estimated_energy}"
            )
            self._debug_log(
                f"actual_energy={actual_energy}"
            )
            self._debug_log(
                f"accuracy={accuracy}"
            )
            self._debug_log(
                f"time_remaining={self.time_remaining}"
            )
            self._debug_log(
                f"energy_remaining={self.energy_remaining}"
            )
            self._debug_log(
                f"T={self.problem_data.get('T')}"
            )
            self._debug_log(
                f"E={self.problem_data.get('E')}"
            )

            raise RuntimeError("Invalid reward in step")

        return obs, reward, terminated, truncated, obs_info
    
    def load_eval_problem_zero(self):
        """
        Metodo speciale chiamato dal Callback all'inizio della valutazione.
        Forza l'ambiente a posizionarsi sul Problema 0 e aggiorna lo stato.
        """
        if hasattr(self, "eval_problems_list") and len(self.eval_problems_list) > 0:
            self.eval_problem_idx = 0

            episode_pack = self.eval_problems_list[0]

            self.problem_data = episode_pack["problem_data"]
            self.pyomo_solution = episode_pack["pyomo_solution"]

            self.task_map = self.problem_data["task_map"]
            self.tasks = len(self.task_map)

            self.remaining_tasks = self.tasks
            self.current_task_index = 0

            self.time_remaining = self.problem_data["T"]
            self.energy_remaining = self.problem_data["E"]

            self.min_accuracy_so_far = 1.0
            self.accuracies = []
            self.times = []
            self.energies = []
            self.step_rewards = []
            self.e_noises = []
            self.t_noises = []
            # ------------------------------------------------------------------


            current_task_name = self.task_map[self.current_task_index]
            self.task_difficulty = self.problem_data["task_complexity"][current_task_name]

            self.update_profiles()

            self.py_Energy = sum(self.pyomo_solution["energy_usage"])
            self.py_Time = sum(self.pyomo_solution["time_usage"])

            self.state = self.observation()


            self.eval_problem_idx = 1
            
    def softplus(self, x: float) -> float:
        """
        Numerically stable implementation of:

            log(1 + exp(k*x)) / k

        np.logaddexp avoids overflow when k*x is large.
        """
        x = float(x)

        if not np.isfinite(x):
            raise RuntimeError(
                f"softplus received a non-finite value: x={x}"
            )

        if self.k <= 0:
            raise RuntimeError(
                f"Reward parameter k must be positive, got k={self.k}"
            )

        return float(np.logaddexp(0.0, self.k * x) / self.k)

    # ------------------------------------------------------------------
    # Combined per-step reward
    # ------------------------------------------------------------------
    def compute_accuracy_reward(self) -> float:
        """
        Smooth minimum-accuracy reward:

            R_acc = q_min + ((tau - 1) / alpha)
                    * log(sum_i exp(-alpha * (q_i - q_min)))
        """

        accuracies = np.asarray(
            self.accuracies,
            dtype=np.float64,
        )

        if accuracies.size == 0:
            raise RuntimeError(
                "Cannot compute reward because no accuracy values were recorded."
            )

        if not np.all(np.isfinite(accuracies)):
            self._debug_log(
                f"ERROR: invalid accuracies in compute_accuracy_reward: {accuracies}"
            )
            raise RuntimeError(
                f"Non-finite accuracy values: {accuracies}"
            )

        if self.alpha <= 0:
            raise RuntimeError(
                f"alpha must be positive, got alpha={self.alpha}"
            )

        q_min = float(self.min_accuracy_so_far)

        if not np.isfinite(q_min):
            raise RuntimeError(
                f"Invalid minimum accuracy: {q_min}"
            )

        log_terms = -self.alpha * (
            accuracies - q_min
        )

        log_S = float(
            np.logaddexp.reduce(log_terms)
        )

        accuracy_reward = float(
            q_min
            + ((self.tau - 1.0) / self.alpha) * log_S
        )

        if not np.isfinite(accuracy_reward):
            self._debug_log(
                "ERROR: non-finite accuracy reward"
            )
            self._debug_log(f"accuracies={accuracies}")
            self._debug_log(f"q_min={q_min}")
            self._debug_log(f"log_terms={log_terms}")
            self._debug_log(f"log_S={log_S}")
            self._debug_log(f"accuracy_reward={accuracy_reward}")
            raise RuntimeError(
                "Non-finite accuracy reward computed."
            )

        return accuracy_reward


    def compute_final_reward(self) -> float:
        """
        Final reward used at successful episode completion:

            R_final = delta * mean(step rewards) + eta * R_acc
        """

        mean_step_reward = (
            float(np.mean(self.step_rewards))
            if self.step_rewards
            else 0.0
        )

        accuracy_reward = self.compute_accuracy_reward()

        final_reward = float(
            self.delta * mean_step_reward
            + self.eta * accuracy_reward
        )

        if not np.isfinite(final_reward):
            self._debug_log(
                "ERROR: non-finite final reward"
            )
            self._debug_log(f"mean_step_reward={mean_step_reward}")
            self._debug_log(f"accuracy_reward={accuracy_reward}")
            self._debug_log(f"delta={self.delta}")
            self._debug_log(f"eta={self.eta}")
            raise RuntimeError(
                "Non-finite final reward computed."
            )

        return final_reward


    def compute_single_step_reward(
        self,
        task_id: str,
        accuracy: float,
        actual_time: float,
        actual_energy: float,
        previous_min_accuracy: float,
    ) -> float:
        """
        Per-step reward adapted from the combined-reward implementation.

        It rewards:
          1. preserving the running minimum accuracy,
          2. lower time consumption for the current task,
          3. lower energy consumption for the current task.

        The time/energy normalization uses the task-level profiles visible
        to the policy, while actual_time and actual_energy are the values
        charged to the budget.
        """

        eps = 1e-12

        # ------------------------------------------------------------
        # Accuracy factor
        # ------------------------------------------------------------
        # First step has no previous degradation, so use 1.0.
        # Later, if the selected action reduces the running minimum
        # accuracy, this factor becomes < 1.
        if len(self.accuracies) == 1 or previous_min_accuracy <= eps:
            accuracy_factor = 1.0
        else:
            accuracy_factor = min(
                float(previous_min_accuracy),
                float(accuracy),
            ) / max(float(previous_min_accuracy), eps)

        accuracy_factor = float(
            np.clip(accuracy_factor, 0.0, 1.0)
        )

        # ------------------------------------------------------------
        # Task-level estimated profiles visible to the policy
        # ------------------------------------------------------------
        task_times = [
            float(value)
            for key, value in self.problem_data["time_usage"].items()
            if key.endswith(f",{task_id}")
        ]

        task_energies = [
            float(value)
            for key, value in self.problem_data["energy_usage"].items()
            if key.endswith(f",{task_id}")
        ]

        if not task_times:
            raise RuntimeError(
                f"No time profiles found for task {task_id}."
            )

        if not task_energies:
            raise RuntimeError(
                f"No energy profiles found for task {task_id}."
            )

        min_time = min(task_times)
        min_energy = min(task_energies)

        # Available budget before this step.
        time_before_step = float(self.time_remaining + actual_time)
        energy_before_step = float(self.energy_remaining + actual_energy)

        # ------------------------------------------------------------
        # Time factor
        # ------------------------------------------------------------
        time_denom = max(
            time_before_step - min_time,
            eps,
        )

        time_factor = 1.0 - (
            (float(actual_time) - min_time) / time_denom
        )

        time_factor = float(
            np.clip(time_factor, 0.0, 1.0)
        )

        # ------------------------------------------------------------
        # Energy factor
        # ------------------------------------------------------------
        energy_denom = max(
            energy_before_step - min_energy,
            eps,
        )

        energy_factor = 1.0 - (
            (float(actual_energy) - min_energy) / energy_denom
        )

        energy_factor = float(
            np.clip(energy_factor, 0.0, 1.0)
        )

        step_reward = float(
            self.alpha_reward * accuracy_factor
            + self.beta_reward * time_factor
            + self.gamma_reward * energy_factor
        )

        if not np.isfinite(step_reward):
            self._debug_log(
                "ERROR: non-finite single-step reward"
            )
            self._debug_log(f"task_id={task_id}")
            self._debug_log(f"accuracy={accuracy}")
            self._debug_log(f"previous_min_accuracy={previous_min_accuracy}")
            self._debug_log(f"accuracy_factor={accuracy_factor}")
            self._debug_log(f"actual_time={actual_time}")
            self._debug_log(f"actual_energy={actual_energy}")
            self._debug_log(f"time_before_step={time_before_step}")
            self._debug_log(f"energy_before_step={energy_before_step}")
            self._debug_log(f"min_time={min_time}")
            self._debug_log(f"min_energy={min_energy}")
            self._debug_log(f"time_factor={time_factor}")
            self._debug_log(f"energy_factor={energy_factor}")
            self._debug_log(f"step_reward={step_reward}")
            raise RuntimeError(
                "Non-finite single-step reward computed."
            )

        return step_reward


    # Compatibility alias for any code that still calls compute_reward().
    def compute_reward(self) -> float:
        return self.compute_final_reward()

    def get_data_std(self, data_energy, data_time):
        # Funzione helper interna per evitare di copiare il codice due volte
        def compute_std_from_dict(self, source_data):
            temp_values = {}
            results = {}

            for key, value in source_data.items():
                parts = key.split(',')
                task_id = (parts[self.KEY_TASK_INDEX]).strip()

                if task_id not in temp_values:
                    temp_values[task_id] = []

                temp_values[task_id].append(value)

            for t_id, values_list in temp_values.items():

                if len(values_list) > 1:
                   results[t_id] = np.std(values_list)

                else:
                    results[t_id] = 0.0

            return results

        std_energy = compute_std_from_dict(self, data_energy)
        std_time = compute_std_from_dict(self, data_time)

        std_data = {
            "energy_std": std_energy,
            "time_std": std_time}

        return std_data

    def noise_data_from_std(self, data, std_data):
        noised_data = {"energy_usage": {}, "time_usage": {}}

        for key, value in data["energy_usage"].items():
            parts = key.split(',')
            task_id = (parts[self.KEY_TASK_INDEX]).strip()

            std_dev = std_data["energy_std"].get(task_id, 0)
            max_noise_value = self.noise_factor * std_dev
            noise = np.random.uniform(-max_noise_value, max_noise_value)
            noised_value = max(0, value + noise)
            noised_data["energy_usage"][key] = noised_value

        for key, value in data["time_usage"].items():
            parts = key.split(',')
            task_id = (parts[self.KEY_TASK_INDEX]).strip()

            std_dev = std_data["time_std"].get(task_id, 0)
            max_noise_value = self.noise_factor * std_dev
            noise = np.random.uniform(-max_noise_value, max_noise_value)
            noised_value = max(0, value + noise)
            noised_data["time_usage"][key] = noised_value

        return noised_data

    def pick_energy_noise(self,usage):

        #task_id = self.task_map[self.current_task_index]
        #std_dev = self.data_std["energy_std"].get(task_id, 0)
        #max_noise_value = self.noise_factor * std_dev
        #noise = np.random.uniform(-max_noise_value, max_noise_value)
        percentage = self.percentage
        noise = np.random.uniform(-percentage * usage, percentage * usage)

        return noise

    def pick_time_noise(self,usage):

        #task_id = self.task_map[self.current_task_index]
        #std_dev = self.data_std["time_std"].get(task_id, 0)
        #max_noise_value = self.noise_factor * std_dev
        #noise = np.random.uniform(-max_noise_value, max_noise_value)
        percentage = self.percentage
        noise = np.random.uniform(-percentage * usage, percentage * usage)

        return noise


    def noise_data(self):
        self.noised_data = self.noise_data_from_std(self.not_noised_data, self.data_std)
        self.data["energy_usage"] = self.noised_data["energy_usage"]
        self.data["time_usage"] = self.noised_data["time_usage"]
        return


    def update_profiles(self):

        if self.current_task_index >= self.tasks:
            self.time_profiles = np.zeros(self.num_combinations, dtype=np.float32)
            self.energy_profiles = np.zeros(self.num_combinations, dtype=np.float32)
            return

        current_task_id = self.task_map[self.current_task_index]

        time_p = np.zeros(self.num_combinations, dtype=np.float32)
        energy_p = np.zeros(self.num_combinations, dtype=np.float32)

        for i, (agent, model, param) in enumerate(self.data["combinations"]):
            key = f"{agent},{model},{param},{current_task_id}"

            time_p[i] = self.problem_data["time_usage"].get(key,0.0)
            energy_p[i] = self.problem_data["energy_usage"].get(key,0.0)

        self.time_profiles = time_p
        self.energy_profiles = energy_p

        return





