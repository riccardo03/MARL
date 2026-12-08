from ray.rllib.env.env_context import EnvContext
from .Pyomo_model import pyomo_solver as solver
from Combined_Reward.Pyomo_model import reference_cache
from gymnasium.spaces import Discrete, Box, Dict
import gymnasium as gym
import numpy as np
import random
import copy
import pickle
from typing import List, Tuple, Dict as TypingDic
from .generator import Generator




class AgentSelectionEnv(gym.Env):


    def __init__(self, env_config: EnvContext):
        self.KEY_TASK_INDEX = 3
        # --- Config ---
        self.load_configuration(env_config)
        self.generator = Generator(seed=self.seed)
        self.remaining_tasks = 0


        # generate the problem with the value specified in the config

        
        # internal state
        self.current_task_index = -1
        self.time_remaining = -1
        self.energy_remaining = -1
        self.min_accuracy_so_far = 1.0
        self.task_difficulty = -1
        self.accuracies = []

        self.define_action_space()
        self.define_observation_space()
        self.step_counter = 0
        
        self.pyomo_solution = None
        self.pyomo_margin_solution = None
        self.py_Energy = None
        self.py_Time = None
        
        self.energy_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32)
        self.accuracy_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32)      
        self.time_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32)


        self.reset(seed=self.seed)

    def load_configuration(self, env_config: EnvContext) :

        raw_data = env_config.get('data', None)
        self.not_noised_data = copy.deepcopy(raw_data)
        self.data = copy.deepcopy(raw_data)

        self.task_map = self.data["task_map"]
        self.tasks = len(self.task_map)
        self.max_tasks = self.data["max_tasks"]
        # Observation bounds must also cover the largest test problems (Test L: up to 25 tasks).
        self.max_tasks = max(
            self.max_tasks,
            env_config.get("max_tasks_obs", self.max_tasks)
        )
        self.num_combinations = len(self.data["combinations"])
        self.agents = len(set(c[0] for c in self.data["combinations"]))
        self.models = len(set(c[1] for c in self.data["combinations"]))
        self.parameters = len(set(c[2] for c in self.data["combinations"]))

        self.time=self.data["time"]
        self.energy=self.data["energy"]

      
        # parameters for the reward function
        self.alpha = env_config.get('alpha',10)
        self.tau = env_config.get('tau',1.5)
        
        self.alpha_reward = env_config.get(
            "alpha_reward",
            0.333
        )

        self.beta_reward = env_config.get(
            "beta_reward",
            0.333
        )

        self.gamma = env_config.get(
            "gamma",
            0.333
        )

        self.delta = env_config.get(
            "delta",
            0.5
        )

        self.eta = env_config.get(
            "eta",
            0.5
        )

        base_seed = env_config.get("seed", 42)

        worker_index = getattr(
            env_config,
            "worker_index",
            0
        )

        vector_index = getattr(
            env_config,
            "vector_index",
            0
        )

        self.seed = (
            base_seed
            + worker_index * 1000
            + vector_index
        )
        self.noise_factor = env_config.get("noise_factor",0.0)
        self.pyomo_margin = env_config.get("pyomo_margin", 0.0)
        # Pyomo reference at the end of evaluation episodes: off to skip
        # it (e.g. hyperparameter search); cache_path: precomputed
        # references of the fixed test problems (reference_cache.py).
        self.pyomo_reference = env_config.get("pyomo_reference", True)
        self.pyomo_cache_path = env_config.get("pyomo_cache_path", None)
        self.use_pyomo_in_state = env_config.get(
            "use_pyomo_in_state",
            True
        )

        self.is_eval = False
        # Optional fixed test set (S/M/L). None = random evaluation problems.
        self.test_set = None
        self.test_index = 0
        self.test_problem = None
        test_set_path = env_config.get("test_set_path", None)
        if test_set_path:
            with open(test_set_path, "rb") as f:
                self.test_set = pickle.load(f)



    def define_action_space(self):

        self.num_combinations = self.agents * self.parameters * self.models
        self.action_space = Discrete(self.num_combinations)

    def define_observation_space(self):
        max_time = self.max_tasks * self.time[1]
        max_energy = (
            self.max_tasks
            * self.energy[1]
            * self.time[1]
            / 3600
        )

        spaces = {
            "total_tasks": Box(
                low=0,
                high=self.max_tasks,
                shape=(1,),
                dtype=np.float32
            ),
            "remaining_tasks": Box(
                low=0,
                high=self.max_tasks,
                shape=(1,),
                dtype=np.float32
            ),
            "time_remaining": Box(
                low=-np.inf,
                high=max_time,
                shape=(1,),
                dtype=np.float32
            ),
            "energy_remaining": Box(
                low=-np.inf,
                high=max_energy,
                shape=(1,),
                dtype=np.float32
            ),
            "min_accuracy_so_far": Box(
                low=0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            ),
            "task_difficulty": Box(
                low=0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            ),
            "energy_profiles": Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_combinations,),
                dtype=np.float32
            ),
            "time_profiles": Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_combinations,),
                dtype=np.float32
            ),
            "accuracy_profiles": Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_combinations,),
                dtype=np.float32
            ),
        }

        if self.use_pyomo_in_state:
            spaces["py_Energy"] = Box(
                low=-np.inf,
                high=np.inf,
                shape=(1,),
                dtype=np.float32
            )

            spaces["py_Time"] = Box(
                low=-np.inf,
                high=np.inf,
                shape=(1,),
                dtype=np.float32
            )

        self.observation_space = Dict(spaces)
    
    
    def observation(self) :

        obs = {
            "total_tasks": np.array([self.tasks], dtype=np.float32),
            "remaining_tasks": np.array([self.remaining_tasks], dtype=np.float32),
            "time_remaining": np.array([self.time_remaining], dtype=np.float32),
            "energy_remaining": np.array([self.energy_remaining], dtype=np.float32),
            "min_accuracy_so_far": np.array([self.min_accuracy_so_far], dtype=np.float32),
            "task_difficulty": np.array([self.task_difficulty],dtype=np.float32),
            "energy_profiles": self.energy_profiles,
            "time_profiles": self.time_profiles,
            "accuracy_profiles": self.accuracy_profiles
        }
        if self.use_pyomo_in_state:
            obs["py_Energy"] = np.array(
                [self.py_Energy],
                dtype=np.float32
            )

            obs["py_Time"] = np.array(
                [self.py_Time],
                dtype=np.float32
            )

        obs_info = {
        }

        return obs, obs_info


    def reset(self, *, seed: int = None, options: dict = None):
        
        super().reset(seed=seed)
        if seed is not None:
            self.seed = seed
            self.generator = Generator(
                seed=seed
            )
        
        
        self.test_problem = None
        if self.test_set is not None and self.is_eval:
            # Test phase: next fixed problem from the S/M/L file.
            self.test_problem = self.test_set[
                self.test_index % len(self.test_set)
            ]
            self.test_index += 1
            self.not_noised_data = copy.deepcopy(
                self.test_problem["problem_data"]
            )
        else:
            self.not_noised_data = (
                self.generator.generate_data()
            )

        self.data = copy.deepcopy(
            self.not_noised_data
        )

        # Refresh episode-dependent references.
        self.task_map = self.data["task_map"]
        self.tasks = len(self.task_map)

        # Generate a fresh noisy realization for this
        # newly generated problem.
        self.noise_data()
        if self.test_problem is not None:
            self.apply_fixed_noise(self.test_problem["noise_u"])
        self.pyomo_margin_solution = None
        if self.use_pyomo_in_state:

            # State information is based on nominal data,
            # not on the future realized noise.
            self.pyomo_solution = solver.solve_new_problem(
                self.not_noised_data
            )
            
            expected_tasks = len(
                self.not_noised_data["task_map"]
            )

            actual_energy = len(
                self.pyomo_solution["energy_usage"]
            )

            actual_time = len(
                self.pyomo_solution["time_usage"]
            )

            if (
                actual_energy != expected_tasks
                or actual_time != expected_tasks
            ):
                raise RuntimeError(
                    "Invalid Pyomo state solution: "
                    f"expected {expected_tasks} tasks, "
                    f"got {actual_energy} energy values "
                    f"and {actual_time} time values."
                )

        else:
            self.pyomo_solution = None
        
        if self.use_pyomo_in_state:
            self.py_Energy = sum(
                self.pyomo_solution["energy_usage"])

            self.py_Time = sum(
                self.pyomo_solution["time_usage"])

        else:
            self.py_Energy = None
            self.py_Time = None
        
        self.remaining_tasks = len(self.task_map)
        self.current_task_index = 0
        self.time_remaining = self.data["T"]
        self.energy_remaining = self.data["E"]
        self.min_accuracy_so_far = 1.0
        self.task_difficulty = self.data["task_complexity"][self.task_map[self.current_task_index]]
        self.accuracies = []
        # Reward-specific bookkeeping.
        self.times = []
        self.energies = []
        self.step_rewards = []
        # Profiles for the actual current task, T1.
        self.update_profiles()
        return self.observation()

    def step(self, action: int):
        # action validation

        chosen_triplet = self.data["combinations"][action]
        current_task = self.task_map[self.current_task_index]

        agent, model, param = chosen_triplet
        key = f"{agent},{model},{param},{current_task}"

        time_consumed = self.data["time_usage"][key]
        energy_consumed = self.data["energy_usage"][key]
        accuracy = self.data["accuracy"][key]
        ####################
        nominal_time = self.not_noised_data[
            "time_usage"
        ][key]

        nominal_energy = self.not_noised_data[
            "energy_usage"
        ][key]
        self.times.append(
            nominal_time
        )

        self.energies.append(
            nominal_energy
        )
       

        self.time_remaining -= time_consumed
        self.energy_remaining -= energy_consumed
        self.min_accuracy_so_far = min(self.min_accuracy_so_far, accuracy)
        self.accuracies.append(accuracy)
        task_idx = self.current_task_index

        if self.use_pyomo_in_state:

            self.py_Energy -= (
                self.pyomo_solution[
                    "energy_usage"
                ][task_idx]
            )

            self.py_Time -= (
                self.pyomo_solution[
                    "time_usage"
                ][task_idx]
            )

        self.remaining_tasks -= 1
        self.current_task_index+=1


        reward = 0
        truncated = False
        terminated = False

        is_violation = (
            self.time_remaining < 0
            or self.energy_remaining < 0
        )

        if is_violation:

            terminated = True

        elif self.remaining_tasks == 0:

            terminated = True

            reward = self.compute_final_reward()

        else:

            reward = (
                self.compute_single_step_reward()
            )

            self.step_rewards.append(
                reward
            )

        if not terminated and not truncated :

            self.task_difficulty = self.data["task_complexity"][self.task_map[self.current_task_index]]
            self.update_profiles()

        else :
            self.task_difficulty = 0.0
            self.time_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )

            self.energy_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )
            self.accuracy_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )
            if self.is_eval:
                self.pyomo_solution = self.pyomo_reference_solution(0.0)
                if self.pyomo_margin > 0:
                    self.pyomo_margin_solution = (
                        self.pyomo_reference_solution(self.pyomo_margin)
                    )
        
        
        
        obs,obs_info = self.observation()

        obs_info = {
            "chosen_triplet": chosen_triplet,
            "accuracy": accuracy,
            "time_cost": time_consumed,
            "energy_cost": energy_consumed,
            "min_accuracy_so_far" : self.min_accuracy_so_far,
            "reward":reward,
            "is_violation": is_violation,
            "pyomo_solution": (
                self.pyomo_solution["accuracy"]
                if self.pyomo_solution is not None
                else None
            ),
            "pyomo_violation": (
                self.pyomo_solution.get("violation")
                if self.pyomo_solution is not None
                else None
            ),
            "pyomo_margin_accuracy": (
                self.pyomo_margin_solution["accuracy"]
                if self.pyomo_margin_solution is not None
                else None
            ),
            "pyomo_margin_violation": (
                self.pyomo_margin_solution["violation"]
                if self.pyomo_margin_solution is not None
                else None
            ),
            "budget_T": self.not_noised_data["T"],
            "num_tasks": self.tasks,
            "test_problem_id": (
                self.test_problem["id"]
                if self.test_problem is not None
                else -1
            ),
            "budget_E": self.not_noised_data["E"],
            "pyomo_time_used": (
                float(sum(self.pyomo_solution["time_usage"]))
                if self.pyomo_solution is not None
                else None
            ),
            "pyomo_energy_used": (
                float(sum(self.pyomo_solution["energy_usage"]))
                if self.pyomo_solution is not None
                else None
            ),
            "pyomo_margin_plan_infeasible": (
                self.pyomo_margin_solution.get("plan_infeasible", False)
                if self.pyomo_margin_solution is not None
                else None
            ),
            "pyomo_margin_time_used": (
                float(sum(self.pyomo_margin_solution["time_usage"]))
                if self.pyomo_margin_solution is not None
                else None
            ),
            "pyomo_margin_energy_used": (
                float(sum(self.pyomo_margin_solution["energy_usage"]))
                if self.pyomo_margin_solution is not None
                else None
            ),
        }

        self.step_counter +=1
        #print("Current step: " + str(self.step_counter))
        return obs, reward, terminated, truncated, obs_info

    # MODIFIED LSU
    def compute_modified_lsu(self):

        accuracies = np.array(
            self.accuracies
        )

        S = np.exp(
            -self.alpha
            * (
                accuracies
                - self.min_accuracy_so_far
            )
        ).sum()

        S = max(
            S,
            1e-10
        )

        reward = self.min_accuracy_so_far

        reward += (
            (self.tau - 1)
            / self.alpha
        ) * np.log(S)

        

        return reward 
    
    def compute_final_reward(self) :
        mean_step_rew = np.mean(self.step_rewards) if len(self.step_rewards)>0 else 0
        reward =(self.delta * mean_step_rew + 
                 self.eta * self.compute_modified_lsu())
        return reward

    def compute_single_step_reward(self):

        j = self.current_task_index

        if j == 1:
            accuracy_factor = 1
        else:
            accuracy_factor = (
                min(self.accuracies[:j])
                / min(self.accuracies[:j - 1])
            )

        current_task = self.task_map[j - 1]

        time_values = [
            value
            for key, value
            in self.not_noised_data[
                "time_usage"
            ].items()
            if key.endswith(
                f",{current_task}"
            )
        ]

        min_time = min(time_values)
        max_time = max(time_values)

        energy_values = [
            value
            for key, value
            in self.not_noised_data[
                "energy_usage"
            ].items()
            if key.endswith(
                f",{current_task}"
            )
        ]

        min_energy = min(energy_values)
        max_energy = max(energy_values)

        time_remaining = (
            self.time_remaining
            + self.times[j - 1]
        )

        energy_remaining = (
            self.energy_remaining
            + self.energies[j - 1]
        )

        reward = (
            self.alpha_reward
            * accuracy_factor

            + self.beta_reward
            * (
                1
                - (
                    self.times[j - 1]
                    - min_time
                )
                / (
                    max_time
                    - min_time
                )
            )

            + self.gamma
            * (
                1
                - (
                    self.energies[j - 1]
                    - min_energy
                )
                / (
                    max_energy
                    - min_energy
                )
            )
        )

        return reward


    def noise_data(self):

        self.noised_data = {
            "energy_usage": {},
            "time_usage": {}
        }

        # Energy: uniform ±percentage noise
        for key, value in self.not_noised_data[
            "energy_usage"
        ].items():

            max_noise_value = (
                self.noise_factor
                * value
            )

            noise = self.np_random.uniform(
                -max_noise_value,
                max_noise_value
            )

            self.noised_data[
                "energy_usage"
            ][key] = value + noise

        # Time: uniform ±percentage noise
        for key, value in self.not_noised_data[
            "time_usage"
        ].items():

            max_noise_value = (
                self.noise_factor
                * value
            )

            noise = self.np_random.uniform(
                -max_noise_value,
                max_noise_value
            )

            self.noised_data[
                "time_usage"
            ][key] = value + noise

        # Actual execution uses the hidden noisy realization.
        self.data["energy_usage"] = (
            self.noised_data["energy_usage"]
        )

        self.data["time_usage"] = (
            self.noised_data["time_usage"]
        )

    def pyomo_reference_solution(self, margin: float):
        """
        Pyomo (SAIMPS) reference of the current problem: from the cache for
        a fixed test problem whose inputs and solver are unchanged, solved
        otherwise; None if the reference is disabled.
        """
        if not self.pyomo_reference:
            return None
        if self.test_problem is not None and self.pyomo_cache_path:
            cached = reference_cache.lookup(
                self.pyomo_cache_path, self.test_problem,
                self.noise_factor, margin, solver
            )
            if cached is not None:
                return copy.deepcopy(cached)
        return solver.solve_with_reopt(
            self.not_noised_data,
            self.noised_data,
            margin=margin
        )

    def apply_fixed_noise(self, noise_u):
        # Test set: replace the random noise with the saved draws u in [-1, 1],
        # so every model faces the same real costs.
        for cost in ("time_usage", "energy_usage"):
            for key, value in self.not_noised_data[cost].items():
                self.noised_data[cost][key] = (
                    value * (1 + self.noise_factor * noise_u[cost][key])
                )
            self.data[cost] = self.noised_data[cost]

    def update_profiles(self):

        # Terminal state: there is no current task.
        if self.current_task_index >= self.tasks:

            self.time_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )

            self.energy_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )
            self.accuracy_profiles = np.zeros(
                self.num_combinations,
                dtype=np.float32
            )
            return

        current_task = self.task_map[
            self.current_task_index
        ]

        time_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32
        )

        energy_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32
        )
        accuracy_profiles = np.zeros(
            self.num_combinations,
            dtype=np.float32
        )

        for i, (
            agent,
            model,
            param
        ) in enumerate(
            self.not_noised_data[
                "combinations"
            ]
        ):

            key = (
                f"{agent},"
                f"{model},"
                f"{param},"
                f"{current_task}"
            )

            time_profiles[i] = (
                self.not_noised_data[
                    "time_usage"
                ][key]
            )

            energy_profiles[i] = (
                self.not_noised_data[
                    "energy_usage"
                ][key]
            )
            accuracy_profiles[i] = (
                self.not_noised_data[
                    "accuracy"
                ][key]
            )

        self.time_profiles = time_profiles
        self.energy_profiles = energy_profiles
        self.accuracy_profiles = accuracy_profiles



