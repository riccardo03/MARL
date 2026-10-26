"""Real-data replacement for the original synthetic problem generator.

The public interface is unchanged:

* ``generate_combinations()`` returns the fixed action set.
* ``generate_new_problem(data)`` returns one problem in the exact dictionary
  format expected by the existing Env.py and Pyomo code.

Training episodes uniformly sample one of the 16 training prompts. Each
selected real profile is augmented before it is returned: for every task/action
entry, time, energy, and accuracy move in the same randomly selected direction,
while their multiplier magnitudes are sampled independently. The four held-out
prompts are used only to build the exact evaluation dataset and are not augmented.

The unchanged Env.py may still add its separate runtime noise to realized time
and energy after an action is selected.
"""

from __future__ import annotations

import copy
import os
import pickle
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from . import config


Action = Tuple[str, str, str]
ProfileKey = Tuple[int, str, str, str]


class Generator:
    """Load the real prompt profiles and expose the original generator API."""

    _cached_path: Path | None = None
    _cached_frame: pd.DataFrame | None = None

    def __init__(self):
        self.read_data()
        random.seed(self.seed)
        self._load_real_profiles()

    def read_data(self):
        """Keep the attributes used by the original project."""
        self.tasks = config.TASKS
        self.agents = config.AGENTS
        # The real action space is model-specific, not a Cartesian product.
        self.model_configurations = {
            model: tuple(configurations)
            for model, configurations in config.MODEL_CONFIGURATIONS.items()
        }
        self.model_names = tuple(self.model_configurations.keys())
        self.models = len(self.model_names)
        self.parameters_per_model = {
            model: len(configurations)
            for model, configurations in self.model_configurations.items()
        }
        self.total_combinations = sum(self.parameters_per_model.values())
        self.accuracy = config.ACCURACY
        self.time = config.TIME
        self.energy = config.ENERGY
        self.solving_skill_baseline = config.SOLVING_SKILL_BASELINE
        self.beta = config.BETA
        self.acc_random = config.ACC_RANDOM
        self.time_random = config.TIME_RANDOM
        self.seed = config.SEED

    # ------------------------------------------------------------------
    # Data loading and preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_path(path_value: str) -> Path:
        path = Path(path_value).expanduser()
        if path.is_absolute() and path.exists():
            return path.resolve()

        package_dir = Path(__file__).resolve().parent
        candidates = [
            Path.cwd() / path,
            package_dir / path,
            package_dir.parent / path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        searched = "\n  - ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"Real profiling file {path_value!r} was not found. Searched:\n"
            f"  - {searched}"
        )

    @classmethod
    def _read_real_file(cls, path: Path) -> pd.DataFrame:
        if cls._cached_path == path and cls._cached_frame is not None:
            return cls._cached_frame.copy()

        try:
            frame = pd.read_excel(
                path,
                sheet_name=config.REAL_DATA_SHEET,
            )
        except ImportError as exc:
            raise ImportError(
                "Reading the .xlsx real dataset requires openpyxl. "
                "Install it with: pip install openpyxl"
            ) from exc

        cls._cached_path = path
        cls._cached_frame = frame.copy()
        return frame

    def _load_real_profiles(self):
        self.real_data_path = self._resolve_path(config.REAL_DATA_PATH)
        frame = self._read_real_file(self.real_data_path)

        required_columns = {
            "repetition",
            "prompt_id",
            "prompt",
            "difficulty",
            "task",
            "model",
            "configuration",
            config.ACCURACY_COLUMN,
            config.TIME_COLUMN,
            config.ENERGY_COLUMN,
            config.STATUS_COLUMN,
        }
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(
                "Real profiling file is missing columns: "
                + ", ".join(sorted(missing))
            )

        frame = frame.copy()
        frame["prompt_id"] = pd.to_numeric(
            frame["prompt_id"], errors="raise"
        ).astype(int)
        frame["difficulty"] = pd.to_numeric(
            frame["difficulty"], errors="raise"
        ).astype(int)
        frame[config.STATUS_COLUMN] = (
            frame[config.STATUS_COLUMN].astype(str).str.strip().str.lower()
        )

        frame = frame[frame["prompt_id"].isin(config.PROMPT_IDS)].copy()
        found_prompts = sorted(frame["prompt_id"].unique().tolist())
        expected_prompts = sorted(config.PROMPT_IDS)
        if found_prompts != expected_prompts:
            raise ValueError(
                f"Expected prompt IDs {expected_prompts}, but found "
                f"{found_prompts}."
            )

        self.raw_frame = frame
        self.all_prompt_ids = expected_prompts
        self.train_prompt_ids = sorted(config.TRAIN_PROMPT_IDS)
        self.eval_prompt_ids = sorted(config.EVAL_PROMPT_IDS)

        unknown_train = sorted(set(self.train_prompt_ids) - set(expected_prompts))
        unknown_eval = sorted(set(self.eval_prompt_ids) - set(expected_prompts))
        if unknown_train or unknown_eval:
            raise ValueError(
                "Unknown prompt IDs in the train/evaluation split: "
                f"train={unknown_train}, evaluation={unknown_eval}."
            )

        if set(self.train_prompt_ids) & set(self.eval_prompt_ids):
            raise ValueError("Training and evaluation prompt sets overlap.")

        if sorted(self.train_prompt_ids + self.eval_prompt_ids) != expected_prompts:
            raise ValueError(
                "Training and evaluation prompt IDs do not partition all "
                "20 real prompts."
            )

        # Compatibility alias: metadata and exact profiles are retained for
        # all prompts, but training sampling uses train_prompt_ids only.
        self.prompt_ids = self.all_prompt_ids

        # Prompt metadata.
        self.prompt_text: Dict[int, str] = (
            frame.groupby("prompt_id")["prompt"].first().to_dict()
        )
        self.prompt_difficulty: Dict[int, int] = (
            frame.groupby("prompt_id")["difficulty"].first().to_dict()
        )

        for prompt_id, expected_difficulty in config.EXPECTED_EVAL_DIFFICULTY.items():
            actual_difficulty = int(self.prompt_difficulty[prompt_id])
            if actual_difficulty != expected_difficulty:
                raise ValueError(
                    f"Evaluation prompt P{prompt_id} was expected to have "
                    f"difficulty {expected_difficulty}, but has difficulty "
                    f"{actual_difficulty}."
                )

        # A task is part of a prompt unless every row is explicitly marked as
        # not applicable. This naturally removes visualization from prompts
        # that do not request a chart.
        self.prompt_tasks: Dict[int, List[str]] = {}
        for prompt_id in self.prompt_ids:
            prompt_rows = frame[frame["prompt_id"] == prompt_id]
            tasks: List[str] = []
            for task in config.REAL_TASK_ORDER:
                task_rows = prompt_rows[prompt_rows["task"] == task]
                if task_rows.empty:
                    continue
                statuses = set(task_rows[config.STATUS_COLUMN].tolist())
                if statuses != {config.NOT_APPLICABLE_STATUS}:
                    tasks.append(task)
            if not tasks:
                raise ValueError(f"Prompt {prompt_id} has no applicable tasks.")
            self.prompt_tasks[prompt_id] = tasks

        # Average only successfully measured repetitions.
        measured = frame[
            frame[config.STATUS_COLUMN] == config.MEASURED_STATUS
        ].copy()
        for column in (
            config.ACCURACY_COLUMN,
            config.TIME_COLUMN,
            config.ENERGY_COLUMN,
        ):
            measured[column] = pd.to_numeric(
                measured[column], errors="coerce"
            )
        measured = measured.dropna(
            subset=[
                config.ACCURACY_COLUMN,
                config.TIME_COLUMN,
                config.ENERGY_COLUMN,
            ]
        )

        grouped = (
            measured.groupby(
                ["prompt_id", "task", "model", "configuration"],
                dropna=False,
                sort=False,
            )
            .agg(
                accuracy=(config.ACCURACY_COLUMN, "mean"),
                time=(config.TIME_COLUMN, "mean"),
                energy=(config.ENERGY_COLUMN, "mean"),
                repetitions=("repetition", "nunique"),
            )
            .reset_index()
        )

        self.exact_profiles: Dict[ProfileKey, Dict[str, float]] = {}
        for row in grouped.itertuples(index=False):
            key: ProfileKey = (
                int(row.prompt_id),
                str(row.task),
                str(row.model),
                str(row.configuration),
            )
            self.exact_profiles[key] = {
                "accuracy": float(row.accuracy),
                "time": float(row.time),
                "energy": float(row.energy),
                "repetitions": int(row.repetitions),
            }

        # Build the action catalogue explicitly from config.MODEL_CONFIGURATIONS.
        # This produces 10 + 7 + 7 = 24 actions, not 3 * 24 actions.
        configured_model_configs: List[Tuple[str, str]] = [
            (model, configuration)
            for model, configurations in self.model_configurations.items()
            for configuration in configurations
        ]

        data_model_configs = {
            (str(row.model), str(row.configuration))
            for row in frame[["model", "configuration"]]
            .drop_duplicates()
            .itertuples(index=False)
        }
        configured_set = set(configured_model_configs)

        missing_from_data = sorted(configured_set - data_model_configs)
        unexpected_in_data = sorted(data_model_configs - configured_set)
        if missing_from_data or unexpected_in_data:
            messages = []
            if missing_from_data:
                messages.append(
                    "Configured model/configuration pairs missing from the "
                    "profiling file: "
                    + ", ".join(f"{m}/{c}" for m, c in missing_from_data)
                )
            if unexpected_in_data:
                messages.append(
                    "Profiling-file model/configuration pairs missing from "
                    "config.MODEL_CONFIGURATIONS: "
                    + ", ".join(f"{m}/{c}" for m, c in unexpected_in_data)
                )
            raise ValueError("\n".join(messages))

        if len(configured_model_configs) != config.TOTAL_COMBINATIONS:
            raise RuntimeError(
                "The configured action catalogue contains "
                f"{len(configured_model_configs)} actions, but "
                f"TOTAL_COMBINATIONS={config.TOTAL_COMBINATIONS}."
            )

        all_model_configs = configured_model_configs

        policy = str(config.MISSING_DATA_POLICY).strip().lower()
        if policy not in {"drop_incomplete_actions", "difficulty_mean"}:
            raise ValueError(
                "MISSING_DATA_POLICY must be 'drop_incomplete_actions' "
                "or 'difficulty_mean'."
            )
        self.missing_data_policy = policy

        if policy == "drop_incomplete_actions":
            retained: List[Tuple[str, str]] = []
            dropped: List[Tuple[str, str]] = []
            for model, configuration in all_model_configs:
                complete = all(
                    (prompt_id, task, model, configuration)
                    in self.exact_profiles
                    for prompt_id in self.prompt_ids
                    for task in self.prompt_tasks[prompt_id]
                )
                (retained if complete else dropped).append(
                    (model, configuration)
                )
            self.model_config_actions = retained
            self.dropped_model_config_actions = dropped
        else:
            self.model_config_actions = all_model_configs
            self.dropped_model_config_actions = []

        if not self.model_config_actions:
            raise ValueError("No usable model/configuration actions remain.")

        if (
            getattr(config, "REQUIRE_FULL_ACTION_SPACE", False)
            and len(self.model_config_actions) != config.TOTAL_COMBINATIONS
        ):
            raise RuntimeError(
                "The real-data action space must contain exactly "
                f"{config.TOTAL_COMBINATIONS} model/configuration pairs, "
                f"but {len(self.model_config_actions)} remain. Use "
                "MISSING_DATA_POLICY='difficulty_mean' to retain all actions."
            )

        # Existing code expects a three-part action tuple. The real action has
        # model and configuration, so a fixed A1 occupies the first component.
        self.combinations: List[Action] = [
            ("A1", model, configuration)
            for model, configuration in self.model_config_actions
        ]

        # Real-data means used only when MISSING_DATA_POLICY=difficulty_mean.
        self._build_imputation_tables(grouped)

        action_counts = {
            model: sum(1 for m, _ in self.model_config_actions if m == model)
            for model in self.model_names
        }
        print(
            f"[Generator] Loaded {len(self.all_prompt_ids)} real prompts and "
            f"{len(self.combinations)} model/configuration actions "
            f"from {self.real_data_path}."
        )
        print(f"[Generator] Training prompts ({len(self.train_prompt_ids)}): "
              f"{self.train_prompt_ids}")
        print(f"[Generator] Evaluation prompts ({len(self.eval_prompt_ids)}): "
              f"{self.eval_prompt_ids}")
        print(f"[Generator] Actions per model: {action_counts}")
        if self.dropped_model_config_actions:
            print(
                "[Generator] Dropped incomplete actions: "
                + ", ".join(
                    f"{model}/{configuration}"
                    for model, configuration
                    in self.dropped_model_config_actions
                )
            )

    def _build_imputation_tables(self, grouped: pd.DataFrame):
        # IMPORTANT: fallback means are estimated from training prompts only.
        # This prevents information from the four held-out evaluation prompts
        # from leaking into training or into missing-value imputation.
        training_grouped = grouped[
            grouped["prompt_id"].isin(self.train_prompt_ids)
        ].copy()
        if training_grouped.empty:
            raise ValueError("No measured profiles remain in the training split.")

        with_difficulty = training_grouped.copy()
        with_difficulty["difficulty"] = with_difficulty["prompt_id"].map(
            self.prompt_difficulty
        )

        diff_means = (
            with_difficulty.groupby(
                ["difficulty", "task", "model", "configuration"],
                dropna=False,
            )[["accuracy", "time", "energy"]]
            .mean()
            .reset_index()
        )
        self.difficulty_means = {
            (
                int(row.difficulty),
                str(row.task),
                str(row.model),
                str(row.configuration),
            ): {
                "accuracy": float(row.accuracy),
                "time": float(row.time),
                "energy": float(row.energy),
            }
            for row in diff_means.itertuples(index=False)
        }

        global_means = (
            training_grouped.groupby(
                ["task", "model", "configuration"],
                dropna=False,
            )[["accuracy", "time", "energy"]]
            .mean()
            .reset_index()
        )
        self.global_means = {
            (
                str(row.task),
                str(row.model),
                str(row.configuration),
            ): {
                "accuracy": float(row.accuracy),
                "time": float(row.time),
                "energy": float(row.energy),
            }
            for row in global_means.itertuples(index=False)
        }

    def _get_profile(
        self,
        prompt_id: int,
        real_task: str,
        model: str,
        configuration: str,
    ) -> Dict[str, float]:
        exact_key = (prompt_id, real_task, model, configuration)
        if exact_key in self.exact_profiles:
            return self.exact_profiles[exact_key]

        if self.missing_data_policy != "difficulty_mean":
            raise KeyError(
                "Missing exact real profile for "
                f"prompt={prompt_id}, task={real_task}, "
                f"model={model}, configuration={configuration}."
            )

        difficulty = self.prompt_difficulty[prompt_id]
        difficulty_key = (
            difficulty,
            real_task,
            model,
            configuration,
        )
        if difficulty_key in self.difficulty_means:
            return self.difficulty_means[difficulty_key]

        global_key = (real_task, model, configuration)
        if global_key in self.global_means:
            return self.global_means[global_key]

        raise KeyError(
            "No real-data fallback exists for "
            f"prompt={prompt_id}, task={real_task}, "
            f"model={model}, configuration={configuration}."
        )

    def _get_evaluation_estimate(
        self,
        difficulty: int,
        real_task: str,
        model: str,
        configuration: str,
    ) -> Dict[str, float]:
        """Return a training-only time/energy estimate for evaluation.

        The primary estimate is the mean across training prompts with the same
        difficulty, task, model, and configuration. If that exact group is
        absent and config permits it, the fallback is the corresponding mean
        across all training difficulties. Accuracy is intentionally ignored
        here because evaluation accuracy must come from the held-out prompt.
        """
        difficulty_key = (
            int(difficulty),
            real_task,
            model,
            configuration,
        )
        profile = self.difficulty_means.get(difficulty_key)
        if profile is not None:
            return {
                "time": float(profile["time"]),
                "energy": float(profile["energy"]),
                "source": "same_difficulty_training_mean",
            }

        fallback_mode = str(config.EVAL_ESTIMATE_FALLBACK).strip().lower()
        if fallback_mode == "global_training_mean":
            global_key = (real_task, model, configuration)
            profile = self.global_means.get(global_key)
            if profile is not None:
                return {
                    "time": float(profile["time"]),
                    "energy": float(profile["energy"]),
                    "source": "global_training_mean",
                }

        raise KeyError(
            "No training-only evaluation estimate exists for "
            f"difficulty={difficulty}, task={real_task}, model={model}, "
            f"configuration={configuration}."
        )

    # ------------------------------------------------------------------
    # Original Generator API
    # ------------------------------------------------------------------

    def generate_combinations(self):
        skill = {
            f"{agent},{model},{parameter}": 1.0
            for agent, model, parameter in self.combinations
        }

        data = {
            "E": None,
            "T": None,
            "combinations": list(self.combinations),
            "skill": skill,
            "task_complexity": None,
            "accuracy": None,
            "energy_usage": None,
            "time_usage": None,
            "task_map": None,
            "time": self.time,
            "energy": self.energy,
        }

        # The original callbacks.py loads eval_set_100.pkl. Create that file
        # from the exact four held-out real prompts before training starts.
        self._ensure_evaluation_dataset(data)
        return data

    def generate_new_problem(self, data):
        """Sample and augment one of the 16 training prompts only."""
        prompt_id = random.choice(self.train_prompt_ids)
        problem = self._build_problem(prompt_id, data)

        if config.AUGMENT_TRAINING_PROFILES:
            self._augment_training_problem(problem)

        return problem

    # ------------------------------------------------------------------
    # Training-only profile augmentation
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_same_direction_multipliers(direction: float) -> Tuple[float, float, float]:
        """Return time, energy, and accuracy multipliers with one common sign."""
        time_multiplier = 1.0 + direction * random.uniform(
            0.0, float(config.TIME_PROFILE_VARIATION)
        )
        energy_multiplier = 1.0 + direction * random.uniform(
            0.0, float(config.ENERGY_PROFILE_VARIATION)
        )
        accuracy_multiplier = 1.0 + direction * random.uniform(
            0.0, float(config.ACCURACY_PROFILE_VARIATION)
        )
        return time_multiplier, energy_multiplier, accuracy_multiplier

    def _augment_training_problem(self, problem: dict) -> None:
        """Perturb a training profile in place and recompute its budgets.

        A separate direction is sampled for each task/action key. Within that
        key, time, energy, and accuracy all increase together or all decrease
        together, but by different independently sampled percentages.
        """
        accuracy = problem["accuracy"]
        time_usage = problem["time_usage"]
        energy_usage = problem["energy_usage"]

        common_keys = set(accuracy) & set(time_usage) & set(energy_usage)
        if common_keys != set(accuracy) or common_keys != set(time_usage) or common_keys != set(energy_usage):
            raise RuntimeError(
                "Accuracy, time, and energy profiles must contain identical keys."
            )

        for key in sorted(common_keys):
            direction = random.choice((-1.0, 1.0))
            (
                time_multiplier,
                energy_multiplier,
                accuracy_multiplier,
            ) = self._sample_same_direction_multipliers(direction)

            time_usage[key] = max(
                0.0, float(time_usage[key]) * time_multiplier
            )
            energy_usage[key] = max(
                0.0, float(energy_usage[key]) * energy_multiplier
            )
            accuracy[key] = float(
                np.clip(
                    float(accuracy[key]) * accuracy_multiplier,
                    0.0,
                    1.0,
                )
            )

        # The original generator derives T and E from the average profile of
        # each task. Recompute them after augmentation so the budgets match the
        # profile presented to the agent in this episode.
        task_ids = list(problem["task_map"].values())
        task_time_means: List[float] = []
        task_energy_means: List[float] = []

        for task_id in task_ids:
            suffix = f",{task_id}"
            task_times = [
                value
                for key, value in time_usage.items()
                if key.endswith(suffix)
            ]
            task_energies = [
                value
                for key, value in energy_usage.items()
                if key.endswith(suffix)
            ]

            if not task_times or not task_energies:
                raise RuntimeError(
                    f"No augmented profiles were found for task {task_id}."
                )

            task_time_means.append(float(np.mean(task_times)))
            task_energy_means.append(float(np.mean(task_energies)))

        problem["T"] = float(config.TIME_BUDGET_SCALE) * sum(task_time_means)
        problem["E"] = float(config.ENERGY_BUDGET_SCALE) * sum(task_energy_means)
        problem["time"] = [
            min(time_usage.values()),
            max(time_usage.values()),
        ]
        problem["energy"] = [
            min(energy_usage.values()),
            max(energy_usage.values()),
        ]
        problem["profile_augmented"] = True

    # ------------------------------------------------------------------
    # Problem construction
    # ------------------------------------------------------------------

    def _normalize_difficulty(self, difficulty: int) -> float:
        low = float(config.DIFFICULTY_MIN)
        high = float(config.DIFFICULTY_MAX)
        if high <= low:
            return 0.0
        return float(np.clip((difficulty - low) / (high - low), 0.0, 1.0))

    def _build_problem(self, prompt_id: int, data: dict) -> dict:
        real_tasks = self.prompt_tasks[prompt_id]

        # T1/T2/T3 preserve workflow order in the existing Pyomo code, which
        # sorts task identifiers lexicographically.
        task_map = {
            index: f"T{index + 1}"
            for index in range(len(real_tasks))
        }
        real_task_map = {
            task_map[index]: real_task
            for index, real_task in enumerate(real_tasks)
        }

        normalized_difficulty = self._normalize_difficulty(
            self.prompt_difficulty[prompt_id]
        )
        task_complexity = {
            task_id: normalized_difficulty
            for task_id in task_map.values()
        }

        accuracy: Dict[str, float] = {}
        time_usage: Dict[str, float] = {}
        energy_usage: Dict[str, float] = {}

        task_times: Dict[str, List[float]] = {
            task_id: [] for task_id in task_map.values()
        }
        task_energies: Dict[str, List[float]] = {
            task_id: [] for task_id in task_map.values()
        }

        for agent, model, configuration in data["combinations"]:
            for task_id, real_task in real_task_map.items():
                profile = self._get_profile(
                    prompt_id,
                    real_task,
                    model,
                    configuration,
                )
                key = f"{agent},{model},{configuration},{task_id}"
                accuracy[key] = float(
                    np.clip(profile["accuracy"], 0.0, 1.0)
                )
                time_usage[key] = max(0.0, float(profile["time"]))
                energy_usage[key] = max(0.0, float(profile["energy"]))
                task_times[task_id].append(time_usage[key])
                task_energies[task_id].append(energy_usage[key])

        T = float(config.TIME_BUDGET_SCALE) * sum(
            float(np.mean(values)) for values in task_times.values()
        )
        E = float(config.ENERGY_BUDGET_SCALE) * sum(
            float(np.mean(values)) for values in task_energies.values()
        )

        return {
            "E": E,
            "T": T,
            "combinations": list(data["combinations"]),
            "skill": data["skill"],
            "task_complexity": task_complexity,
            "accuracy": accuracy,
            "energy_usage": energy_usage,
            "time_usage": time_usage,
            "task_map": task_map,
            "time": [
                min(time_usage.values()),
                max(time_usage.values()),
            ],
            "energy": [
                min(energy_usage.values()),
                max(energy_usage.values()),
            ],
            # Extra metadata is ignored by the existing environment but is
            # useful for debugging and evaluation analysis.
            "prompt_id": prompt_id,
            "prompt": self.prompt_text[prompt_id],
            "difficulty": self.prompt_difficulty[prompt_id],
            "real_task_map": real_task_map,
        }

    def _build_evaluation_problem(self, prompt_id: int, data: dict) -> dict:
        """Build one held-out evaluation problem.

        * ``time_usage`` and ``energy_usage`` are estimates computed only from
          the training split. They are shown to the policy in the observation.
        * ``observed_time_usage`` and ``observed_energy_usage`` are the exact
          held-out prompt measurements and are charged by Env.step().
        * ``accuracy`` is always the exact held-out prompt accuracy.
        """
        real_tasks = self.prompt_tasks[prompt_id]
        task_map = {
            index: f"T{index + 1}"
            for index in range(len(real_tasks))
        }
        real_task_map = {
            task_map[index]: real_task
            for index, real_task in enumerate(real_tasks)
        }

        difficulty = int(self.prompt_difficulty[prompt_id])
        normalized_difficulty = self._normalize_difficulty(difficulty)
        task_complexity = {
            task_id: normalized_difficulty
            for task_id in task_map.values()
        }

        accuracy: Dict[str, float] = {}
        estimated_time: Dict[str, float] = {}
        estimated_energy: Dict[str, float] = {}
        observed_time: Dict[str, float] = {}
        observed_energy: Dict[str, float] = {}
        estimate_source: Dict[str, str] = {}

        task_estimated_times: Dict[str, List[float]] = {
            task_id: [] for task_id in task_map.values()
        }
        task_estimated_energies: Dict[str, List[float]] = {
            task_id: [] for task_id in task_map.values()
        }

        fallback_entries: List[str] = []

        for agent, model, configuration in data["combinations"]:
            for task_id, real_task in real_task_map.items():
                exact_key = (prompt_id, real_task, model, configuration)
                exact_profile = self.exact_profiles.get(exact_key)
                if exact_profile is None:
                    raise KeyError(
                        "The held-out prompt has no exact measured profile for "
                        f"prompt={prompt_id}, task={real_task}, model={model}, "
                        f"configuration={configuration}."
                    )

                estimate = self._get_evaluation_estimate(
                    difficulty,
                    real_task,
                    model,
                    configuration,
                )

                key = f"{agent},{model},{configuration},{task_id}"

                # Accuracy is never estimated during evaluation.
                accuracy[key] = float(
                    np.clip(exact_profile["accuracy"], 0.0, 1.0)
                )

                # Policy-visible expected profiles: training-set means only.
                estimated_time[key] = max(0.0, float(estimate["time"]))
                estimated_energy[key] = max(0.0, float(estimate["energy"]))

                # Runtime observations: exact held-out prompt profiles.
                observed_time[key] = max(0.0, float(exact_profile["time"]))
                observed_energy[key] = max(0.0, float(exact_profile["energy"]))

                estimate_source[key] = str(estimate["source"])
                if estimate["source"] != "same_difficulty_training_mean":
                    fallback_entries.append(
                        f"P{prompt_id}/{real_task}/{model}/{configuration}"
                    )

                task_estimated_times[task_id].append(estimated_time[key])
                task_estimated_energies[task_id].append(estimated_energy[key])

        # Budgets must be available before execution, so they are derived from
        # the estimated profiles rather than from the held-out observations.
        T = float(config.TIME_BUDGET_SCALE) * sum(
            float(np.mean(values))
            for values in task_estimated_times.values()
        )
        E = float(config.ENERGY_BUDGET_SCALE) * sum(
            float(np.mean(values))
            for values in task_estimated_energies.values()
        )

        return {
            "E": E,
            "T": T,
            "combinations": list(data["combinations"]),
            "skill": data["skill"],
            "task_complexity": task_complexity,
            "accuracy": accuracy,
            # Existing Env.update_profiles() reads these two dictionaries.
            "time_usage": estimated_time,
            "energy_usage": estimated_energy,
            # Env.step() reads these only in evaluation mode.
            "observed_time_usage": observed_time,
            "observed_energy_usage": observed_energy,
            "evaluation_estimate_source": estimate_source,
            "evaluation_fallback_entries": fallback_entries,
            "task_map": task_map,
            "time": [min(estimated_time.values()), max(estimated_time.values())],
            "energy": [min(estimated_energy.values()), max(estimated_energy.values())],
            "prompt_id": prompt_id,
            "prompt": self.prompt_text[prompt_id],
            "difficulty": difficulty,
            "real_task_map": real_task_map,
            "is_evaluation_problem": True,
        }

    # ------------------------------------------------------------------
    # Exact four-prompt hold-out evaluation dataset
    # ------------------------------------------------------------------

    def _evaluation_path(self) -> Path:
        configured = Path(config.EVAL_DATASET_PATH).expanduser()
        if configured.is_absolute():
            return configured
        # callbacks.py resolves its hard-coded path from the working directory.
        return (Path.cwd() / configured).resolve()

    def _ensure_evaluation_dataset(self, data: dict):
        output_path = self._evaluation_path()
        if output_path.exists() and not config.REBUILD_EVAL_DATASET:
            return

        # Lazy import avoids introducing a circular import while the package is
        # being initialized.
        from .Pyomo_model import pyomo_solver as solver

        evaluation_problems = []
        all_fallback_entries: List[str] = []

        for prompt_id in self.eval_prompt_ids:
            problem_data = self._build_evaluation_problem(prompt_id, data)

            # The initial optimizer sees the same estimated profiles as the RL
            # policy. solve_with_reopt() later charges exact observed profiles.
            pyomo_solution = solver.solve_new_problem(problem_data)

            all_fallback_entries.extend(
                problem_data.get("evaluation_fallback_entries", [])
            )
            evaluation_problems.append(
                {
                    "id": prompt_id,
                    "problem_data": problem_data,
                    "pyomo_solution": pyomo_solution,
                }
            )

        expected_count = len(self.eval_prompt_ids)
        if len(evaluation_problems) != expected_count:
            raise RuntimeError(
                "The evaluation dataset must contain exactly "
                f"{expected_count} held-out prompts, but contains "
                f"{len(evaluation_problems)}."
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary_path.open("wb") as stream:
            pickle.dump(
                evaluation_problems,
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(temporary_path, output_path)
        print(
            "[Generator] Wrote 4-prompt evaluation set with training-mean "
            f"estimates and exact held-out observations {self.eval_prompt_ids} "
            f"to {output_path}."
        )
        if all_fallback_entries:
            print(
                "[Generator] Evaluation estimate fallback was required for "
                f"{len(all_fallback_entries)} entries:\n  - "
                + "\n  - ".join(all_fallback_entries)
            )
