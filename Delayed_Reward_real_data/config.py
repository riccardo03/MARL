"""Configuration for the 20-prompt real profiling dataset.

The action space is NOT a Cartesian product of 3 models and 24 parameters.
It is the union of the valid model-specific configurations:

    10 configurations for gemma4:26b
     7 configurations for gemma4:e4b
     7 configurations for mistral-small3.2:24b
    ------------------------------------------------------
    24 model/configuration actions in total

Only ``config.py`` and ``generator.py`` need to replace the corresponding
files in the original ``Delayed_Reward`` package.
"""

# ---------------------------------------------------------------------------
# Real profiling data
# ---------------------------------------------------------------------------

REAL_DATA_PATH = "A4A_simple_Test05_profiling.xlsx"
REAL_DATA_SHEET = "Profiling_Data"

ALL_PROMPT_IDS = list(range(20))

# Hold-out test set: one prompt from each difficulty level.
EVAL_PROMPT_IDS = [7, 10, 12, 18]
TRAIN_PROMPT_IDS = [
    prompt_id
    for prompt_id in ALL_PROMPT_IDS
    if prompt_id not in EVAL_PROMPT_IDS
]

# Retained as a compatibility alias for code that expects PROMPT_IDS.
PROMPT_IDS = ALL_PROMPT_IDS

EXPECTED_EVAL_DIFFICULTY = {
    7: 1,
    10: 2,
    12: 3,
    18: 4,
}

if len(TRAIN_PROMPT_IDS) != 16:
    raise RuntimeError(
        f"Expected 16 training prompts, got {len(TRAIN_PROMPT_IDS)}."
    )

if len(EVAL_PROMPT_IDS) != 4:
    raise RuntimeError(
        f"Expected 4 evaluation prompts, got {len(EVAL_PROMPT_IDS)}."
    )

if set(TRAIN_PROMPT_IDS) & set(EVAL_PROMPT_IDS):
    raise RuntimeError("Training and evaluation prompt sets overlap.")

if sorted(TRAIN_PROMPT_IDS + EVAL_PROMPT_IDS) != ALL_PROMPT_IDS:
    raise RuntimeError(
        "Training and evaluation prompt IDs must partition prompts 0..19."
    )

REAL_TASK_ORDER = [
    "lookup_sales_data",
    "analyzing_data",
    "create_visualization",
]

ACCURACY_COLUMN = "accuracy"
TIME_COLUMN = "execution_time_sec"
ENERGY_COLUMN = "llm_energy_kwh"
STATUS_COLUMN = "status"
MEASURED_STATUS = "measured"
NOT_APPLICABLE_STATUS = "not_applicable"

# ---------------------------------------------------------------------------
# Exact model-specific action catalogue
# ---------------------------------------------------------------------------

MODEL_CONFIGURATIONS = {
    "gemma4:26b": (
        "vis_repeat_penalty_1_tokens12000",
        "vis_repeat_penalty_1p03_tokens12000",
        "vis_static_topk20_rp1p03_tokens14000",
        "vis_temp0p95_topk20_tokens12000",
        "vis_tokens_10000_reference",
        "vis_tokens_12000",
        "vis_tokens_14000",
        "vis_tokens_16000",
        "vis_topk20_tokens12000",
        "vis_topk20_tokens14000",
    ),
    "gemma4:e4b": (
        "analysis_max_tokens_5000",
        "baseline",
        "lookup_cot_n2",
        "lookup_cot_n4",
        "lookup_temp_0p3",
        "lookup_temp_0p8",
        "visualization_max_tokens_4000",
    ),
    "mistral-small3.2:24b": (
        "analysis_top_k_56",
        "baseline",
        "lookup_cot_n2",
        "lookup_cot_n3",
        "lookup_cot_n4",
        "lookup_repeat_penalty_1p3",
        "visualization_repeat_last_n_56",
    ),
}

MODEL_NAMES = tuple(MODEL_CONFIGURATIONS.keys())
MODELS = len(MODEL_NAMES)  # 3; retained for compatibility
PARAMETERS_PER_MODEL = {
    model: len(configurations)
    for model, configurations in MODEL_CONFIGURATIONS.items()
}
TOTAL_COMBINATIONS = sum(PARAMETERS_PER_MODEL.values())  # 24 actions

if PARAMETERS_PER_MODEL != {
    "gemma4:26b": 10,
    "gemma4:e4b": 7,
    "mistral-small3.2:24b": 7,
}:
    raise RuntimeError(
        f"Unexpected model/configuration counts: {PARAMETERS_PER_MODEL}"
    )

if TOTAL_COMBINATIONS != 24:
    raise RuntimeError(
        f"Expected 24 model/configuration actions, got {TOTAL_COMBINATIONS}."
    )

# The original environment has a single agent selector. Each action is encoded
# as ("A1", model_name, configuration_name).
AGENTS = 1

# Keep all 24 actions. Some prompt/task/action measurements are absent in the
# raw experiment; because Env.py has no action mask, missing profiles must be
# filled from real-data means rather than deleting actions.
MISSING_DATA_POLICY = "difficulty_mean"
REQUIRE_FULL_ACTION_SPACE = True

# Budgets are computed as in the original generator: for each task, average
# expected time/energy over the 24 actions, then sum over the prompt's tasks.
TIME_BUDGET_SCALE = 0.75
ENERGY_BUDGET_SCALE = 0.75

DIFFICULTY_MIN = 1
DIFFICULTY_MAX = 4

# ---------------------------------------------------------------------------
# Training-only profile augmentation
# ---------------------------------------------------------------------------

# At every training episode, one of the 16 training prompts is selected and
# its real profile is perturbed. For each task/action entry, time, energy, and
# accuracy always move in the same direction, but use independently sampled
# magnitudes. Evaluation profiles are never augmented.
AUGMENT_TRAINING_PROFILES = True
TIME_PROFILE_VARIATION = 0.10
ENERGY_PROFILE_VARIATION = 0.10
ACCURACY_PROFILE_VARIATION = 0.02

for _name, _value in {
    "TIME_PROFILE_VARIATION": TIME_PROFILE_VARIATION,
    "ENERGY_PROFILE_VARIATION": ENERGY_PROFILE_VARIATION,
    "ACCURACY_PROFILE_VARIATION": ACCURACY_PROFILE_VARIATION,
}.items():
    if not 0.0 <= _value < 1.0:
        raise RuntimeError(f"{_name} must be in [0, 1), got {_value}.")

# ---------------------------------------------------------------------------
# Four-prompt hold-out evaluation set
# ---------------------------------------------------------------------------

EVAL_DATASET_PATH = "eval_set_100.pkl"
REBUILD_EVAL_DATASET = True

# During evaluation, the policy sees estimated time and energy profiles built
# only from the training prompts of the same difficulty, task, model, and
# configuration. The environment then charges the exact held-out prompt values
# as the observed time and energy. Accuracy always comes from the held-out
# prompt itself.
EVAL_USE_TRAINING_MEAN_ESTIMATES = True

# Four difficulty/task/model/configuration groups are absent from the training
# split, so a strict same-difficulty mean does not exist for them. To preserve
# all 24 actions, use the corresponding mean across all training difficulties.
# Allowed values: "global_training_mean" or "error".
EVAL_ESTIMATE_FALLBACK = "global_training_mean"

if EVAL_ESTIMATE_FALLBACK not in {"global_training_mean", "error"}:
    raise RuntimeError(
        "EVAL_ESTIMATE_FALLBACK must be 'global_training_mean' or 'error'."
    )

# ---------------------------------------------------------------------------
# Compatibility constants used by the unchanged project
# ---------------------------------------------------------------------------

TASKS = 3

ACCURACY = [0.0, 1.0]
TIME = [0.0, 1.0]
ENERGY = [0.0, 1.0]
SOLVING_SKILL_BASELINE = 1.0
BETA = 1.0
ACC_RANDOM = 0.0
TIME_RANDOM = 0.0
SEED = 28
