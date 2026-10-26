# RL-Based Model and Configuration Selection for Agentic AI

This repository studies reinforcement-learning methods for selecting an LLM model and inference configuration at each step of a multi-step agentic-AI workflow.

The agent executes an ordered sequence of tasks under global execution-time and energy budgets. At every task, it selects one available model/configuration action. The objective is to preserve end-to-end quality—represented by the minimum accuracy obtained across the workflow—while avoiding time and energy budget violations.

The repository contains:

- delayed-reward and combined-reward formulations;
- synthetic randomly generated profiles;
- profiles measured on a real system;
- a Pyomo mixed-integer optimization baseline;
- a shared RLlib-based framework in `RL4CC/`.

---

## Repository structure

```text
RL_AGENTIC_AI/
├── README.md
├── requirements.txt
├── .gitignore
│
├── RL4CC/                         # Shared RLlib environments, models, callbacks,
│                                  # algorithms, and experiment runners
│
├── Delayed_Reward/                # PPO + delayed reward + synthetic data
├── Delayed_Reward_real_data/      # PPO + delayed reward + real profiling data
├── Combined_Reward/               # PPO + combined reward + synthetic data
├── Combined_Reward_real_data/     # PPO + combined reward + real profiling data
│
├── A4A_simple_Test05_profiling.xlsx
├── eval_set_100.pkl
├── eval_set_100_50actions.pkl
```

Run all commands from the repository root so that the method packages, `RL4CC`, the profiling workbook, and generated evaluation files are resolved consistently.

---

## Agentic workflow

The real-data experiments model an ordered data-analysis workflow containing up to three tasks:

1. `lookup_sales_data`
2. `analyzing_data`
3. `create_visualization`

The visualization step is omitted for prompts where it is marked as `not_applicable`.

At task \(j\), the agent selects an action \(a_j\), corresponding to a model and inference configuration. The selected action produces:

- task accuracy \(q_j\);
- execution time \(t_j\);
- energy consumption \(e_j\).

The global constraints are:

\[
\sum_j t_j \leq T,
\qquad
\sum_j e_j \leq E,
\]

where \(T\) and \(E\) are the workflow-level time and energy budgets.

The main quality objective is to maximize the minimum task accuracy:

\[
q_{\min}=\min_j q_j.
\]

This reflects the fact that one weak workflow step can reduce the quality of the complete result.

---

## Common environment behavior

Each method provides a Gymnasium environment named `AgentSelectionEnv`, registered through the package's `__init__.py` and executed by RLlib through `RL4CC`.

A typical episode proceeds as follows:

1. A synthetic problem or a real training prompt is selected.
2. Time and energy budgets are initialized.
3. The agent receives the state for the first task.
4. The agent selects one action per task.
5. Accuracy, time, energy, and remaining budgets are updated.
6. The episode terminates after the last task or is truncated when a budget becomes negative.
7. Callbacks record reward, accuracy, resource use, violations, and evaluation actions.

### Observations

The newer environments expose a dictionary observation containing:

| Field | Description |
|---|---|
| `time_remaining` | Remaining workflow time budget |
| `energy_remaining` | Remaining workflow energy budget |
| `min_accuracy_so_far` | Lowest accuracy selected so far |
| `task_difficulty` | Normalized difficulty of the current prompt/task |
| `time_profiles` | Expected time for every action on the current task |
| `energy_profiles` | Expected energy for every action on the current task |
| `py_Time` | Remaining time of the initial Pyomo plan |
| `py_Energy` | Remaining energy of the initial Pyomo plan |

The original synthetic delayed-reward environment has a smaller observation containing the current task index, remaining budgets, minimum accuracy, and task difficulty. It does not expose all action profiles or Pyomo-plan values.

---

## Reward formulations

### 1. Delayed reward

The delayed-reward methods provide no regular intermediate reward. The workflow-level reward is computed when the episode terminates or, in the newer real-data implementation, when it is truncated by a constraint violation.

The accuracy component is a smooth minimum-accuracy objective:

\[
R_{\mathrm{acc}}
= q_{\min}
+ \frac{\tau-1}{\alpha}
\log\left(
\sum_j \exp[-\alpha(q_j-q_{\min})]
\right).
\]

The default parameters are typically:

```python
alpha = 10
tau = 1.5
```

#### Synthetic delayed reward

The original synthetic implementation returns `0` at intermediate steps. A feasible completed workflow receives `R_acc`; a budget violation truncates the episode with zero reward.

#### Real-data delayed reward

The newer real-data implementation adds smooth time and energy violation penalties:

\[
R_{\mathrm{delayed}}
=R_{\mathrm{acc}}
-\lambda\left(P_T+P_E\right),
\]

where violations are transformed by a numerically stable softplus function:

\[
\operatorname{softplus}(x)
=\frac{\log(1+\exp(kx))}{k}.
\]

Energy violation is rescaled to the time-budget scale before applying the penalty. The current experiment uses values such as:

```python
lam = 2.5
k = 15.0
```

This formulation can assign a negative reward to a violating workflow rather than treating every violation identically.

### 2. Combined reward

The combined-reward methods provide feedback after every feasible action and then calculate a final workflow reward.

For task \(j\), the step reward is:

\[
r_j
=\alpha_r f^{\mathrm{acc}}_j
+\beta_r f^{\mathrm{time}}_j
+\gamma_r f^{\mathrm{energy}}_j.
\]

The three factors reward:

- preserving the running minimum accuracy;
- selecting an action with low time consumption for the current task;
- selecting an action with low energy consumption for the current task.

The current real-data experiment uses:

```python
alpha_reward = 0.2
beta_reward = 0.4
gamma_reward = 0.4
```

At successful workflow completion, the environment blends the mean step reward with the smooth minimum-accuracy reward:

\[
R_{\mathrm{combined}}
=\delta\left(\frac{1}{N}\sum_{j=1}^{N}r_j\right)
+\eta R_{\mathrm{acc}}.
\]

Current defaults are:

```python
delta = 0.5
eta = 0.5
```

In the combined-reward implementations, a time or energy violation truncates the episode and returns zero reward.

The main conceptual difference is therefore:

```text
Delayed reward:
    workflow-level feedback only

Combined reward:
    immediate accuracy/time/energy feedback
    + final workflow-level accuracy feedback
```

---

## Synthetic-data experiments

The synthetic methods create task complexities, action skills, accuracies, execution times, and energy values randomly.

### `Combined_Reward/` and `Delayed_Reward/ `

The current configuration defines:

```python
AGENTS = 5
MODELS = 5
PARAMETERS = 2
```

The action count is:

```text
5 agents × 5 models × 2 parameters = 50 actions
```
The problem is generated once before training. At every environment reset, time and energy profiles are perturbed relative to the original data using task-level standard deviations. Accuracy is not perturbed by this reset-time noise.

The global budgets are obtained by averaging time and energy across all actions for each task and summing the task-level averages.


The environment also applies independent time and energy runtime noise, currently sampled within a percentage of the selected usage.

---

## Real profiling data

The real-data methods use:

```text
A4A_simple_Test05_profiling.xlsx
```

with worksheet:

```text
Profiling_Data
```


### Required columns

| Column | Meaning |
|---|---|
| `repetition` | Profiling repetition identifier |
| `prompt_id` | Prompt ID, expected to cover `0` through `19` |
| `prompt` | Prompt text |
| `difficulty` | Difficulty level from `1` to `4` |
| `task` | Workflow task name |
| `model` | LLM model name |
| `configuration` | Inference configuration name |
| `accuracy` | Per-task quality score |
| `execution_time_sec` | Measured execution time in seconds |
| `llm_energy_kwh` | Measured LLM energy in kWh |
| `status` | Measurement status, e.g. `measured` or `not_applicable` |

Only rows marked `measured` are used to build numeric profiles. Repetitions are averaged for each:

```text
(prompt_id, task, model, configuration)
```

A task is included for a prompt unless all corresponding rows are marked `not_applicable`.

### Train/evaluation split

The 20 prompts are split into:

- 16 training prompts;
- four held-out evaluation prompts: `[7, 10, 12, 18]`.

The held-out set contains one prompt per difficulty:

| Prompt | Difficulty |
|---:|---:|
| 7 | 1 |
| 10 | 2 |
| 12 | 3 |
| 18 | 4 |

The generator validates that training and evaluation prompts are disjoint and jointly cover all prompt IDs from `0` to `19`.

### Real action catalogue

The real action space is the union of model-specific configurations, not a Cartesian product:

| Model | Number of configurations |
|---|---:|
| `gemma4:26b` | 10 |
| `gemma4:e4b` | 7 |
| `mistral-small3.2:24b` | 7 |
| **Total** | **24** |

For compatibility with the original environment and Pyomo model, each standard action is encoded as:

```python
("A1", model_name, configuration_name)
```

The PPO real-data environments therefore expose `Discrete(24)`. 

### Missing measurements

The real-data generators preserve the full 24-action catalogue. When an exact training profile is missing, they use means calculated from training data only:

1. mean for the same difficulty, task, model, and configuration;
2. global training mean for the same task, model, and configuration.

Held-out prompts are not used to calculate these fallback means, preventing evaluation leakage.

Exact held-out profiles are required for evaluation-time accuracy and observed resource consumption.

### Training augmentation

Every training episode uniformly samples one of the 16 training prompts. Each task/action profile can then be perturbed.

For a given profile key, accuracy, time, and energy move in the same randomly selected direction, while their percentage magnitudes are sampled independently.

Current settings:

| Package | Time variation | Energy variation | Accuracy variation | Budget scale |
|---|---:|---:|---:|---:|
| `Delayed_Reward_real_data/` | 10% | 10% | 2% | `0.75` |
| `Combined_Reward_real_data/` | 10% | 10% | 2% | `0.75` |

After augmentation, budgets are recomputed from the profiles presented to the policy.

For every task, the generator averages expected time and expected energy over all actions and then sums the task means:

\[
T=s_T\sum_j \operatorname{mean}_a(t_{j,a}),
\qquad
E=s_E\sum_j \operatorname{mean}_a(e_{j,a}).
\]

The scale factors \(s_T\) and \(s_E\) are configured independently for each method.

---

## Estimated versus observed evaluation values

The real-data evaluation intentionally separates what the policy knows from what the real system produces.

For each held-out prompt:

- `time_usage` and `energy_usage` contain estimates derived only from training prompts;
- `observed_time_usage` and `observed_energy_usage` contain the exact held-out measurements;
- `accuracy` contains the exact held-out accuracy;
- the policy selects an action using estimated profiles;
- the environment charges the exact observed time and energy;
- no additional random runtime noise is added during held-out evaluation.

This design measures whether a policy trained from profiling estimates still behaves effectively when deployed on actual held-out measurements.

Calling `Generator.generate_combinations()` builds the current evaluation dataset:

```text
eval_set_100.pkl
```

Despite the historical filename, the real-data generator currently writes exactly four evaluation problems.

`eval_set_100_50actions.pkl` is a legacy dataset. It should be kept only if historical 50-action experiments explicitly references it. The current 24-action real-data PPO configurations use `eval_set_100.pkl`.

---

## Pyomo optimization baseline

Each method includes a Pyomo model that solves the corresponding selection problem as a mixed-integer program.

Decision variable:

\[
x_{j,a}=
\begin{cases}
1,&\text{action }a\text{ is selected for task }j,\\
0,&\text{otherwise.}
\end{cases}
\]

The baseline maximizes \(z\), the minimum selected task accuracy:

\[
\max z
\]

subject to:

\[
\sum_a x_{j,a}=1 \quad \forall j,
\]

\[
\sum_{j,a}x_{j,a}t_{j,a}\le T,
\]

\[
\sum_{j,a}x_{j,a}e_{j,a}\le E,
\]

\[
\sum_a x_{j,a}q_{j,a}\ge z \quad \forall j.
\]

The code uses HiGHS through either:

```python
pyo.SolverFactory("highs")
```

or:

```python
pyo.SolverFactory("appsi_highs")
```

The Python package `highspy` must therefore be installed.

During real-data evaluation, the sequential re-optimization baseline plans with training-derived estimates and charges the selected action using the exact held-out time and energy.

---

## Installation

A Unix-like environment is recommended. The current combined real-data callback uses `fcntl` for process-safe JSON writing, which is available on Linux and macOS but not natively on Windows.

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The environment must include at least:

- Ray with RLlib;
- PyTorch;
- Gymnasium;
- NumPy;
- pandas;
- Matplotlib;
- Pyomo;
- HiGHS/`highspy`;
- `openpyxl` for the real `.xlsx` dataset.

### 3. Verify the solver

```bash
python - <<'PY'
import pyomo.environ as pyo

for name in ("appsi_highs", "highs"):
    solver = pyo.SolverFactory(name)
    print(name, solver.available(exception_flag=False))
PY
```

At least the solver used by the selected method must print `True`.

---

## Running an experiment

Run one method at a time from the repository root.

### PPO with synthetic delayed reward

```bash
python -m Delayed_Reward
```

### PPO with real-data delayed reward

```bash
python -m Delayed_Reward_real_data
```

### PPO with synthetic combined reward

```bash
python -m Combined_Reward
```

### PPO with real-data combined reward

```bash
python -m Combined_Reward_real_data
```

Each package's `__main__.py` defines:

- environment parameters;
- reward parameters;
- custom model architecture;
- rollout workers;
- GPU allocation;
- evaluation interval;
- checkpoint interval;
- maximum training iterations;
- output directory.

The checked-in GPU settings are machine-specific. On a CPU-only machine, set the relevant GPU counts to zero and remove assumptions about a particular `local_gpu_idx`.

---

## Evaluation callbacks and metrics

Callbacks collect metrics such as:

- violation indicator;
- final minimum accuracy;
- total execution time;
- total energy consumption;
- total episode reward;
- Pyomo minimum accuracy;
- selected action index;
- selected model and configuration;
- prompt ID and difficulty;
- estimated and observed time;
- estimated and observed energy;
- per-step estimation errors.

---

## Generated outputs

Training outputs are written below the configured `logdir`, currently:

```text
OUTPUT/
```

A typical experiment directory contains:

```text
OUTPUT/PPO_AgentSelectionEnv_<timestamp>/
├── complete_config/
├── checkpoints/
├── evaluations.json
├── exp_progress.json
├── progress.csv
├── result.json
├── accuracy_comparison_plot.png
├── training_reward_plot.png
├── violation_evolution.png
├── accuracy_evolution.png
└── Violation_Rate.txt
```

Depending on the selected `RL4CC` experiment class and method-specific analysis script, some filenames may differ.

