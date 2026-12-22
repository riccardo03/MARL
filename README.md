# RL-Based Model and Configuration Selection for Agentic AI

This repository studies reinforcement-learning methods for selecting an LLM model and inference configuration at each step of a multi-step agentic-AI workflow.

The agent executes an ordered sequence of tasks under global execution-time and energy budgets. At every task, it selects one available model/configuration action. The objective is to preserve end-to-end quality—represented by the minimum accuracy obtained across the workflow—while avoiding time and energy budget violations.

The repository contains:

- delayed-reward and combined-reward formulations;
- synthetic randomly generated profiles;
- profiles measured on a real system;
- a Pyomo mixed-integer optimization baseline;
- a multi-cluster extension, where several agents learn together.

Training runs on RLlib through [RL4CC](https://github.com/FFede0/RL4CC), installed as a dependency.

---

## Repository structure

```text
├── Delayed_Reward/                # PPO + delayed reward + synthetic data
├── Delayed_Reward_real_data/      # PPO + delayed reward + real profiling data
├── Combined_Reward/               # PPO + combined reward + synthetic data
├── Combined_Reward_real_data/     # PPO + combined reward + real profiling data
├── MultiCluster/                  # Several clusters learning together (IQL, VDN, QMIX, PPO)
├── analysis/                      # Test sets, Pyomo references, tables and figures
│
├── run_all.sh                     # Launches the four single-agent experiments
├── run_multicluster.sh            # Launches the multi-cluster grid
├── run_tune.sh                    # Launches the hyperparameter search
│
├── A4A_simple_Test05_profiling.xlsx   # Real profiling data
├── test_sets_SML.pkl              # 300 fixed test problems (synthetic experiments)
├── validation_sets_SML.pkl        # 300 other problems, for hyperparameters and checkpoint selection
├── saimps_SML.pkl                 # Pyomo results on the test problems
├── pyomo_cache_SML.pkl            # The results without margin, as read by MultiCluster
├── eval_set_100.pkl               # Held-out prompts (real-data experiments)
└── eval_set_100_50actions.pkl     # Legacy dataset, not used by the code
```

Each of the four single-agent packages has the same files:

| File | Content |
|---|---|
| `__main__.py` | Configuration of the experiment and its launch |
| `Env.py` | Gymnasium environment `AgentSelectionEnv` |
| `generator.py`, `config.py` | Problem generator and its parameters |
| `Pyomo_model/` | Optimization baseline |
| `callbacks.py` | Training and evaluation metrics |
| `training_analisys.py` (`stampa.py` in `Combined_Reward`) | Figures of a finished run |

Run all commands from the repository root: packages and data files are looked up from there.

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
6. The episode ends after the last task or as soon as a budget becomes negative (violation).
7. Callbacks record reward, accuracy, resource use, violations, and evaluation actions.

### Observations

The observation is a dictionary. It describes the current task and the state of the workflow:

| Field | Description | Synthetic | Real data |
|---|---|:---:|:---:|
| `time_remaining` | Remaining workflow time budget | yes | yes |
| `energy_remaining` | Remaining workflow energy budget | yes | yes |
| `min_accuracy_so_far` | Lowest accuracy obtained so far | yes | yes |
| `task_difficulty` | Difficulty of the current task, in [0, 1] | yes | yes |
| `time_profiles` | Expected time of every action on the current task | yes | yes |
| `energy_profiles` | Expected energy of every action on the current task | yes | yes |
| `accuracy_profiles` | Accuracy of every action on the current task | yes | no |
| `total_tasks` | Number of tasks of the workflow | yes | no |
| `remaining_tasks` | Tasks still to be executed | yes | no |
| `py_Time`, `py_Energy` | Remaining time and energy of the initial Pyomo plan | optional, off (`use_pyomo_in_state`) | yes |

---

## Reward formulations

### 1. Delayed reward

The delayed-reward methods give 0 at every intermediate step. The workflow-level reward is computed at the end of the episode.

The accuracy component is a smooth minimum-accuracy objective:

\[
R_{\mathrm{acc}}
= q_{\min}
+ \frac{\tau-1}{\alpha}
\log\left(
\sum_j \exp[-\alpha(q_j-q_{\min})]
\right).
\]

The default parameters are:

```python
alpha = 10
tau = 1.5
```

#### Synthetic delayed reward

A workflow completed within the budgets receives `R_acc`. A budget violation ends the episode with zero reward.

#### Real-data delayed reward

The real-data version subtracts smooth penalties for the excess over the time and energy budgets:

\[
R_{\mathrm{delayed}}
=R_{\mathrm{acc}}
-\lambda\left(P_T+P_E\right),
\]

where the excess \(x\) over each budget (negative if the budget is respected) goes through a softplus function:

\[
\operatorname{softplus}(x)
=\frac{\log(1+\exp(kx))}{k}.
\]

The energy excess is first converted to the scale of the time budget. The experiment uses:

```python
lam = 2.5
k = 15.0
```

A violating workflow can therefore receive a negative reward, which depends on how large the violation is.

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

The time and energy factors are 1 for the cheapest action. With synthetic data they are 0 for the most expensive action of the task; with real data they are 0 for a cost equal to the whole remaining budget.

All the experiments use these weights (in the synthetic packages and in `MultiCluster/`, `gamma_reward` is called `gamma`):

```python
alpha_reward = 0.2
beta_reward = 0.4
gamma_reward = 0.4
```

When the workflow is completed, the environment blends the mean step reward with the smooth minimum-accuracy reward:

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

A time or energy violation ends the episode with zero reward.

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

`Combined_Reward/` and `Delayed_Reward/` use randomly generated task complexities, action skills, accuracies, execution times, and energy values.

The generator is configured in `config.py`:

```python
TASKS = 17      # maximum workflow length in training
AGENTS = 5
MODELS = 5
PARAMETERS = 2
```

The action count is:

```text
5 agents × 5 models × 2 parameters = 50 actions
```

**Training.** Every episode has a new random problem with 1 to 17 tasks. Each global budget is the mean cost over all actions, summed over the tasks.

**Runtime noise.** The agent and Pyomo plan with the expected time and energy. The costs actually paid differ from them by a uniform random percentage, up to ±10% by default (`NOISE`). Accuracy has no noise.

**Evaluation.** The greedy policy plays the 300 fixed problems of `test_sets_SML.pkl`: 100 short (1-9 tasks), 100 medium (10-17) and 100 long (18-25, longer than in training). Their noise is fixed too, so that every policy faces the same costs. See [analysis/README.md](analysis/README.md).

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

To keep the action format of the synthetic packages, each action is encoded as:

```python
("A1", model_name, configuration_name)
```

The action space of the real-data environments is therefore `Discrete(24)`.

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

`Generator.generate_combinations()`, called at the start of every training, writes the evaluation dataset:

```text
eval_set_100.pkl
```

Despite its name, the file contains four problems, one per held-out prompt.

`eval_set_100_50actions.pkl` belongs to older 50-action experiments and is not read by the current code.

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

The problem is solved with HiGHS (`highspy`), through the Pyomo solver `appsi_highs`.

The evaluation reference, called SAIMPS, solves the problem again after every task: it plans with the expected costs, executes the first task of the plan, pays its real cost and re-optimises the remaining tasks with the remaining budgets. With synthetic data there is also a second reference, which plans with budgets reduced by 10% to absorb the noise.

The single-agent packages compute SAIMPS during the evaluation. `MultiCluster/` reads the results on the 300 synthetic test problems from `pyomo_cache_SML.pkl`; if the file is missing or no longer matches the solver, it computes them too: same results, but slower.

---

## Installation

Python 3.11 on Linux. The launch scripts are written for `bash`, and `MultiCluster/tune.py` and the callbacks of the real-data packages use `fcntl`, which is not available on Windows.

### 1. Create an environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the experiments, including RL4CC at a fixed commit.

### 3. Verify the solver

```bash
python -c "import pyomo.environ as pyo; print(bool(pyo.SolverFactory('appsi_highs').available(exception_flag=False)))"
```

It must print `True`.

---

## Running an experiment

From the repository root:

```bash
python -m Delayed_Reward                # synthetic data, delayed reward
python -m Combined_Reward               # synthetic data, combined reward
python -m Delayed_Reward_real_data      # real data, delayed reward
python -m Combined_Reward_real_data     # real data, combined reward

./run_all.sh                            # the four of them in background, logs in logs/
```

The configuration (environment, reward, network, PPO, evaluation and checkpoints) is in the `__main__.py` of each package. Some values can be set with environment variables:

| Variable | Default | Packages |
|---|---|---|
| `MAX_ITERATIONS` | 1000 synthetic, 4000 `Delayed_Reward_real_data`, 2000 `Combined_Reward_real_data` | all |
| `NUM_ROLLOUT_WORKERS` | 4 | all |
| `NUM_GPUS` | 0 | all |
| `RUN_SEED` | 28 | synthetic |
| `NOISE` | 0.10 | synthetic |
| `LSE_TAU`, `LSE_KAPPA` | 1.5, 10 | synthetic |

```bash
RUN_SEED=29 MAX_ITERATIONS=200 python -m Combined_Reward
```

---

## Multi-cluster experiments

`MultiCluster/` trains several clusters in the same episode, each with its own workflow, and compares what they share during learning: nothing (IQL), network parameters, experience, averaged weights, a mixer (VDN/QMIX) or a PPO critic.

```bash
python -m MultiCluster --sharing mixer --mixer vdn   # one run
./run_multicluster.sh                                # whole grid
```

### Clusters that finish early

The episode continues until every cluster has finished its workflow. A cluster that finishes earlier stays in the episode with a frozen observation and zero reward. With `mask_inactive_agents` (on by default, `--no-mask-inactive-agents` disables it; it was called `cluster_done` before):

- the cluster's last step is treated as terminal, so no future value is added to its target;
- the idle steps after it are left out of learning. With VDN/QMIX the finished cluster enters the mixer with Q = 0, so it does not disturb the clusters that are still active.

The environment only knows which clusters are active at the current step. The algorithm therefore stores a `done` and a `weight` value per cluster in the replay buffer, together with each transition.

`MultiClusterQ` runs made with the default settings before commit `448e7be` used a single episode-wide `done` flag and are not directly comparable with newer ones.

See [MultiCluster/README.md](MultiCluster/README.md) for the environment, the algorithms, the evaluation protocol, the hyperparameter search and the history of the changes.

---

## Evaluation callbacks and metrics

Callbacks collect, for every episode:

- violation indicator;
- final minimum accuracy;
- total execution time;
- total energy consumption;
- total episode reward;
- Pyomo minimum accuracy.

In the evaluations with real data they also save, for every step of the agent and of Pyomo:

- selected action index;
- selected model and configuration;
- prompt ID and difficulty;
- estimated and observed time;
- estimated and observed energy;
- per-step estimation errors.

---

## Generated outputs

Every run has its own directory, `OUTPUT/<package>/PPO_AgentSelectionEnv_<timestamp>/`:

```text
├── complete_config/                  # configuration of the run
├── checkpoints/
├── progress.csv, result.json         # training metrics of every iteration
├── evaluations.json                  # evaluation results, one value per episode
├── exp_progress.json                 # last iteration and mean time per iteration
├── violation_rate.txt                # Violation_Rate.txt in Delayed_Reward
└── *.png                             # training and evaluation figures
```

The multi-cluster runs are in `OUTPUT/MultiCluster/<cluster_env>/<run name>/`.

The real-data packages also write `evaluation_actions.json`, with the actions of the agent and of Pyomo, in the directory from which they are launched. Every run appends its evaluations to the same file: move it away before starting a new run.

None of these files is versioned.
