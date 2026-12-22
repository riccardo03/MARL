# MultiCluster

`MultiCluster/` extends the single-agent problem (`Combined_Reward`, `Delayed_Reward`) to several clusters that learn at the same time. Each agent controls one cluster and selects a model configuration for every task of its own workflow, within its own time and energy budgets.

The question it studies: **the clusters are independent, so what is worth sharing between them while they learn?**

Contents:

1. [Environment](#1-environment)
2. [Algorithms](#2-algorithms)
3. [Clusters that finish early](#3-clusters-that-finish-early)
4. [Evaluation](#4-evaluation)
5. [Making the comparison fair](#5-making-the-comparison-fair)
6. [Hyperparameter search](#6-hyperparameter-search)
7. [Running the experiments](#7-running-the-experiments)
8. [What changed over time, and why](#8-what-changed-over-time-and-why)
9. [Known limits](#9-known-limits)

| File | Content |
|---|---|
| `env.py` | `MultiClusterEnv`: n single-agent environments stepped together |
| `algorithms.py` | `MultiClusterQ`: IQL, the sharing modes, VDN and QMIX |
| `ppo.py` | `MultiClusterPPO`: one actor per cluster, shared or separate critics |
| `config.py` | Environment and training defaults |
| `callbacks.py` | Training and evaluation metrics |
| `sanity_check.py` | Checks of the environment, without learning |
| `tune.py` | Hyperparameter search with Optuna |
| `analysis.py` | Curves and convergence table |
| `status.py` | Progress of the launched runs |
| `evaluate_checkpoints.py` | Checkpoint selection on the validation set, then one test evaluation |
| `plot_validation.py` | Figures of the validation runs of the search |

## 1. Environment

`MultiClusterEnv` contains n copies of the single-agent `AgentSelectionEnv`.

- **Independent clusters.** Each one has its own workflows, budgets and reward. No cluster can affect another through the environment: whatever they share happens in the learning algorithm.
- **Homogeneous clusters.** They all have the same 50 actions and the same observation, so a network or a transition of one cluster is meaningful for the others.
- **Reward.** `--cluster-env` selects `Combined_Reward` (default) or `Delayed_Reward`.
- **Observation.** 156 values: total and remaining tasks, remaining time and energy, minimum accuracy so far, task difficulty, and the time, energy and accuracy profiles of the 50 actions. The Pyomo plan is not part of it.
- **End of an episode.** A cluster finishes when its workflow is completed or exceeds a budget. The episode ends when every cluster has finished (see [section 3](#3-clusters-that-finish-early)).

`sanity_check.py` verifies that a cluster behaves exactly like the single-agent environment with the same seed, whatever the other clusters do. It also reports a random and a greedy policy as simple references.

## 2. Algorithms

### MultiClusterQ

It extends the VDN/QMIX implementation of RL4CC. One option, `--sharing`, selects what the clusters share:

| `--sharing` | Networks | What is shared |
|---|---|---|
| `none` | one per cluster | Nothing: independent Q-learning (IQL), the baseline |
| `params` | one for all | The network, trained on the transitions of every cluster |
| `buffer` | one per cluster | The experience: each network is trained on the transitions of every cluster |
| `average` | one per cluster | The weights, averaged every `--average-interval` iterations |
| `mixer` | one per cluster | The objective: VDN or QMIX (`--mixer`) on the sum of the cluster rewards |

Weight averaging has two topologies (`--average-topology`): `full`, where every cluster receives the global mean (federated averaging), and `ring`, where each cluster averages with its two neighbours (gossip).

`--double-q` uses the Double DQN target in any mode. It is off by default.

### MultiClusterPPO

Each cluster has its own actor, trained only on its own trajectories. `--critic` selects what is shared:

- `shared`: one critic trained on the trajectories of all clusters;
- `separate`: one critic per cluster (independent PPO, the baseline).

The critic sees only the cluster's own observation, not a global state. The clusters are independent, so a cluster's return depends only on its own state.

The shared critic uses minibatches n times larger, so it takes about as many gradient steps as each separate critic. A difference between the two then comes from the amount of data, not from the number of updates.

## 3. Clusters that finish early

### The problem

The episode continues until **every** cluster has finished. Example with two clusters, where A finishes at step 3 and B at step 5:

```text
step        1    2    3    4    5
cluster A   ●    ●    ■    –    –
cluster B   ●    ●    ●    ●    ■

● working    ■ last step of the workflow    – finished, waiting
```

At steps 4 and 5 cluster A is still present, because VDN and QMIX need every agent at every step. Its observation is frozen, its reward is 0 and its actions are ignored.

With only an episode-wide `done` flag (0 0 0 0 1), this harms learning in two ways:

1. **A bootstraps past its own end.** The target is `reward + gamma * (1 - done) * max Q(next)`. At step 3 A has `done = 0`, so its target includes the estimated value of the frozen state. The true value is 0, but the network does not know it, and the error propagates to the earlier steps.
2. **A disturbs B.** VDN and QMIX combine the values into one `Q_tot` with one loss. An error in A's estimate while A is idle also changes the update of B's network. In IQL the error stays inside A.

### The solution: `mask_inactive_agents`

This is the option of the same name in RL4CC, called `cluster_done` here before RL4CC had it. RL4CC provides it for VDN and QMIX only, off by default; `MultiClusterQ` extends it to the modes without a mixer and turns it on by default. Configurations and checkpoints saved with the old name are still read, and converted.

Two values are stored per cluster at every step:

- `done`: 1 at the step in which **that cluster** finishes;
- `weight`: 1 if the cluster was active at the start of the step, 0 if it had already finished.

| step | A: weight | A: done | B: weight | B: done |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 1 | 0 |
| 2 | 1 | 0 | 1 | 0 |
| 3 | 1 | **1** (A finishes) | 1 | 0 |
| 4 | **0** (A is idle) | 0 | 1 | 0 |
| 5 | **0** | 1 (no effect) | 1 | **1** (B finishes, episode ends) |

A's `done = 1` at step 5 comes from the end of the episode. It has no effect, because the weight is 0.

- **Modes without a mixer:** `done` removes the future value from the target of the last step, and idle steps have zero weight in the loss.
- **VDN/QMIX:** an idle cluster enters the mixer with Q = 0 and next value 0, so its network receives no gradient. The next value is also 0 at the cluster's last step. With VDN, `Q_tot` and the target become sums over the active clusters. With QMIX the mixer still depends on the global state, so `Q_tot` is not a plain sum.
- **PPO:** it does not need the option. It always keeps only the active steps and ends each trajectory at the cluster's last step.

Example with VDN at step 4 (invented numbers, `gamma = 1`):

| | Q_A | Q_B | Q_tot | reward | next Q_A | next Q_B | target | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Episode-wide `done` | 2 | 5 | 7 | 1 | 3 | 4.5 | 8.5 | **1.5** |
| `mask_inactive_agents` | 0 | 5 | 5 | 1 | 0 | 4.5 | 5.5 | **0.5** |

B's own error is 0.5. Without the correction, B's network is updated with an error of 1.5, and the difference comes only from A.

The option applies to every `MultiClusterQ` mode and is on by default (`--no-mask-inactive-agents` disables it). If only IQL had it, an advantage over VDN/QMIX could come from the cleaner handling of the end of a workflow rather than from the algorithm.

### Where the information is stored

`done` and `weight` are stored by the **algorithm, in the replay buffer**, not in the environment.

| Level | Role | Code |
|---|---|---|
| Environment | Knows which clusters are active **now** and reports it in `infos[agent]["active"]` | `MultiClusterEnv.step` |
| Episode collection | Computes `dones` and `weights` from `active` | `VDNQMIX._agent_masks` (RL4CC), called by `MultiClusterQ._run_episode` |
| Replay buffer | Stores them with the rest of the transition | `self._buffer.push(...)` |
| Training | Uses them in the loss | VDN/QMIX: `VDNQMIX._train_step` (RL4CC), or `_mixer_double_q_train_step` with Double DQN; other modes: `MultiClusterQ._train_step` |

Training samples random steps from past episodes. The environment keeps only the current value of `active`, overwritten at every step, so it can no longer tell whether a cluster was active in a past step.

The two values are not part of the observation: the networks never receive them as input.

## 4. Evaluation

- **Test set.** `test_sets_SML.pkl` has 300 fixed problems with fixed noise: 100 short (1–9 tasks), 100 medium (10–17) and 100 long (18–25). Training generates workflows of 1–17 tasks, so the long problems are longer than anything seen in training.
- **Split between clusters.** With n clusters, cluster k plays problems k, k + n, k + 2n, and so on. With 4 clusters, one evaluation is exactly one pass over the 300 problems.
- **Policy.** Greedy, without exploration.
- **Metrics.** The main one is the minimum accuracy of a workflow, where a violated workflow counts as 0. The violation rate is reported separately.
- **Reference.** Pyomo re-optimised after every task on the same problems (`solve_with_reopt`). It does not depend on the algorithm, so it is computed once by `analysis/precompute_pyomo_cache.py` and read from `pyomo_cache_SML.pkl`. Without a valid cache it is solved during the evaluation, with the same results.

## 5. Making the comparison fair

- **Same budget in episodes.** MultiClusterQ collects 4 episodes per iteration and PPO 16 by default, so budgets are set in episodes (`--episodes`), not iterations.
- **Same defaults.** Every sharing mode uses `TRAINING_CONFIG`. PPO has its own settings, with the same discount and network size.
- **One seed controls everything.** `--seed` sets the training problems, network initialisation, exploration and minibatch sampling.
- **Spread over seeds.** Bands and tables use the sample standard deviation (n − 1). In the convergence table the clusters of one run are averaged first, because they are not independent samples.
- **Ring averaging uses 8 clusters.** With 4, each cluster averages with 2 of the other 3, which is almost the same as `full`.

## 6. Hyperparameter search

`tune.py` runs one Optuna study for each environment and mode (2 × 9).

1. **Search.** Each trial trains for 9,600 episodes with seed 28 and is evaluated every 1,200. The score is the mean minimum accuracy of the last two evaluations. The first trial is the default configuration. From the fourth evaluation on, only the trials in the best quartile at the same evaluation continue.
2. **Validation.** The best two configurations and the default are retrained with five other seeds (101–105).
3. **Report.** The configuration with the best mean over the five seeds is written to `OUTPUT_TUNE/best_hparams.json`. The default is kept if nothing beats it.

Considerations:

- **The test set is never used to choose hyperparameters.** The search uses a separate validation set, generated with another seed.
- **Wider search for three studies.** For `Delayed_Reward` with QMIX, PPO shared and PPO separate, the first trials stayed at the level of the default. Their space was extended with discounts up to 1, smaller networks, lower learning rates and gradient clipping.
- **Strong pruning.** The search uses `PercentilePruner(25.0)`, which in Optuna keeps the best 25% (the intention was to stop the worst 25%, which would be `75.0`). Configurations that learn slowly at the beginning may have been discarded. The value is left as it was in the completed search; it is `PRUNER_PERCENTILE` in `tune.py`.

The plotting script `analysis/plot_groups.py` expects these final runs, with tuned hyperparameters:

| | Value |
|---|---|
| Seeds | 28–37 (10 seeds) |
| Episodes | 50,000 for MultiClusterQ; 100,000 for PPO |
| Clusters | 4, or 8 for ring averaging |
| Averaging interval, `Combined_Reward` | `full` 10, `ring` 1 |
| Averaging interval, `Delayed_Reward` | `full` 50, `ring` 5 |

## 7. Running the experiments

From the repository root:

```bash
# environment checks
python -m MultiCluster.sanity_check --clusters 4 --episodes 200

# single runs
python -m MultiCluster --sharing none --clusters 4 --episodes 50000
python -m MultiCluster --sharing mixer --mixer qmix --clusters 4 --episodes 50000
python -m MultiCluster --algorithm ppo --critic shared --clusters 4 --episodes 50000

# whole grid: 9 variants x 5 seeds, in parallel
./run_multicluster.sh
CLUSTER_ENV=Delayed_Reward ./run_multicluster.sh average    # only the matching runs

# progress of the running grid
python -m MultiCluster.status --cluster-env Combined_Reward --clusters 4 --iterations 8000

# hyperparameter search, on validation_sets_SML.pkl
SEARCH_UNTIL="YYYY-MM-DD HH:MM" VALIDATE_UNTIL="YYYY-MM-DD HH:MM" ./run_tune.sh

# grid with the tuned hyperparameters
HPARAMS=OUTPUT_TUNE/best_hparams.json ./run_multicluster.sh

# figures and convergence table
python -m MultiCluster.analysis --cluster-env Combined_Reward --clusters 4
python -m MultiCluster.analysis --cluster-env Combined_Reward --tag tuned --clusters 4 8

# checkpoint selection of one finished run
python -m MultiCluster.evaluate_checkpoints OUTPUT/MultiCluster/Combined_Reward/<run name>
```

Runs are saved in `OUTPUT/MultiCluster/<cluster_env>/<run name>/`. The name is `<mode>_n<clusters>_seed<seed>`, with these suffixes after the mode:

| Suffix | Meaning |
|---|---|
| `-buf400k` | Replay buffer size set with `--replay-capacity` |
| `-ddqn` | `--double-q` |
| `-nocdone` | `--no-mask-inactive-agents` |
| `-tuned` | Hyperparameters from `--hparams` or `--best-hparams` |

**CPU or GPU.** The grid runs on the CPU by default, one core per run. The networks are small: with 4 clusters on an A40, a single MultiClusterQ run is about 20% faster on the GPU, but 21 runs sharing it are about twice as slow as on the CPU. PPO is slower on the GPU even alone.

## 8. What changed over time, and why

| Date | Commit | Change | Reason |
|---|---|---|---|
| 2026-11-14 | `4006f10` | Multi-cluster environment and `MultiClusterQ` | One implementation for every sharing mode, so that only the shared element differs |
| 2026-11-14 | `db158a5` | `average` starts every network from the same weights | Averaging networks initialised independently destroyed what each had learned |
| 2026-11-14 | `e27a0dc` | Evaluations no longer copied into every training result | Several GB per run were being written |
| 2026-11-25 | `125f1d9` | `MultiClusterPPO` | Test sharing on a policy-gradient method, through the critic |
| 2026-11-25 | `125f1d9` | Double DQN, per-cluster `done` and buffer size as options | Diagnose the `params` mode |
| 2026-11-25 | `125f1d9` | `--seed` also controls initialisation, exploration and sampling | Before, it controlled only the environment data |
| 2026-12-01 | `448e7be` | `total_tasks` added to the observation (155 → 156 values) | The previous state was incomplete |
| 2026-12-01 | `448e7be` | Double DQN and per-cluster `done` extended to VDN/QMIX; per-cluster `done` on by default | Same handling of finished clusters in every mode |
| 2026-12-01 | `448e7be` | Sample standard deviation, computed over seeds | The seeds are a sample, and clusters of one run are not independent |
| 2026-12-09 | `ad6d728` | Optuna search and separate validation set | Compare each mode with suitable hyperparameters, without using the test set |
| 2026-12-09 | `ad6d728` | Budgets in episodes, 5 seeds by default, 8 clusters for the ring | Same data for every algorithm, more reliable spread, a ring different from `full` |
| 2026-12-09 | `ad6d728` | Cache of the Pyomo reference; 2 CPUs per Ray instance | Faster evaluations; Ray was starting one idle process per core for every run |
| 2026-12-22 | - | `cluster_done` replaced by `mask_inactive_agents` of RL4CC, extended to the modes without a mixer | One option and one implementation of the masks; same results |

**Do not mix runs made before and after `448e7be`.** The observation size and the default `done` handling are different, so old checkpoints do not fit the new networks. The run name does not show it: a default VDN run is called `vdn_n4_seed28` in both cases.

## 9. Known limits

- **The hyperparameter search pruned more than intended** (section 6).
- **Q-learning runs are not exactly repeatable.** `ray.init()` runs after the seeding and draws a variable number of values from Python's `random`, which `MultiClusterQ` uses for exploration and replay sampling. Two runs with the same `--seed` can therefore give different results.
- **Seed 28 is used twice.** It is the search seed and also one of the final seeds. The final choice of hyperparameters uses seeds 101–105.
- **Ring averaging is not directly comparable.** It runs with 8 clusters instead of 4, and each evaluation covers 296 of the 300 test problems.
- **Results are not versioned.** `OUTPUT/` and `OUTPUT_TUNE/` are ignored by git, so this document describes the method, not the results. The final runs and the search are on the server where they were trained: copy these two directories into the repository root before using the analysis scripts.
