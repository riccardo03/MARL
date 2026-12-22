# MultiClusterRL4CC

Federated and gossip training of the multi-cluster problem with the experiment classes of RL4CC, `FederatedTrainingExperiment` and `GossipTrainingExperiment`, used **unchanged** and with their default settings. The question: **do they give the same results as the weight averaging of `MultiClusterQ` (`--sharing average`)?**

Nothing in RL4CC or in `MultiCluster/` is modified: this folder and `run_rl4cc.sh` only add files, and import what they reuse (environment, training configuration, callbacks, hyperparameter loading).

Contents:

1. [What is compared](#1-what-is-compared)
2. [Why a new algorithm class](#2-why-a-new-algorithm-class)
3. [Pilot: same weights](#3-pilot-same-weights)
4. [Differences that remain](#4-differences-that-remain)
5. [Equivalence test](#5-equivalence-test)
6. [Hyperparameters](#6-hyperparameters)
7. [Disk and time](#7-disk-and-time)
8. [How to run](#8-how-to-run)

| File | Content |
|---|---|
| `algorithm.py` | `MultiClusterQRL4CC`: MultiClusterQ with `sharing="none"`, a common initialisation and a `set_weights` that reaches the networks |
| `__main__.py` | Entry point: `--protocol federated` or `gossip` |
| `callbacks.py` | MultiCluster metrics, plus pruning of the files RL4CC writes every round |
| `pilot.py` | Short deterministic checks, before the grid |
| `compare.py` | Equivalence test and curves |
| `../run_rl4cc.sh` | Grid: both environments, RL4CC and MultiClusterQ runs, 10 seeds |

## 1. What is compared

| Pair | RL4CC run | Reference | Clusters | Same protocol? |
|---|---|---|---|---|
| federated | `FederatedTrainingExperiment` | `--sharing average --average-topology full` | 4 | Yes: every cluster receives the mean of all |
| gossip | `GossipTrainingExperiment` | `--sharing average --average-topology ring` | 8 | No, see below |
| gossip-average | `GossipTrainingExperiment`, `--n-models-to-share 2 --merge-strategy average` | `--sharing average --average-topology ring` | 8 | No: same weights (1/3), but random neighbours |
| gossip-ring | `GossipTrainingExperiment`, `--neighborhood ring --n-models-to-share 2` | `--sharing average --average-topology ring` | 8 | No: same neighbours, but their mean (1/2 each) replaces the cluster's own model |
| gossip-ring-average | `GossipTrainingExperiment`, `--neighborhood ring --n-models-to-share 2 --merge-strategy average` | `--sharing average --average-topology ring` | 8 | Yes: each cluster averages itself and clusters k-1, k+1, weights 1/3 |

A RL4CC round lasts `--average-interval` training iterations (default 10), the interval between two averages of MultiClusterQ: 20,000 episodes = 5,000 iterations = 500 rounds.

**Gossip is RL4CC's native protocol, with its defaults.** The neighbourhood is fully connected (the example of the RL4CC documentation) and `n_models_to_share` keeps its default, 1: at the end of every round each cluster **replaces** its model with the model of one neighbour drawn at random, its own model is not part of the mean, and a model no one draws is lost. The ring of MultiClusterQ averages each cluster with itself and its two neighbours, with weights 1/3, deterministically. The gossip pair therefore compares two protocols, not two implementations of one protocol: equal results are not expected, the test says how far apart they are. The only setting that is not RL4CC's default is the seed of the neighbour draws (`exp_seed`), set to `--seed`: with the default (4850) every seed would draw the same sequence of neighbours.

`--merge-strategy average` (gossip only) includes the cluster's own model in the mean: with `--n-models-to-share 2` each cluster takes the mean of itself and two random neighbours, with weights 1/3 as in the ring, but with neighbours redrawn at every round. The default is RL4CC's, `overwrite`. The run name gets the suffix `-avg` (e.g. `rl4cc-gossip10-m2-avg_n8_seed28`). It needs a version of RL4CC with `merge_strategy`; with an older one, which would ignore the setting, the run stops with an error. The grid includes this variant with two neighbours, and `compare.py` compares it with the ring as a third pair (`gossip-average`).

`--neighborhood ring` (gossip only) replaces the fully connected neighbourhood with the ring of MultiClusterQ: the neighbours of cluster k are clusters k-1 and k+1 (modulo the number of clusters; only one with 2 clusters). It is a setting of the `neighborhood` that RL4CC reads from the environment configuration, not a change to RL4CC. With `--n-models-to-share 2` both neighbours are always drawn (a cluster has exactly two), so the merge is deterministic: with `overwrite` each cluster takes the mean of clusters k-1 and k+1 (weights 1/2, its own model discarded); with `--merge-strategy average` it takes the mean of itself and clusters k-1, k+1 with weights 1/3: the averaging of `--average-topology ring`, so the `gossip-ring-average` pair compares two implementations of one protocol, as the federated pair does. The run name gets the suffix `-ring` after the interval (e.g. `rl4cc-gossip10-ring-m2_n8_seed28`, `rl4cc-gossip10-ring-m2-avg_n8_seed28`); the default stays `full`, so the names of the earlier runs do not change. The grid runs both on the ring with two neighbours, and `compare.py` compares them with the ring (`gossip-ring`, `gossip-ring-average`). With the RL4CC default `n_models_to_share` 1 (not in the grid) each cluster would take the model of one of its two neighbours, drawn at random.

## 2. Why a new algorithm class

The RL4CC experiments aggregate from outside the algorithm: `algo.get_weights()` at the end of a round, `algo.set_weights()` at the start of the next. In MultiClusterQ (as in VDN/QMIX of RL4CC) the networks that act and learn are `self.q_nets`; the RLlib policies only hold a copy, overwritten from `q_nets` at the end of every iteration. With MultiClusterQ unchanged the aggregated weights reach only the copy and are overwritten after one iteration: the run would be independent Q-learning, without any error.

`MultiClusterQRL4CC` (`algorithm.py`) extends MultiClusterQ with:

- `sharing="none"`: each cluster trains its own network on its own transitions; the experiment does the sharing;
- `set_weights` that also loads the weights into `q_nets`;
- the common initialisation of `--sharing average` (same random draws, then every network copies the first): averaging independently initialised networks destroys what each has learned (commit `db158a5`).

As with `--sharing average`, the aggregation leaves the target networks and the optimizer state as they are.

## 3. Pilot: same weights

`python -m MultiClusterRL4CC.pilot federated --control` trains the same seed and configuration twice, with MultiClusterQ `average-full` and with `FederatedTrainingExperiment`, and compares the weights after the last average.

| Run (4 clusters, 5 rounds of 5 iterations, seed 28) | max \|reference − RL4CC\| |
|---|---|
| `MultiClusterQRL4CC` | **0** (identical) |
| `MultiClusterQ` with `sharing="none"` (control) | 0.21 |
| `MultiClusterQRL4CC`, evaluation RNG not isolated | 0.04 |

The first row is the evidence that the federated experiment of RL4CC and `--sharing average --average-topology full` are the same algorithm. The control shows that `MultiClusterQRL4CC` is needed.

The last row: an evaluation draws from Python's global `random`, which MultiClusterQ also uses for exploration and minibatch sampling, and RL4CC evaluates at the end of every round (section 4). From the second round on, the two runs follow different random streams. The pilot restores `random` after every evaluation, in both runs, to compare the algorithms; the grid is never patched (`--no-isolate-eval-rng` reproduces the last row). After one round the weights are identical with or without the patch.

`python -m MultiClusterRL4CC.pilot gossip --clusters 8` checks, for every round and cluster, that the aggregated weights are the mean of the sampled neighbours (who_receives_from_whom.json) and that they are neighbours. With `--n-models-to-share 2 --merge-strategy average` it checks that the cluster itself is in the mean; adding `--neighborhood ring`, it also checks that every cluster averages exactly itself and clusters k-1, k+1, the group of MultiClusterQ `--average-topology ring`.

## 4. Differences that remain

They come from the RL4CC experiment loop and cannot be removed without changing RL4CC:

- **Evaluation before the aggregation.** RL4CC evaluates inside a round, on the local weights of the iteration; MultiClusterQ evaluates after the average of the same iteration. The `eval` endpoint of the test is affected, the `train` endpoint is not.
- **An evaluation at the end of every round.** `local_training_loop` evaluates at the end of a round unless the round ends on an evaluation iteration: one evaluation every 10 iterations instead of every 500. Besides the time (section 7), the evaluations change the random stream of training (section 3): same seed, different trajectories after the first round. Statistically this is one more random draw; it is why the pairs of one seed are not identical.
- **The last aggregation is not used.** The weights aggregated at the end of the last round are saved but never loaded: the final model of a RL4CC run is the local one.
- **evaluations.json has one entry per round** (about 0.4 MB each, ~200 MB per run). `compare.py` uses only the evaluations both runs have.

## 5. Equivalence test

`compare.py` computes one value per run for two endpoints:

- **eval**: evaluation min-accuracy on the test set, mean of the last two evaluations both runs have (18k and 20k episodes): the objective of `MultiCluster/tune.py`;
- **train**: training min-accuracy, mean over the last 10% of the iterations; it does not depend on when the evaluation happens.

On the difference RL4CC − reference, paired by seed, it runs a **TOST** (two one-sided t-tests): RL4CC and reference are equivalent at level 0.05 if the 90% confidence interval of the difference lies inside ±margin. A t-test that finds no difference would not show that the results are the same: with few seeds it finds nothing even when there is a difference. The plain t-test is reported as well, and the Welch (unpaired) TOST as a check, because after the first round the runs of one seed are no longer coupled.

**Margin: ±0.02 min-accuracy (2 percentage points)**, fixed before the runs. It is a difference that does not change any conclusion drawn on the sharing modes, and it is of the order of the seed-to-seed spread of one mode. `--margin` changes it; the report also gives the smallest margin the data would establish equivalence for, so that a reader can judge with another one.

**10 seeds instead of 5.** An equivalence test needs more seeds than a difference test: with 5 seeds and a seed-to-seed standard deviation of 0.02, the 90% interval of a paired difference is about ±0.03 even when the two are identical, wider than the margin. If the verdict is "inconclusive", the interval is wider than the margin: more seeds, not another margin.

## 6. Hyperparameters

No tuning for these runs.

- **Federated**: to show that two implementations are the same, they must run with the same configuration; a separate tuning would compare two tunings, not two implementations. Both runs use the defaults of `MultiCluster/config.py`, or with `HPARAMS=...` the tuned `average-full` entry (interval included).
- **Gossip**: it uses the defaults, or the tuned `average-ring` entry. It is a different protocol, so the hyperparameters of the ring may not be its best ones: if native gossip is clearly worse than the ring and one wants to know whether the protocol or the hyperparameters are the cause, a dedicated search is the next step (a new script that reuses the functions of `MultiCluster/tune.py`, with `n_models_to_share` in the search space). Not before: it costs one Optuna campaign per environment.

## 7. Disk and time

Measured locally (Combined_Reward, seed 28):

| | 4 clusters (federated) | 8 clusters (gossip) |
|---|---|---|
| Weights of one round (weights.json + agg_weights.json) | 18 MB | 36 MB |
| Checkpoint (RL4CC saves one every round) | 2.5 MB | 4.9 MB |
| Per run, 500 rounds, without pruning | ~10 GB | ~20 GB |

`MultiClusterRL4CCCallbacks` deletes, after every iteration, the weights of the rounds already loaded and the checkpoints, except the last ones and those every `--checkpoint-every-episodes` (as for the MultiClusterQ runs). Training is not affected; `--no-prune` keeps everything.

Time: the evaluation at the end of every round makes a RL4CC run about twice as slow as the MultiClusterQ run with the same budget (0.59 vs 0.30 s per iteration in a short local run with 4 clusters, one full pass over the test set per evaluation).

## 8. How to run

From the repository root:

```bash
# pilot (a few minutes each)
python -m MultiClusterRL4CC.pilot federated --control
python -m MultiClusterRL4CC.pilot gossip --clusters 8
python -m MultiClusterRL4CC.pilot gossip --clusters 8 --neighborhood ring \
    --n-models-to-share 2 --merge-strategy average

# grid: 2 environments x 10 seeds x {rl4cc-fed, average-full, rl4cc-gossip, rl4cc-gossip-m2-avg,
#       rl4cc-gossip-ring, rl4cc-gossip-ring-m2-avg, average-ring}
./run_rl4cc.sh
HPARAMS=OUTPUT_TUNE/best_hparams.json ./run_rl4cc.sh     # tuned
SEEDS="28 29" CLUSTER_ENVS=Delayed_Reward ./run_rl4cc.sh rl4cc-fed

# one run
python -m MultiClusterRL4CC --protocol gossip --clusters 8 --seed 28
python -m MultiClusterRL4CC --protocol gossip --clusters 8 --seed 28 \
    --n-models-to-share 2 --merge-strategy average
python -m MultiClusterRL4CC --protocol gossip --clusters 8 --seed 28 \
    --neighborhood ring --n-models-to-share 2 --merge-strategy average

# equivalence test and curves -> OUTPUT_RL4CC/MultiClusterRL4CC/comparison[_tuned]/
python -m MultiClusterRL4CC.compare
python -m MultiClusterRL4CC.compare --tag tuned
```

The grid writes to `OUTPUT_RL4CC/`, separate from `OUTPUT/`: the reference MultiClusterQ runs are retrained with the 20k-episode budget, the seeds and the hyperparameters of the RL4CC runs.
