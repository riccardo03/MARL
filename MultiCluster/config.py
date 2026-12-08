"""Shared configuration of the multi-cluster experiments."""
import os

TEST_SET_PATH = os.path.abspath("test_sets_SML.pkl")
TEST_SET_SIZE = 300
# Hyperparameter search only (MultiCluster/tune.py): same sizes as the test
# set, other problems (analysis/make_test_sets.py --seed 7), so that the
# test set is never used to choose the hyperparameters.
VALIDATION_SET_PATH = os.path.abspath("validation_sets_SML.pkl")
# Pyomo references of the test problems (analysis/precompute_pyomo_cache.py);
# problems missing from it are solved at evaluation time.
PYOMO_CACHE_PATH = os.path.abspath("pyomo_cache_SML.pkl")

# Cluster (AgentSelectionEnv) parameters: same values as Combined_Reward and
# Delayed_Reward (the reward weights are ignored by Delayed_Reward).
NOISE = 0.10
CLUSTER_ENV_CONFIG = {
    "alpha_reward": 0.2,
    "beta_reward": 0.4,
    "gamma": 0.4,
    "delta": 0.5,
    "eta": 0.5,
    "noise_factor": NOISE,
    "alpha": 10,  # LSE kappa
    "tau": 1.5,
    "use_pyomo_in_state": False,
    # Only the re-optimised Pyomo reference is computed at evaluation time
    # (no margin variant), to keep evaluations fast.
    "pyomo_margin": 0.0,
    "test_set_path": TEST_SET_PATH,
    "pyomo_cache_path": PYOMO_CACHE_PATH,
    "max_tasks_obs": 25,
}

# Shared by every sharing mode, so that the comparison is fair.
TRAINING_CONFIG = {
    "lr": 5e-4,
    "gamma": 0.975,  # same discount as the PPO experiments
    "batch_size": 64,
    "replay_buffer_capacity": 100_000,
    "episodes_per_iter": 4,
    "gradient_steps_per_iter": 30,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_iters": 1000,
    "target_network_update_freq": 50,  # in training iterations
    "grad_clip": 10.0,
    "mixing_embed_dim": 32,  # QMIX only
    "model": {
        "fcnet_hiddens": [256, 128],
        "fcnet_activation": "relu",
    },
}

# MultiClusterPPO: shared by both critic modes. Same discount and networks as
# MultiClusterQ; 16 episodes per iteration (4x MultiClusterQ) so that every
# actor gets a few hundred on-policy steps per update.
PPO_TRAINING_CONFIG = {
    "lr": 3e-4,  # actors
    "critic_lr": 1e-3,
    "gamma": 0.975,
    "lambda_": 0.95,
    "clip_param": 0.2,
    "entropy_coeff": 0.01,
    "grad_clip": 0.5,
    "episodes_per_iter": 16,
    "batch_size": 64,  # minibatch per cluster (x n_clusters for the shared critic)
    "num_train_batches": 10,  # epochs over each iteration's data
    "model": TRAINING_CONFIG["model"],
}
