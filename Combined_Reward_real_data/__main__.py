import os
from RL4CC.experiments.train import TrainingExperiment
from RL4CC.experiments.train_with_plots import TrainingExperimentWithPlots
from RL4CC.experiments.tune import TuningExperiment

from .generator import Generator
from .training_analisys import analisys
from .training_analisys import acc_violation_evolution
from . import config
import RL4CC.models
import os
# Overridable from the environment (e.g. Colab): NUM_GPUS, NUM_ROLLOUT_WORKERS, MAX_ITERATIONS.
NUM_GPUS = int(os.environ.get("NUM_GPUS", 0))
NUM_ROLLOUT_WORKERS = int(os.environ.get("NUM_ROLLOUT_WORKERS", 4))
###### PPO  #####
data_gen = Generator()
data = data_gen.generate_combinations()


env_config_train = {
    "env_name": "AgentSelectionEnv",
    "data": data,
    "lam":2.5,
     "k":15.0,
     # Combined per-step reward parameters
     "alpha_reward": 0.2,
     "beta_reward": 0.4,
     "gamma_reward": 0.4,
     "delta": 0.5,
     "eta": 0.5,
     # Keep runtime noise disabled when the generator already augments profiles
     "percentage": 0.0,
    "min_time": 1,  # Durata minima (1 task)
    "max_time": config.TASKS,  # Durata massima (17 task)
    "time_step": 1,
    "is_eval": False
}


ray_config = {
  "resources": {
    "num_gpus_master": NUM_GPUS,
    "num_cpus_master": 4,
    "num_cpus_per_worker": 1,
    "num_gpus_per_worker": 0,
    "num_learner_workers": 0,
    "num_gpus_per_learner_worker": 0,
    "num_cpus_per_learner_worker": 1,
    "_fake_gpus": False,
    "local_gpu_idx": 0,
    "custom_resources_per_worker": {},
    "placement_strategy": "PACK"
  },
  "framework": "torch",
  "rollouts": {
    "env_runner_cls": None,
    "num_envs_per_worker": 1,
    "create_env_on_local_worker": False,
    "sample_async": False,
    "enable_connectors": True,
    "update_worker_filter_stats": True,
    "use_worker_filter_stats": True,
    "remote_worker_envs": False,
    "remote_env_batch_wait_ms": 0,
    "validate_workers_after_construction": True,
    "preprocessor_pref": "deepmind",
    "observation_filter": "NoFilter",
    "compress_observations": False,
    "enable_tf1_exec_eagerly": False,
    "sampler_perf_stats_ema_coef":None,
    "num_rollout_workers": NUM_ROLLOUT_WORKERS,
    "duration_per_worker": 2000 // NUM_ROLLOUT_WORKERS,
    "sample_timeout_s": 600
  },
  "training": {
    "gamma": 0.99,
    "grad_clip": None,
    "grad_clip_by": "global_norm",
    "lr": 1.21e-5,
    "lr_schedule":[[0,1.21e-5],
          [1120000,5e-6],
          ],
    "_enable_learner_api": False,
    "model": {
      "custom_model": "custom_torch_model",
      "custom_model_config": {
        "seed":123,
        "fun_layers":["ReLU","ReLU"],
        "dropout":False,
        "dropout_list": [ 0.05, 0.0],
        "n_features": [128, 64]
      },
      "vf_share_layers": False,
      "_disable_preprocessor_api": False
    },
    "use_critic": True,
    "use_gae": True,
    "lambda_": 0.57,
    "use_kl_loss": False,
    "kl_coeff": 0.2,
    "kl_target": 0.01,
    "shuffle_sequences": True,
    "vf_loss_coeff": 1.0,
    "entropy_coeff": 0.001,
    "entropy_coeff_schedule": [
      [0, 0.001],
      [1120000, 0.01],
      ],
    "clip_param": 0.2,
    "vf_clip_param": 10.0,
    "batch_size": 256,
    "num_trained_batches": 30
  },
  "evaluation": {
    "evaluation_duration_per_worker": 4,
    "evaluation_duration_unit": "episodes",
    "evaluation_num_workers": 1,

    # Very important: force RLlib to reset evaluation envs
    # at the beginning of each evaluation iteration.
    "evaluation_force_reset_envs_before_iteration": True,
    "evaluation_config": {
      "explore": False
    }
    
  },

  "exploration": {
    "explore": True
  },
  "rl_module": {
    "_enable_rl_module_api": False,
  },
"reporting": {
  "keep_per_episode_custom_metrics": True
},
  "callbacks": "Combined_Reward_real_data.callbacks.CustomMetricsCallbacks"
}


exp_config = {
  "algorithm": "PPO",
  "env_config":env_config_train,
  "ray_config": ray_config,
  "logdir": os.path.join("OUTPUT", __package__),
  "evaluation_interval": 200, # -> after how many iteration the evaluation is performed
  "checkpoint_interval": 500, #-> after how many iterations an algorithm checkpoint should be saved
  "stopping_criteria": {
    "max_iterations": int(os.environ.get("MAX_ITERATIONS", 2000))
  },
}

use_action_branching=False
# RL4CC.models.import_model(use_action_branching)  # removed in the pinned RL4CC: models are registered on import
exp = TrainingExperiment(exp_config = exp_config)
results = exp.run()
analisys()
acc_violation_evolution()

# Reward with new penalty and new parameters (lam 2.5 k 15.0)


