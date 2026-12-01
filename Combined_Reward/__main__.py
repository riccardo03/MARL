

from RL4CC.experiments.train_with_plots import TrainingExperimentWithPlots
from .stampa import analisys
from .stampa import acc_violation_evolution
from .generator import Generator
from . import config
import RL4CC.models
import os
# Overridable from the environment (e.g. Colab): NUM_GPUS, NUM_ROLLOUT_WORKERS, MAX_ITERATIONS.
NUM_GPUS = int(os.environ.get("NUM_GPUS", 0))
NUM_ROLLOUT_WORKERS = int(os.environ.get("NUM_ROLLOUT_WORKERS", 4))
BASE_SEED = int(os.environ.get("RUN_SEED", 28))
LSE_TAU = float(os.environ.get("LSE_TAU", 1.5))
LSE_KAPPA = float(os.environ.get("LSE_KAPPA", 10))
NOISE = float(os.environ.get("NOISE", 0.10))
print(f"[CONFIG] seed={BASE_SEED} tau={LSE_TAU} kappa={LSE_KAPPA} noise={NOISE}", flush=True)


###### PPO  #####
ray_config = {
  "resources": {
    "num_gpus_master": NUM_GPUS,
    "num_cpus_master": 1,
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
    "duration_per_worker": 2800 // NUM_ROLLOUT_WORKERS,
    "duration_unit": "timesteps",
    "sample_timeout_s": 600
  },
  "training": {
    "gamma": 0.975,
    "grad_clip": None,
    "grad_clip_by": "global_norm",
    "lr": 1.21e-5,
    "lr_schedule": [[0, 1.21e-5], [2800000, 5e-6]],
    "_enable_learner_api": False,
    "model": {
      "custom_model": "custom_torch_model",
      "custom_model_config": {
        "seed": BASE_SEED,
        "fun_layers": ["ReLU","ReLU","ReLU","ReLU"],
        "dropout": True,
        "dropout_list": [0.2, 0.1, 0.05, 0.0],
        "n_features": [1024, 512, 256, 128]
      },
      "vf_share_layers": False,
      "_disable_preprocessor_api": False
    },
    "use_critic": True,
    "use_gae": True, # A is TD(lambda)error
    "lambda_": 0.57, # as montecarlo
    "use_kl_loss": True,
    "kl_coeff": 0.2, ### penalize in the loss a big update wrt the policy
    "kl_target": 0.01,
    "shuffle_sequences": True,
    "vf_loss_coeff": 1.0,
    "entropy_coeff": 0.001,
    "entropy_coeff_schedule": [[0, 0.001], [2800000, 0.01]],
    "clip_param": 0.2, ## epsilon for
    "vf_clip_param": 10.0,
    "batch_size": 256,
    "num_train_batches": 30
  },
  "evaluation": {

    "evaluation_duration_per_worker": 300,
    "evaluation_duration_unit": "episodes",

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
  "callbacks": "Combined_Reward.callbacks.CustomMetricsCallbacks"
}

data_gen = Generator(
    seed=BASE_SEED
)
data = data_gen.generate_data()

env_config = {  "env_name": "AgentSelectionEnv",
                "data":data,
                "alpha_reward":0.2,
                "beta_reward":0.4,
                "gamma":0.4,
                "delta":0.5,
                "eta":0.5,
                "noise_factor": NOISE,
                "alpha": LSE_KAPPA,
                "tau": LSE_TAU,
                "use_pyomo_in_state": False,
                "pyomo_margin": NOISE,
                "test_set_path": os.path.abspath("test_sets_SML.pkl"),
                "max_tasks_obs": 25,
                "seed":BASE_SEED,
          } 

exp_config = {
  "algorithm": "PPO",
  "env_config":env_config,
  "ray_config": ray_config,
  "logdir": os.path.join("OUTPUT", __package__),
  "evaluation_interval": 1000, # -> after how many iteration the evaluation is performed
  "checkpoint_interval": 500, #-> after how many iterations an algorithm checkpoint should be saved
  "evaluation_config":{
    "explore":False
  },
  "stopping_criteria": {
    "max_iterations": int(os.environ.get("MAX_ITERATIONS", 1000))
  }
}


exp = TrainingExperimentWithPlots(exp_config = exp_config)
exp.run()
analisys()
acc_violation_evolution()
