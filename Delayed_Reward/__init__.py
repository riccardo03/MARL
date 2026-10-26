
from . import Env

from ray.tune.registry import register_env

register_env("AgentSelectionEnv", lambda config: Env.AgentSelectionEnv(config))
