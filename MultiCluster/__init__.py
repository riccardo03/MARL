"""
Multi-cluster extension: n independent AgentSelectionEnv clusters that share
knowledge only during learning (MultiClusterQ, see algorithms.py, and
MultiClusterPPO with a shared critic, see ppo.py).
"""
from ray.tune.registry import register_env

from . import algorithms  # noqa: F401  (registers "MultiClusterQ")
from . import ppo  # noqa: F401  (registers "MultiClusterPPO")
from .env import MultiClusterEnv

register_env("MultiClusterEnv", lambda config: MultiClusterEnv(config))
