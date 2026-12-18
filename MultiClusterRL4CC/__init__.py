"""
Federated and gossip training of the multi-cluster problem with the
experiment classes of RL4CC (FederatedTrainingExperiment,
GossipTrainingExperiment), used unchanged, to compare them with the weight
averaging of MultiClusterQ (``--sharing average``). See README.md.
"""
import MultiCluster  # noqa: F401  (registers MultiClusterEnv, MultiClusterQ)

from . import algorithm  # noqa: F401  (registers "MultiClusterQRL4CC")
