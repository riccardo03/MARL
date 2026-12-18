"""
MultiClusterQ for the federated and gossip experiments of RL4CC.

`FederatedTrainingExperiment` and `GossipTrainingExperiment` aggregate the
weights from outside the algorithm: `algo.get_weights()` at the end of a
round, `algo.set_weights()` at the start of the next one. In MultiClusterQ
(as in the VDN/QMIX implementation of RL4CC it extends) the networks that
act and learn are `self.q_nets`; the RLlib policies only hold a copy,
overwritten from `q_nets` at the end of every training iteration. With
MultiClusterQ unchanged, the aggregated weights would reach only the policies
and be overwritten after one iteration: the run would be independent
Q-learning.

`MultiClusterQRL4CC` is MultiClusterQ with ``sharing="none"`` (each cluster
trains its own network on its own transitions; the experiment class does the
sharing) and two changes:

  - `set_weights` also loads the weights into `q_nets`, so that the
    aggregated weights are the ones that act and learn;
  - every network starts from the same weights, as with
    ``sharing="average"``: weight averaging assumes a common initialisation.

Like ``sharing="average"``, the target networks and the optimizer state are
left as they are by the aggregation.

Importing this module registers the algorithm name "MultiClusterQRL4CC" in
RLlib and RL4CC.
"""
import copy

import numpy as np
from ray.rllib.algorithms.registry import ALGORITHMS, ALGORITHMS_CLASS_TO_NAME
from ray.rllib.utils.framework import try_import_torch
from RL4CC.algorithms.generators.vdn_qmix_config_generator import (
    _VDNQMIXConfigGeneratorBase,
)
from RL4CC.algorithms.generators_factory import ACGfactory
from RL4CC.log_and_report.rl4cc_logger import Logger

from MultiCluster.algorithms import MultiClusterQ, MultiClusterQConfig

torch, nn = try_import_torch()

ALGORITHM_NAME = "MultiClusterQRL4CC"


class MultiClusterQRL4CCConfig(MultiClusterQConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or MultiClusterQRL4CC)
        self.sharing = "none"

    def validate(self):
        super().validate()
        if self.sharing != "none":
            raise ValueError(
                f"{ALGORITHM_NAME} shares weights only through the RL4CC "
                f"experiment: sharing must be 'none', not '{self.sharing}'"
            )


class MultiClusterQRL4CC(MultiClusterQ):

    @classmethod
    def get_default_config(cls):
        return MultiClusterQRL4CCConfig()

    def _init_value_decomp_modules(self):
        if self._vdn_initialized:
            return
        super()._init_value_decomp_modules()
        # Same initialisation as MultiClusterQ with sharing="average" (same
        # random draws, then every network copies the first one), so that
        # with the same seed both start from the same weights.
        for net in self.q_nets[1:]:
            net.load_state_dict(self.q_nets[0].state_dict())
        self.target_q_nets = copy.deepcopy(self.q_nets)
        self._sync_weights_to_policies()

    def set_weights(self, weights: dict):
        """Weights of the policies and of the networks that act and learn."""
        super().set_weights(weights)
        # Policy ids are the agent ids (RL4CC PoliciesGenerator).
        with torch.no_grad():
            for net, agent in zip(self.q_nets, self._agents):
                if agent not in weights:
                    continue
                state = net.state_dict()
                net.load_state_dict({
                    key: torch.as_tensor(
                        np.asarray(value), dtype=state[key].dtype,
                        device=self._device,
                    )
                    for key, value in weights[agent].items()
                })


class MultiClusterQRL4CCConfigGenerator(_VDNQMIXConfigGeneratorBase):
    """RL4CC config generator for the algorithm name ``MultiClusterQRL4CC``."""

    default_mixer = "vdn"

    def __init__(
        self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")
    ):
        super().__init__(logger)
        self.algo = ALGORITHM_NAME
        self.generate_default_config()
        self.save_algo_methods_dict()


def _import_multi_cluster_q_rl4cc():
    return MultiClusterQRL4CC, MultiClusterQRL4CC.get_default_config()


# Same registration pattern as MultiClusterQ.
ALGORITHMS[ALGORITHM_NAME] = _import_multi_cluster_q_rl4cc
ALGORITHMS_CLASS_TO_NAME[ALGORITHM_NAME] = ALGORITHM_NAME
ACGfactory.register(ALGORITHM_NAME, MultiClusterQRL4CCConfigGenerator)
