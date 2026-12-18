"""
Callbacks of the RL4CC federated / gossip runs: the MultiCluster metrics,
plus pruning of the files the RL4CC experiments write at every round.

FederatedTrainingExperiment and GossipTrainingExperiment write, at the end of
every round, the local and the aggregated weights of all clusters as JSON
(federation_folder/round_<k>/weights.json and agg_weights.json, ~4.5 MB per
cluster) and a checkpoint (~0.6 MB per cluster). With rounds of 10 iterations
a 20k-episode run has 500 rounds: 10-20 GB per run. Only the aggregated
weights of the last round are read back (at the start of the next round).

After every training iteration (that is, after the weights of the previous
round have been loaded) this callback deletes:
  - weights.json and agg_weights.json of every round except the last one and
    those every ``rl4cc_keep_rounds_every`` rounds;
  - the checkpoints except the first, the last one and those every
    ``rl4cc_keep_checkpoints_every`` iterations (the checkpoint interval of
    the run).
who_receives_from_whom.json (gossip) is always kept. Both settings are read
from the environment configuration (written by `python -m MultiClusterRL4CC`,
ignored by the environment); 0 disables the pruning. Training is not
affected.
"""
import glob
import os
import re
import shutil

from MultiCluster.callbacks import MultiClusterCallbacks

ROUND_PATTERN = re.compile(r"^round_(\d+)$")
WEIGHT_FILES = ("weights.json", "agg_weights.json")


def _numbered(folder: str, pattern) -> dict:
    """{number: path} of the sub-folders of `folder` whose name matches."""
    found = {}
    for path in glob.glob(os.path.join(folder, "*")):
        match = pattern.match(os.path.basename(path))
        if match and os.path.isdir(path):
            found[int(match[1])] = path
    return found


class MultiClusterRL4CCCallbacks(MultiClusterCallbacks):

    def on_train_result(self, *, algorithm, result: dict, **kwargs):
        super().on_train_result(algorithm=algorithm, result=result, **kwargs)
        env_config = algorithm.config.env_config
        self._prune_rounds(
            algorithm.logdir, int(env_config.get("rl4cc_keep_rounds_every", 0))
        )
        self._prune_checkpoints(
            algorithm.logdir,
            int(env_config.get("rl4cc_keep_checkpoints_every", 0)),
        )

    @staticmethod
    def _prune_rounds(logdir: str, keep_every: int):
        if keep_every <= 0:
            return
        rounds = _numbered(
            os.path.join(logdir, "federation_folder"), ROUND_PATTERN
        )
        if not rounds:
            return
        last = max(rounds)
        for k, path in rounds.items():
            if k == last or k % keep_every == 0:
                continue
            for name in WEIGHT_FILES:
                file = os.path.join(path, name)
                if os.path.exists(file):
                    os.remove(file)

    @staticmethod
    def _prune_checkpoints(logdir: str, keep_every: int):
        if keep_every <= 0:
            return
        checkpoints = _numbered(
            os.path.join(logdir, "checkpoints"), re.compile(r"^(\d+)$")
        )
        if not checkpoints:
            return
        last = max(checkpoints)
        for it, path in checkpoints.items():
            if it in (1, last) or it % keep_every == 0:
                continue
            shutil.rmtree(path, ignore_errors=True)
