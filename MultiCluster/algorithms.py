"""
Q-learning for independent clusters with configurable knowledge sharing.

`MultiClusterQ` reuses the VDN/QMIX machinery of RL4CC (per-agent
Q-networks, replay buffer, epsilon schedule, target updates, RLlib policies)
and exposes what the clusters share during learning through one option,
``sharing``:

  - "none":    independent Q-learning (IQL), the baseline: every cluster has
               its own network and learns only from its own transitions;
  - "params":  one Q-network shared by all clusters (parameter sharing);
  - "buffer":  separate networks, each trained on the transitions of all
               clusters (experience sharing);
  - "average": separate networks whose weights are averaged every
               ``average_interval`` iterations, over all clusters
               (``average_topology="full"``, federated averaging) or with the
               two adjacent clusters on a ring (``"ring"``, gossip);
  - "mixer":   value decomposition, VDN or QMIX (``mixer``), trained on the
               sum of the cluster rewards.

Importing this module registers the algorithm name "MultiClusterQ" in RLlib
and RL4CC.
"""
import copy

import numpy as np
from ray.rllib.algorithms.registry import ALGORITHMS, ALGORITHMS_CLASS_TO_NAME
from ray.rllib.utils.framework import try_import_torch
from RL4CC.algorithms.generators.algo_config_generator import (
    AlgoConfigGenerator,
)
from RL4CC.algorithms.generators.vdn_qmix_config_generator import (
    _VDNQMIXConfigGeneratorBase,
)
from RL4CC.algorithms.generators_factory import ACGfactory
from RL4CC.algorithms.vdn_qmix import VDNQMIX, VDNQMIXConfig
from RL4CC.log_and_report.rl4cc_logger import Logger
from RL4CC.models.value_decomp_model import flatten_obs

torch, nn = try_import_torch()

ALGORITHM_NAME = "MultiClusterQ"
SHARING_MODES = ("none", "params", "buffer", "average", "mixer")
AVERAGE_TOPOLOGIES = ("full", "ring")


def _rename_cluster_done(params: dict) -> dict:
    """
    Copy of ``params`` with ``cluster_done``, the former name of
    ``mask_inactive_agents``, converted. The old name wins if both are there:
    in the runs that have both, ``mask_inactive_agents`` is only the default
    of RL4CC, which was not used.
    """
    params = dict(params)
    if "cluster_done" in params:
        params["mask_inactive_agents"] = params.pop("cluster_done")
    return params


class MultiClusterQConfig(VDNQMIXConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or MultiClusterQ)
        self.sharing = "none"
        self.average_interval = 10
        self.average_topology = "full"
        # Both options apply to every sharing mode, mixer included.
        # double_q: Double DQN target (the online networks pick the next
        # actions, the target networks evaluate them).
        # mask_inactive_agents: the VDN/QMIX option of RL4CC, extended to the
        # modes without a mixer and on by default (off in RL4CC). A cluster's
        # last transition is terminal and the no-op steps after it are left
        # out of the loss (masked out of Q_tot with a mixer); otherwise every
        # transition uses the episode-wide done flag.
        self.double_q = False
        self.mask_inactive_agents = True

    def __setstate__(self, state):
        # Checkpoints saved when the option was called cluster_done.
        self.__dict__.update(_rename_cluster_done(state))

    def training(
        self,
        *,
        sharing=None,
        average_interval=None,
        average_topology=None,
        double_q=None,
        cluster_done=None,
        **kwargs,
    ):
        if sharing is not None:
            self.sharing = sharing
        if double_q is not None:
            self.double_q = double_q
        if cluster_done is not None:  # former name of mask_inactive_agents
            kwargs["mask_inactive_agents"] = cluster_done
        if average_interval is not None:
            self.average_interval = average_interval
        if average_topology is not None:
            self.average_topology = average_topology
        return super().training(**kwargs)

    def validate(self):
        super().validate()
        if self.sharing not in SHARING_MODES:
            raise ValueError(
                f"Unknown sharing '{self.sharing}', expected one of "
                f"{SHARING_MODES}"
            )
        if self.average_topology not in AVERAGE_TOPOLOGIES:
            raise ValueError(
                f"Unknown average_topology '{self.average_topology}', "
                f"expected one of {AVERAGE_TOPOLOGIES}"
            )
        # The parent class always builds a mixer; only the parameter-free
        # VDN sum is allowed when the mixer is not used.
        if self.sharing != "mixer" and self.mixer != "vdn":
            raise ValueError(
                f"mixer='{self.mixer}' requires sharing='mixer'"
            )


class MultiClusterQ(VDNQMIX):
    """
    Same training loop as VDN/QMIX (`VDNQMIX.training_step`). Overridden:
    network construction ("params"), episode collection (per-cluster
    rewards), the TD update of the modes without a mixer and of VDN/QMIX with
    Double DQN, and weight averaging. The done flags and masks of the clusters
    that finish early come from `VDNQMIX._agent_masks` in every mode.
    """

    @classmethod
    def get_default_config(cls):
        return MultiClusterQConfig()

    @property
    def _uses_mixer(self) -> bool:
        return self.config.sharing == "mixer"

    # ------------------------------------------------------------------ #
    # Networks
    # ------------------------------------------------------------------ #
    def _init_value_decomp_modules(self):
        if self._vdn_initialized:
            return
        super()._init_value_decomp_modules()
        cfg = self.config
        print(f"[MultiClusterQ] sharing={cfg.sharing} "
              f"replay_buffer_capacity={cfg.replay_buffer_capacity} "
              f"double_q={cfg.double_q} "
              f"mask_inactive_agents={cfg.mask_inactive_agents}",
              flush=True)
        if self.config.sharing == "params":
            # Every cluster uses (and trains) the first agent's network.
            self.q_nets = nn.ModuleList([self.q_nets[0]] * self._n_agents)
            self.target_q_nets = copy.deepcopy(self.q_nets)
            self._optimizer = torch.optim.Adam(
                list(self.q_nets.parameters())
                + list(self.mixer.parameters()),
                lr=float(self.config.lr),
            )
            self._sync_weights_to_policies()
        elif self.config.sharing == "average":
            # Weight averaging assumes a common initialisation (as in
            # federated averaging): averaging independently initialised
            # networks would destroy what each of them learns.
            for net in self.q_nets[1:]:
                net.load_state_dict(self.q_nets[0].state_dict())
            self.target_q_nets = copy.deepcopy(self.q_nets)
            self._sync_weights_to_policies()

    # ------------------------------------------------------------------ #
    # Episode collection
    # ------------------------------------------------------------------ #
    def _stack_obs(self, obs_dict) -> np.ndarray:
        return np.stack([
            flatten_obs(obs_dict[agent], self._obs_space)
            for agent in self._agents
        ]).astype(np.float32)

    def _run_episode(self, env, epsilon):
        obs_dict, infos = env.reset()
        done = False
        returns = np.zeros(self._n_agents, dtype=np.float32)
        steps = 0
        active = np.ones(self._n_agents, dtype=bool)
        while not done:
            if self._uses_mixer:
                state = self._global_state(env, obs_dict, infos)
            action_dict = self._select_actions(obs_dict, epsilon)
            next_obs, rewards, terminateds, truncateds, infos = env.step(
                action_dict
            )
            done = bool(terminateds["__all__"] or truncateds["__all__"])
            agent_rewards = np.array(
                [rewards[agent] for agent in self._agents], dtype=np.float32
            )
            returns += agent_rewards
            steps += 1

            obs_n = self._stack_obs(obs_dict)
            next_obs_n = (
                np.zeros_like(obs_n) if done else self._stack_obs(next_obs)
            )
            actions = np.array(
                [action_dict[agent] for agent in self._agents],
                dtype=np.int64,
            )
            # With mask_inactive_agents, a cluster's transition ends it when
            # the cluster stops being active; steps taken while it was already
            # inactive are no-ops and get no weight in the loss.
            dones, weights, active = self._agent_masks(infos, active, done)
            if self._uses_mixer:
                # VDNQMIX transition format, with the team reward defined on
                # the learning side as the sum of cluster rewards, plus the
                # per-cluster done flags and masks.
                next_state = (
                    state.copy() if done
                    else self._global_state(env, next_obs, infos)
                )
                self._buffer.push((
                    obs_n,
                    actions,
                    np.float32(agent_rewards.sum()),
                    next_obs_n,
                    self._fit_state(state),
                    self._fit_state(next_state),
                    np.float32(done),
                    dones,
                    weights,
                ))
            else:
                self._buffer.push((
                    obs_n, actions, agent_rewards, next_obs_n, dones, weights,
                ))
            obs_dict = next_obs
        # Mean return per cluster: comparable across sharing modes.
        return float(returns.mean()), steps

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def _next_values(self, net, target_net, next_obs):
        """max_a Q_target(o', a), or the Double DQN value if double_q."""
        next_q = target_net(next_obs)
        if self.config.double_q:
            best = net(next_obs).argmax(dim=1, keepdim=True)
            return next_q.gather(1, best).squeeze(1)
        return next_q.max(dim=1).values

    def _optimize(self, loss, params):
        self._optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, float(self.config.grad_clip))
        self._optimizer.step()
        return float(loss.item())

    def _train_step(self):
        cfg = self.config
        if self._uses_mixer:
            # RL4CC's update has no Double DQN.
            return (
                self._mixer_double_q_train_step() if cfg.double_q
                else super()._train_step()
            )

        obs, actions, rewards, next_obs, dones, weights = (
            torch.as_tensor(x, device=self._device)
            for x in self._buffer.sample(cfg.train_batch_size)
        )

        def agent_batch(x, i):
            # "buffer": every network sees the transitions of all clusters.
            return x.flatten(0, 1) if cfg.sharing == "buffer" else x[:, i]

        losses = []
        for i, (net, target_net) in enumerate(
            zip(self.q_nets, self.target_q_nets)
        ):
            o, a, r, next_o, d, w = (
                agent_batch(x, i)
                for x in (obs, actions, rewards, next_obs, dones, weights)
            )
            q_taken = net(o).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_v = self._next_values(net, target_net, next_o)
                target = r + float(cfg.gamma) * (1.0 - d) * next_v
            if cfg.mask_inactive_agents:
                # Weighted mean over the steps where the cluster was active;
                # a batch made only of no-op steps contributes nothing.
                losses.append(
                    (w * (q_taken - target) ** 2).sum()
                    / w.sum().clamp(min=1.0)
                )
            else:
                # Plain MSE over every step, no-ops included.
                losses.append(nn.functional.mse_loss(q_taken, target))

        return self._optimize(
            torch.stack(losses).mean(), self.q_nets.parameters()
        )

    def _mixer_double_q_train_step(self):
        """`VDNQMIX._train_step` (masks included) with Double DQN targets."""
        cfg = self.config
        (obs, actions, rewards, next_obs, states, next_states, done,
         dones, weights) = (
            torch.as_tensor(x, device=self._device)
            for x in self._buffer.sample(cfg.train_batch_size)
        )
        q_taken = torch.stack([
            net(obs[:, i]).gather(1, actions[:, i:i + 1]).squeeze(1)
            for i, net in enumerate(self.q_nets)
        ], dim=1)
        with torch.no_grad():
            next_v = torch.stack([
                self._next_values(net, target_net, next_obs[:, i])
                for i, (net, target_net) in enumerate(
                    zip(self.q_nets, self.target_q_nets)
                )
            ], dim=1)
        if cfg.mask_inactive_agents:
            # A cluster enters the mixer with Q = 0 at the steps where it
            # was already inactive (no gradient, no max over no-op actions)
            # and bootstraps from 0 after its own last transition. With VDN
            # this sums only the active clusters' Q-values and targets.
            q_taken = q_taken * weights
            next_v = next_v * weights * (1.0 - dones)
        q_tot = self.mixer(q_taken, states).reshape(-1)
        with torch.no_grad():
            next_q_tot = self.target_mixer(next_v, next_states).reshape(-1)
            target = rewards + float(cfg.gamma) * (1.0 - done) * next_q_tot
        return self._optimize(
            nn.functional.mse_loss(q_tot, target),
            list(self.q_nets.parameters()) + list(self.mixer.parameters()),
        )

    def training_step(self):
        result = super().training_step()
        cfg = self.config
        if (
            cfg.sharing == "average"
            and self._train_iteration % int(cfg.average_interval) == 0
        ):
            self._average_weights()
            self._sync_weights_to_policies()
        return result

    @torch.no_grad()
    def _average_weights(self):
        n = self._n_agents
        if self.config.average_topology == "full":
            # Federated averaging: every cluster gets the global mean.
            groups = [range(n)] * n
        else:
            # Gossip on a ring: average with the two adjacent clusters.
            groups = [sorted({(i - 1) % n, i, (i + 1) % n}) for i in range(n)]
        states = [net.state_dict() for net in self.q_nets]
        # Compute every average before loading, so that all clusters average
        # the weights of the same round.
        averaged = [
            {
                key: torch.stack([states[j][key] for j in group]).mean(dim=0)
                for key in states[i]
            }
            for i, group in enumerate(groups)
        ]
        for net, state in zip(self.q_nets, averaged):
            net.load_state_dict(state)


class MultiClusterQConfigGenerator(_VDNQMIXConfigGeneratorBase):
    """
    RL4CC config generator for the algorithm name ``MultiClusterQ``
    (``algo_name``, overridden by MultiClusterRL4CC).

    The VDN/QMIX generator of RL4CC forbids ``episodes_per_iter``,
    ``gradient_steps_per_iter`` and ``replay_buffer_capacity`` together with
    ``batch_size``, and expects the episodes per iteration as
    ``duration_per_worker``, which needs a fixed episode length (``min_time``,
    ``max_time``, ``time_step`` of the environment). Here the episode length
    varies and those keys are set directly, as in config.py.
    """

    default_mixer = "vdn"
    algo_name = ALGORITHM_NAME

    def __init__(
        self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")
    ):
        super().__init__(logger)
        # Back to the protected keys common to every RL4CC algorithm.
        AlgoConfigGenerator.__init__(self, logger)
        self.algo = self.algo_name
        self.generate_default_config()
        self.save_algo_methods_dict()

    def process_config_parameters(self, ray_config, *args, **kwargs):
        # On unless the configuration says otherwise: the generator of RL4CC
        # would set the missing option to False.
        ray_config = dict(ray_config or {})
        ray_config["training"] = {
            "mask_inactive_agents": True,
            **_rename_cluster_done(ray_config.get("training") or {}),
        }
        return super().process_config_parameters(ray_config, *args, **kwargs)

    def count_sampled_steps(self, algo_config):
        # In episodes: the number of steps per episode is not fixed.
        episodes = algo_config.get("episodes_per_iter", 2)
        self.logger.log(
            f"{self.replace_tune_objects(episodes)} episode(s) collected "
            f"per training iteration ({self.algo} local loop)",
            1,
        )
        return self.ParameterDomain(
            value=episodes, lower=episodes, upper=episodes
        )


def _import_multi_cluster_q():
    return MultiClusterQ, MultiClusterQ.get_default_config()


# Same registration pattern used by RL4CC for VDN/QMIX.
ALGORITHMS[ALGORITHM_NAME] = _import_multi_cluster_q
ALGORITHMS_CLASS_TO_NAME[ALGORITHM_NAME] = ALGORITHM_NAME
ACGfactory.register(ALGORITHM_NAME, MultiClusterQConfigGenerator)
