"""
PPO for independent clusters with a shared critic.

Every cluster keeps its own actor, trained with the PPO clipped objective on
its own trajectories only. What the clusters share is the critic V(o),
chosen with the option ``critic``:

  - "shared":   one critic trained on the trajectories of all clusters and
                used to compute the advantages of every actor;
  - "separate": one critic per cluster, trained on its own trajectories only
                (independent PPO, the baseline).

The critic sees only the cluster's own observation: the clusters are
independent and homogeneous, so a cluster's return depends only on its own
state, and the same function V(o) can be learned from the experience of all
of them. To isolate the effect of the data (and not of the number of
updates), the shared critic takes as many gradient steps as each separate
critic, on minibatches ``n_clusters`` times larger.

Only the steps in which a cluster is active are used: once its workflow is
completed or violated the cluster's trajectory ends (terminal state, no
bootstrap), and the no-op steps that follow are discarded.

Importing this module registers the algorithm name "MultiClusterPPO" in
RLlib and RL4CC.
"""
import numpy as np
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.registry import ALGORITHMS, ALGORITHMS_CLASS_TO_NAME
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.metrics import (
    NUM_AGENT_STEPS_SAMPLED,
    NUM_ENV_STEPS_SAMPLED,
)
from gymnasium.spaces.utils import flatdim
from RL4CC.algorithms.generators.algo_config_generator import (
    AlgoConfigGenerator,
)
from RL4CC.algorithms.generators_factory import ACGfactory
from RL4CC.algorithms.vdn_qmix import ValueDecompPolicy, _unwrap_env
from RL4CC.log_and_report.rl4cc_logger import Logger
from RL4CC.models.value_decomp_model import AgentQNet, flatten_obs

torch, nn = try_import_torch()

PPO_ALGORITHM_NAME = "MultiClusterPPO"
CRITIC_MODES = ("shared", "separate")


class ActorPolicy(ValueDecompPolicy):
    """
    RLlib policy shell around one cluster's actor, used by the evaluation
    workers; training happens in `MultiClusterPPO`. The inherited network
    (``q_net``) outputs the actor's logits; its weights are those of the
    actor.
    """

    def compute_actions(self, obs_batch, *args, explore=None, **kwargs):
        explore = self.config.get("explore", True) if explore is None else explore
        obs_batch = np.asarray(obs_batch)
        if obs_batch.dtype == object or isinstance(obs_batch[0], dict):
            flat = np.stack(
                [flatten_obs(o, self._obs_space) for o in obs_batch]
            )
        else:
            flat = obs_batch.reshape(obs_batch.shape[0], -1)
        with torch.no_grad():
            logits = self.q_net(torch.as_tensor(
                flat, dtype=torch.float32, device=self.device
            ))
            if explore:
                actions = torch.distributions.Categorical(
                    logits=logits
                ).sample()
            else:
                actions = logits.argmax(dim=-1)
        return actions.cpu().numpy(), [], {}


class MultiClusterPPOConfig(AlgorithmConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or MultiClusterPPO)
        self.framework_str = "torch"
        # Old API stack, as in RL4CC's VDNQMIXConfig.
        for flag in (
            "_enable_rl_module_and_learner",
            "_enable_env_runner_and_connector_v2",
            "enable_rl_module_and_learner",
            "enable_env_runner_and_connector_v2",
        ):
            try:
                setattr(self, flag, False)
            except Exception:
                pass

        self.critic = "shared"
        self.lr = 3e-4  # actors
        self.critic_lr = 1e-3
        self.gamma = 0.975
        self.lambda_ = 0.95
        self.clip_param = 0.2
        self.entropy_coeff = 0.01
        self.grad_clip = 0.5
        self.episodes_per_iter = 16
        self.sgd_minibatch_size = 64  # per cluster
        self.num_sgd_iter = 10

        self.model["fcnet_hiddens"] = [256, 128]
        self.model["fcnet_activation"] = "relu"

        # Episodes are collected in the local process by training_step.
        self.num_rollout_workers = 0
        self.num_envs_per_worker = 1
        self.rollout_fragment_length = 1
        self.batch_mode = "complete_episodes"
        self.simple_optimizer = True

    def training(
        self,
        *,
        critic=None,
        critic_lr=None,
        lambda_=None,
        clip_param=None,
        entropy_coeff=None,
        episodes_per_iter=None,
        sgd_minibatch_size=None,
        num_sgd_iter=None,
        **kwargs,
    ):
        if critic is not None:
            self.critic = critic
        if critic_lr is not None:
            self.critic_lr = critic_lr
        if lambda_ is not None:
            self.lambda_ = lambda_
        if clip_param is not None:
            self.clip_param = clip_param
        if entropy_coeff is not None:
            self.entropy_coeff = entropy_coeff
        if episodes_per_iter is not None:
            self.episodes_per_iter = episodes_per_iter
        if sgd_minibatch_size is not None:
            self.sgd_minibatch_size = sgd_minibatch_size
        if num_sgd_iter is not None:
            self.num_sgd_iter = num_sgd_iter
        return super().training(**kwargs)

    def validate(self):
        super().validate()
        if self.critic not in CRITIC_MODES:
            raise ValueError(
                f"Unknown critic '{self.critic}', expected one of "
                f"{CRITIC_MODES}"
            )


class MultiClusterPPO(Algorithm):

    @classmethod
    def get_default_config(cls):
        return MultiClusterPPOConfig()

    @classmethod
    def get_default_policy_class(cls, config):
        return ActorPolicy

    @override(Algorithm)
    def setup(self, config):
        super().setup(config)
        cfg = self.config
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._train_iteration = 0

        env = _unwrap_env(self.workers.local_worker().env)
        self._agents = list(env.agents)
        self._n_agents = len(self._agents)
        self._obs_space = env.observation_space[self._agents[0]]
        obs_dim = int(flatdim(self._obs_space))
        n_actions = int(env.action_space[self._agents[0]].n)
        hidden = tuple(cfg.model.get("fcnet_hiddens", [256, 128]))
        activation = cfg.model.get("fcnet_activation", "relu")

        def mlp(n_outputs):
            return AgentQNet(obs_dim, n_outputs, hidden, activation).to(
                self._device
            )

        self.actors = nn.ModuleList([mlp(n_actions) for _ in self._agents])
        n_critics = 1 if self._shared_critic else self._n_agents
        self.critics = nn.ModuleList([mlp(1) for _ in range(n_critics)])
        self._actor_optimizers = [
            torch.optim.Adam(actor.parameters(), lr=float(cfg.lr))
            for actor in self.actors
        ]
        self._critic_optimizers = [
            torch.optim.Adam(critic.parameters(), lr=float(cfg.critic_lr))
            for critic in self.critics
        ]
        self._sync_weights_to_policies()

    @property
    def _shared_critic(self) -> bool:
        return self.config.critic == "shared"

    def _critic(self, k: int):
        return self.critics[0 if self._shared_critic else k]

    def _sync_weights_to_policies(self):
        policy_map = self.workers.local_worker().policy_map
        for agent, actor in zip(self._agents, self.actors):
            policy_map[agent].set_weights({
                key: value.detach().cpu().numpy()
                for key, value in actor.state_dict().items()
            })

    # ------------------------------------------------------------------ #
    # Episode collection
    # ------------------------------------------------------------------ #
    def _run_episode(self, env, segments: list):
        """
        Play one episode with the stochastic actors. Append to ``segments``
        one trajectory per cluster, made only of the steps in which the
        cluster was active. Return the mean return per cluster and the
        number of environment steps.
        """
        obs_dict, _ = env.reset()
        trajectories = [
            {"obs": [], "actions": [], "logp": [], "rewards": []}
            for _ in self._agents
        ]
        active = [True] * self._n_agents
        done = False
        steps = 0
        while not done:
            action_dict = {}
            with torch.no_grad():
                for k, agent in enumerate(self._agents):
                    if not active[k]:
                        action_dict[agent] = 0  # ignored by the env
                        continue
                    obs = flatten_obs(obs_dict[agent], self._obs_space)
                    logits = self.actors[k](torch.as_tensor(
                        obs, dtype=torch.float32, device=self._device
                    ))
                    dist = torch.distributions.Categorical(logits=logits)
                    action = dist.sample()
                    action_dict[agent] = int(action)
                    trajectories[k]["obs"].append(obs)
                    trajectories[k]["actions"].append(int(action))
                    trajectories[k]["logp"].append(float(dist.log_prob(action)))
            next_obs, rewards, terminateds, truncateds, infos = env.step(
                action_dict
            )
            done = bool(terminateds["__all__"] or truncateds["__all__"])
            for k, agent in enumerate(self._agents):
                if active[k]:
                    trajectories[k]["rewards"].append(float(rewards[agent]))
                    active[k] = bool(infos[agent]["active"]) and not done
            obs_dict = next_obs
            steps += 1

        for k, trajectory in enumerate(trajectories):
            segments.append({
                "agent": k,
                "obs": np.asarray(trajectory["obs"], dtype=np.float32),
                "actions": np.asarray(trajectory["actions"], dtype=np.int64),
                "logp": np.asarray(trajectory["logp"], dtype=np.float32),
                "rewards": np.asarray(trajectory["rewards"], dtype=np.float32),
            })
        mean_return = float(np.mean([
            np.sum(trajectory["rewards"]) for trajectory in trajectories
        ]))
        return mean_return, steps

    # ------------------------------------------------------------------ #
    # Advantages
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _build_batches(self, segments: list) -> list:
        """
        GAE(lambda) on every cluster trajectory, with the values of the
        critic before the update. Every trajectory ends in a terminal state
        (workflow completed or violated): no bootstrap after the last step.
        Return one batch of tensors per cluster.
        """
        gamma, lam = float(self.config.gamma), float(self.config.lambda_)
        per_agent = [[] for _ in self._agents]
        for segment in segments:
            k = segment["agent"]
            if len(segment["rewards"]) == 0:
                continue
            values = self._critic(k)(torch.as_tensor(
                segment["obs"], device=self._device
            )).squeeze(-1).cpu().numpy()
            rewards = segment["rewards"]
            advantages = np.zeros_like(rewards)
            gae = 0.0
            for t in reversed(range(len(rewards))):
                next_value = values[t + 1] if t + 1 < len(rewards) else 0.0
                delta = rewards[t] + gamma * next_value - values[t]
                gae = delta + gamma * lam * gae
                advantages[t] = gae
            per_agent[k].append({
                **segment,
                "advantages": advantages,
                "returns": advantages + values,
            })

        batches = []
        for segments_k in per_agent:
            batch = {
                key: torch.as_tensor(
                    np.concatenate([s[key] for s in segments_k]),
                    device=self._device,
                )
                for key in ("obs", "actions", "logp", "advantages", "returns")
            }
            # Advantages normalised per actor, over its whole batch.
            adv = batch["advantages"]
            batch["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
            batches.append(batch)
        return batches

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def _minibatches(self, size: int, minibatch_size: int):
        permutation = torch.randperm(size, device=self._device)
        for start in range(0, size, minibatch_size):
            yield permutation[start:start + minibatch_size]

    def _step(self, optimizer, module, loss):
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), float(self.config.grad_clip))
        optimizer.step()

    def _actor_update(self, k: int, batch: dict, idx) -> dict:
        cfg = self.config
        dist = torch.distributions.Categorical(
            logits=self.actors[k](batch["obs"][idx])
        )
        logp = dist.log_prob(batch["actions"][idx])
        log_ratio = logp - batch["logp"][idx]
        ratio = log_ratio.exp()
        adv = batch["advantages"][idx]
        clip = float(cfg.clip_param)
        surrogate = torch.min(
            ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv
        )
        entropy = dist.entropy().mean()
        loss = -surrogate.mean() - float(cfg.entropy_coeff) * entropy
        self._step(self._actor_optimizers[k], self.actors[k], loss)
        return {
            "actor_loss": float(loss),
            "entropy": float(entropy),
            "approx_kl": float(((ratio - 1.0) - log_ratio).mean()),
            "clip_fraction": float(((ratio - 1.0).abs() > clip).float().mean()),
        }

    def _critic_update(self, c: int, obs, returns) -> dict:
        values = self.critics[c](obs).squeeze(-1)
        loss = nn.functional.mse_loss(values, returns)
        self._step(self._critic_optimizers[c], self.critics[c], loss)
        return {"critic_loss": float(loss)}

    def _update(self, batches: list) -> dict:
        cfg = self.config
        minibatch = int(cfg.sgd_minibatch_size)
        stats = []
        for _ in range(int(cfg.num_sgd_iter)):
            # Actors: each one only on its own cluster's trajectories.
            for k, batch in enumerate(batches):
                for idx in self._minibatches(len(batch["actions"]), minibatch):
                    stats.append(self._actor_update(k, batch, idx))
            # Critic(s).
            if self._shared_critic:
                obs = torch.cat([b["obs"] for b in batches])
                returns = torch.cat([b["returns"] for b in batches])
                for idx in self._minibatches(
                    len(returns), minibatch * self._n_agents
                ):
                    stats.append(self._critic_update(0, obs[idx], returns[idx]))
            else:
                for k, batch in enumerate(batches):
                    for idx in self._minibatches(
                        len(batch["returns"]), minibatch
                    ):
                        stats.append(self._critic_update(
                            k, batch["obs"][idx], batch["returns"][idx]
                        ))
        keys = {key for s in stats for key in s}
        return {
            key: float(np.mean([s[key] for s in stats if key in s]))
            for key in keys
        }

    @override(Algorithm)
    def training_step(self):
        self._train_iteration += 1
        env = _unwrap_env(self.workers.local_worker().env)
        segments, returns, lengths = [], [], []
        for _ in range(int(self.config.episodes_per_iter)):
            episode_return, steps = self._run_episode(env, segments)
            returns.append(episode_return)
            lengths.append(steps)

        agent_steps = sum(len(s["rewards"]) for s in segments)
        self._counters[NUM_ENV_STEPS_SAMPLED] += sum(lengths)
        self._counters[NUM_AGENT_STEPS_SAMPLED] += agent_steps

        stats = self._update(self._build_batches(segments))
        self._sync_weights_to_policies()
        # RLlib reports this dict under info/learner.
        return {
            "episode_reward_mean": float(np.mean(returns)),
            "episode_len_mean": float(np.mean(lengths)),
            **stats,
            "agent_steps_per_iter": agent_steps,
            "critic": str(self.config.critic),
        }

    # ------------------------------------------------------------------ #
    # Checkpoints
    # ------------------------------------------------------------------ #
    @override(Algorithm)
    def __getstate__(self):
        state = super().__getstate__()
        state["multi_cluster_ppo"] = {
            "actors": [actor.state_dict() for actor in self.actors],
            "critics": [critic.state_dict() for critic in self.critics],
            "actor_optimizers": [
                opt.state_dict() for opt in self._actor_optimizers
            ],
            "critic_optimizers": [
                opt.state_dict() for opt in self._critic_optimizers
            ],
            "train_iteration": self._train_iteration,
        }
        return state

    @override(Algorithm)
    def __setstate__(self, state):
        super().__setstate__(state)
        payload = state.get("multi_cluster_ppo")
        if not payload:
            return
        for modules, key in ((self.actors, "actors"), (self.critics, "critics")):
            for module, module_state in zip(modules, payload[key]):
                module.load_state_dict(module_state)
        for optimizers, key in (
            (self._actor_optimizers, "actor_optimizers"),
            (self._critic_optimizers, "critic_optimizers"),
        ):
            for optimizer, optimizer_state in zip(optimizers, payload[key]):
                optimizer.load_state_dict(optimizer_state)
        self._train_iteration = int(payload["train_iteration"])
        self._sync_weights_to_policies()


class MultiClusterPPOConfigGenerator(AlgoConfigGenerator):
    """
    RL4CC config generator for ``MultiClusterPPO``. Same suggested keys as
    RL4CC's PPO: ``batch_size`` is the minibatch size (per cluster) and
    ``num_train_batches`` the number of epochs over each iteration's data.
    """

    def __init__(
        self, logger: Logger = Logger(name="RL4CC-AlgoConfigGenerator")
    ):
        super().__init__(logger)
        self.algo = PPO_ALGORITHM_NAME
        self.generate_default_config()
        self.save_algo_methods_dict()

    def generate_algo_config(self, env_config: dict, ray_config: dict = None,
                             exp_logdir: str = None, eval_interval: int = None,
                             use_tune: bool = False,
                             multiagent: bool = False) -> AlgorithmConfig:
        return super().generate_algo_config(
            env_config,
            ray_config=ray_config,
            exp_logdir=exp_logdir,
            eval_interval=eval_interval,
            use_tune=use_tune,
            multiagent=True,
        )

    def convert_training_parameters(self, all_params: dict):
        if "batch_size" in all_params:
            all_params["sgd_minibatch_size"] = all_params.pop("batch_size")
        if "num_train_batches" in all_params:
            all_params["num_sgd_iter"] = all_params.pop("num_train_batches")

    def count_sampled_steps(self, algo_config: AlgorithmConfig):
        episodes = algo_config.get("episodes_per_iter", 16)
        self.logger.log(
            f"{self.replace_tune_objects(episodes)} episode(s) collected "
            f"per training iteration (MultiClusterPPO local loop)",
            1,
        )
        return self.ParameterDomain(
            value=episodes, lower=episodes, upper=episodes
        )

    def count_trained_steps(self, algo_config: AlgorithmConfig):
        minibatch = algo_config.get("sgd_minibatch_size", 64)
        epochs = algo_config.get("num_sgd_iter", 10)
        self.logger.log(
            f"{self.replace_tune_objects(epochs)} epoch(s) over the collected "
            f"data, minibatches of {self.replace_tune_objects(minibatch)} "
            f"step(s) per cluster",
            1,
        )
        return self.scale_parameter(minibatch, scale_factor=epochs)


def _import_multi_cluster_ppo():
    return MultiClusterPPO, MultiClusterPPO.get_default_config()


ALGORITHMS[PPO_ALGORITHM_NAME] = _import_multi_cluster_ppo
ALGORITHMS_CLASS_TO_NAME[PPO_ALGORITHM_NAME] = PPO_ALGORITHM_NAME
ACGfactory.register(PPO_ALGORITHM_NAME, MultiClusterPPOConfigGenerator)
