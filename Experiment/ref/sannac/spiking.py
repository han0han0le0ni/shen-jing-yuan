"""Spiking actor for SAC (SANSAC-style) with a hand-written LIF + surrogate gradient.

The critic stays a standard MLP: the question of this arm is whether a spiking
actor can use off-policy replay + sparse HER, not whether a spiking critic helps.

Dynamics follow SpikingJelly's defaults used by SANSAC:
  decay = 0.5 (tau = 2.0), v_th = 1.0, T = 8 steps, subtract-reset,
  surrogate = sigmoid(alpha * (v - v_th)).
"""

from __future__ import annotations

import torch as th
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy

LOG_STD_MAX = 2
LOG_STD_MIN = -20


class LIFLayer(nn.Module):
    """Feed-forward LIF over T steps with a sigmoid surrogate gradient."""

    def __init__(self, decay: float = 0.5, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.decay = decay
        self.v_th = v_th
        self.alpha = alpha
        self.last_rate: float | None = None

    def forward(self, x: th.Tensor) -> th.Tensor:
        # x: (T, B, D)
        mem = th.zeros_like(x[0])
        spikes = []
        for t in range(x.shape[0]):
            mem = self.decay * mem + x[t]
            soft = th.sigmoid(self.alpha * (mem - self.v_th))
            hard = (mem > self.v_th).to(x.dtype)
            spike = hard.detach() + soft - soft.detach()
            mem = mem - hard.detach() * self.v_th
            spikes.append(spike)
        out = th.stack(spikes, dim=0)
        self.last_rate = float(out.detach().mean())
        return out


class SpikingNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, steps: int = 8,
                 decay: float = 0.5, v_th: float = 1.0, alpha: float = 4.0):
        super().__init__()
        self.steps = steps
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.lif1 = LIFLayer(decay, v_th, alpha)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = LIFLayer(decay, v_th, alpha)
        self._init_weights()

    def _init_weights(self):
        for layer in (self.fc1, self.fc2):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, features: th.Tensor) -> th.Tensor:
        # features: (B, F) -> repeat over T -> last-step spikes as readout
        x = features.unsqueeze(0).repeat(self.steps, 1, 1)
        x = self.fc1(x)
        x = self.lif1(x)
        x = self.fc2(x)
        x = self.lif2(x)
        return x[-1]

    def spike_rates(self) -> dict[str, float]:
        return {"lif1": float(self.lif1.last_rate or 0.0), "lif2": float(self.lif2.last_rate or 0.0)}


class SpikingActor(Actor):
    """SAC actor whose latent policy network is a two-layer LIF network."""

    def __init__(self, *args, spiking_kwargs: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        spiking_kwargs = spiking_kwargs or {}
        hidden = self.net_arch[-1] if len(self.net_arch) > 0 else self.features_dim
        self.spike_net = SpikingNet(self.features_dim, hidden, **spiking_kwargs)
        # replace the MLP trunk; mu/log_std stay Linear(hidden, action_dim)
        self.latent_pi = nn.Identity()

    def get_action_dist_params(self, obs):
        features = self.extract_features(obs, self.features_extractor)
        latent_pi = self.spike_net(features)
        mean_actions = self.mu(latent_pi)
        log_std = th.clamp(self.log_std(latent_pi), LOG_STD_MIN, LOG_STD_MAX)
        return mean_actions, log_std, {}


class SpikingSACPolicy(SACPolicy):
    """SAC policy with the spiking actor; critic remains a standard MLP."""

    spiking_kwargs = dict(steps=8, decay=0.5, v_th=1.0, alpha=4.0)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return SpikingActor(spiking_kwargs=dict(self.spiking_kwargs), **actor_kwargs).to(self.device)


def make_activation(name: str, cap: float):
    """Activation variants used by the boundedness sweep."""
    if name == "relu":
        return th.relu
    if name == "tanh":
        return th.tanh
    if name == "sigmoid":
        return th.sigmoid
    if name == "hardtanh":
        return lambda x: th.clamp(x, -1.0, 1.0)
    if name == "relu_clamp":
        return lambda x: th.clamp(th.relu(x), 0.0, cap)
    raise ValueError(f"unknown activation: {name}")


class MlpTanhNet(nn.Module):
    """Parameter-matched non-spiking control: same two linear layers + configurable activation."""

    def __init__(self, in_dim: int, hidden_dim: int, act: str = "tanh", cap: float = 1.0, **_ignored):
        super().__init__()
        self.act_name = act
        self.act = make_activation(act, cap)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        for layer in (self.fc1, self.fc2):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
        self.last_act: tuple[float, float] = (0.0, 0.0)

    def forward(self, features: th.Tensor) -> th.Tensor:
        h1 = self.act(self.fc1(features))
        h2 = self.act(self.fc2(h1))
        self.last_act = (float(h1.detach().abs().mean()), float(h2.detach().abs().mean()))
        return h2

    def spike_rates(self) -> dict[str, float]:
        return {"act1": self.last_act[0], "act2": self.last_act[1]}


class MlpTanhActor(SpikingActor):
    """Same actor shell (mu/log_std head, same width) but a non-spiking trunk."""

    def __init__(self, *args, mlp_kwargs: dict | None = None, spiking_kwargs: dict | None = None, **kwargs):
        super().__init__(*args, spiking_kwargs=spiking_kwargs, **kwargs)
        hidden = self.net_arch[-1] if len(self.net_arch) > 0 else self.features_dim
        self.spike_net = MlpTanhNet(self.features_dim, hidden, **(mlp_kwargs or {}))


class MlpTanhSACPolicy(SACPolicy):
    """Parameter-matched non-spiking control policy."""

    mlp_kwargs = dict(act="tanh", cap=1.0)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return MlpTanhActor(mlp_kwargs=dict(self.mlp_kwargs), **actor_kwargs).to(self.device)
