from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class RecurrentPhaseActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        hidden_size=None,
        recurrent_hidden_size=None,
        phase_count=4,
        shared_policy_head=False,
        use_phase_context=True,
        phase_observation_start=None,
    ):
        super().__init__()
        if hidden_size is None or recurrent_hidden_size is None:
            raise ValueError("Network sizes must be supplied by the configuration.")
        self.phase_count = int(phase_count)
        self.act_dim = int(act_dim)
        self.shared_policy_head = bool(shared_policy_head)
        self.use_phase_context = bool(use_phase_context)
        self.phase_observation_start = phase_observation_start
        self.encoder = nn.GRU(obs_dim, recurrent_hidden_size, batch_first=True)
        self.context = nn.Sequential(
            layer_init(nn.Linear(recurrent_hidden_size + phase_count, hidden_size)),
            nn.Tanh(),
        )
        actor_head_count = 1 if self.shared_policy_head else self.phase_count
        self.actor_heads = nn.ModuleList([
            nn.Sequential(
                layer_init(nn.Linear(hidden_size, hidden_size)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_size, act_dim), std=0.01),
            )
            for _ in range(actor_head_count)
        ])
        self.actor_logstd = nn.Parameter(torch.zeros(actor_head_count, act_dim))
        self.critic = nn.Sequential(
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )

    def encode(self, sequence, phase):
        if sequence.ndim == 2:
            sequence = sequence.unsqueeze(0)
        if phase.ndim == 0:
            phase = phase.unsqueeze(0)
        if not self.use_phase_context and self.phase_observation_start is not None:
            sequence = sequence.clone()
            start = int(self.phase_observation_start)
            sequence[..., start:start + self.phase_count] = 0.0
        _, hidden = self.encoder(sequence)
        recurrent = hidden[-1]
        phase_one_hot = torch.nn.functional.one_hot(
            phase.long(), num_classes=self.phase_count
        ).to(dtype=recurrent.dtype)
        if not self.use_phase_context:
            phase_one_hot = torch.zeros_like(phase_one_hot)
        return self.context(torch.cat([recurrent, phase_one_hot], dim=-1))

    def actor_mean(self, features, phase):
        means = torch.stack([head(features) for head in self.actor_heads], dim=1)
        actor_phase = torch.zeros_like(phase) if self.shared_policy_head else phase
        index = actor_phase.long().view(-1, 1, 1).expand(-1, 1, self.act_dim)
        return means.gather(1, index).squeeze(1)

    def actor_mean_for_phase(self, features, phase_index):
        head_index = 0 if self.shared_policy_head else int(phase_index)
        return self.actor_heads[head_index](features)

    def get_value(self, sequence, phase):
        return self.critic(self.encode(sequence, phase))

    def get_action_and_value(self, sequence, phase, action=None):
        features = self.encode(sequence, phase)
        mean = self.actor_mean(features, phase)
        actor_phase = torch.zeros_like(phase) if self.shared_policy_head else phase
        logstd = self.actor_logstd[actor_phase.long()]
        std = torch.exp(logstd)
        distribution = Normal(mean, std)
        if action is None:
            action = distribution.sample()
        value = self.critic(features)
        return (
            action,
            distribution.log_prob(action).sum(-1),
            distribution.entropy().sum(-1),
            value,
            features,
        )
