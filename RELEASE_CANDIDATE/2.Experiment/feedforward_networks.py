import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=None):
        super().__init__()
        if hidden_size is None:
            raise ValueError("Network size must be supplied by the configuration.")
        self.actor = nn.Sequential(layer_init(nn.Linear(obs_dim, hidden_size)), nn.Tanh(), layer_init(nn.Linear(hidden_size, hidden_size)), nn.Tanh(), layer_init(nn.Linear(hidden_size, act_dim), std=0.01))
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        self.critic = nn.Sequential(layer_init(nn.Linear(obs_dim, hidden_size)), nn.Tanh(), layer_init(nn.Linear(hidden_size, hidden_size)), nn.Tanh(), layer_init(nn.Linear(hidden_size, 1), std=1.0))
    def get_value(self, x): return self.critic(x)
    def get_action_and_value(self, x, action=None):
        mean=self.actor(x); logstd=self.actor_logstd.expand_as(mean); std=torch.exp(logstd); probs=Normal(mean,std)
        if action is None: action=probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)
