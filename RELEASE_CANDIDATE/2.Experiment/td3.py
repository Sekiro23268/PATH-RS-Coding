from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from .utils import RunningMeanStd, set_seed
except ImportError:
    from utils import RunningMeanStd, set_seed


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, max_size=100000):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.act = np.zeros((max_size, act_dim), dtype=np.float32)
        self.rew = np.zeros((max_size, 1), dtype=np.float32)
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.dead = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, obs, act, rew, next_obs, dead):
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.dead[self.ptr] = dead
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.tensor(self.dead[idx], dtype=torch.float32, device=device),
        )


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=None):
        super().__init__()
        if hidden_size is None:
            raise ValueError("Network size must be supplied by the configuration.")
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, act_dim), std=0.01),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=None):
        super().__init__()
        if hidden_size is None:
            raise ValueError("Network size must be supplied by the configuration.")
        self.q1 = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.q2 = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs, act):
        x = torch.cat([obs, act], dim=1)
        return self.q1(x)


class TD3Policy:
    def __init__(self, trainer):
        self.trainer = trainer

    def act(self, obs):
        obs_norm = self.trainer.obs_rms.normalize(obs)
        x = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.trainer.device).unsqueeze(0)
        with torch.inference_mode():
            act = self.trainer.actor(x)
        return act.cpu().numpy().flatten().astype(np.float32)


class TD3Trainer:
    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = torch.device(cfg.device)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.actor = Actor(obs_dim, act_dim, cfg.hidden_size).to(self.device)
        self.actor_target = Actor(obs_dim, act_dim, cfg.hidden_size).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic = Critic(obs_dim, act_dim, cfg.hidden_size).to(self.device)
        self.critic_target = Critic(obs_dim, act_dim, cfg.hidden_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.replay = ReplayBuffer(obs_dim, act_dim)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,))

    def train(self):
        cfg = self.cfg
        obs, _ = self.env.reset(seed=cfg.seed)
        self.obs_rms.update(np.array([obs]))
        obs_norm = self.obs_rms.normalize(obs)
        ep_reward = 0.0
        ep_steps = 0
        rows = []
        episode_idx = 0
        actor_loss_value = 0.0
        critic_loss_value = 0.0
        act_dim = self.env.action_space.shape[0]

        for step in range(cfg.total_timesteps):
            if step < cfg.learning_starts:
                action = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
            else:
                x = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.inference_mode():
                    action = self.actor(x).cpu().numpy().flatten().astype(np.float32)
                noise = np.random.normal(0.0, cfg.expl_noise, size=act_dim).astype(np.float32)
                action = np.clip(action + noise, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            dead = float(terminated)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            self.obs_rms.update(np.array([next_obs]))
            next_obs_norm = self.obs_rms.normalize(next_obs)
            self.replay.add(obs_norm, action, reward, next_obs_norm, dead)
            ep_reward += float(reward)
            ep_steps += 1

            if self.replay.size >= max(cfg.batch_size, cfg.learning_starts):
                batch_obs, batch_act, batch_rew, batch_next_obs, batch_dead = self.replay.sample(cfg.batch_size, self.device)
                with torch.no_grad():
                    noise = (torch.randn_like(batch_act) * cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
                    next_act = (self.actor_target(batch_next_obs) + noise).clamp(-1.0, 1.0)
                    q1_t, q2_t = self.critic_target(batch_next_obs, next_act)
                    q_t = batch_rew + cfg.gamma * (1.0 - batch_dead) * torch.min(q1_t, q2_t)
                q1, q2 = self.critic(batch_obs, batch_act)
                critic_loss = ((q1 - q_t) ** 2).mean() + ((q2 - q_t) ** 2).mean()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()
                critic_loss_value = float(critic_loss.item())

                if step % cfg.policy_freq == 0:
                    actor_loss = -self.critic.q1_only(batch_obs, self.actor(batch_obs)).mean()
                    self.actor_optimizer.zero_grad()
                    actor_loss.backward()
                    self.actor_optimizer.step()
                    actor_loss_value = float(actor_loss.item())
                    with torch.no_grad():
                        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                            target_param.data.mul_(1.0 - cfg.tau).add_(cfg.tau * param.data)
                        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                            target_param.data.mul_(1.0 - cfg.tau).add_(cfg.tau * param.data)

            obs_norm = next_obs_norm
            if terminated or truncated:
                episode_idx += 1
                rows.append({
                    'episode': episode_idx,
                    'reward': ep_reward,
                    'steps': ep_steps,
                    'is_success': int(info.get('is_success', 0)),
                    'is_collision': int(info.get('is_collision', 0)),
                    'risk': float(info.get('risk', 0.0)),
                    'min_sep': float(info.get('min_sep', np.nan)),
                    'actor_loss': actor_loss_value,
                    'critic_loss': critic_loss_value,
                })
                obs, _ = self.env.reset()
                self.obs_rms.update(np.array([obs]))
                obs_norm = self.obs_rms.normalize(obs)
                ep_reward = 0.0
                ep_steps = 0

        return rows

    def make_policy(self):
        return TD3Policy(self)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'obs_rms': self.obs_rms.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        if 'actor_target' in ckpt:
            self.actor_target.load_state_dict(ckpt['actor_target'])
        else:
            self.actor_target.load_state_dict(ckpt['actor'])
        if 'critic_target' in ckpt:
            self.critic_target.load_state_dict(ckpt['critic_target'])
        else:
            self.critic_target.load_state_dict(ckpt['critic'])
        if 'obs_rms' in ckpt:
            self.obs_rms.load_state_dict(ckpt['obs_rms'])
