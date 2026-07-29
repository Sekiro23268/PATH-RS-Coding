from __future__ import annotations

from collections import deque
import os

import numpy as np
import torch
import torch.optim as optim

try:
    from .networks import RecurrentPhaseActorCritic
    from .pathrs import ReferenceController, compose_reference_residual
    from .utils import RunningMeanStd, set_seed
except ImportError:
    from networks import RecurrentPhaseActorCritic
    from pathrs import ReferenceController, compose_reference_residual
    from utils import RunningMeanStd, set_seed


class HistoryWindow:
    def __init__(self, length, obs_dim):
        self.length = int(length)
        self.obs_dim = int(obs_dim)
        self.values = deque(maxlen=self.length)

    def reset(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        self.values.clear()
        for _ in range(self.length):
            self.values.append(observation.copy())

    def append(self, observation):
        self.values.append(np.asarray(observation, dtype=np.float32).copy())

    def array(self):
        return np.stack(self.values, axis=0).astype(np.float32)


class PhasePolicyRuntime:
    def __init__(self, agent, obs_rms, history_length, device):
        self.agent = agent
        self.obs_rms = obs_rms
        self.device = torch.device(device)
        self.history = HistoryWindow(history_length, obs_rms.mean.shape[0])
        self.last_step = None
        self.last_env_id = None

    def reset(self, observation):
        self.history.reset(np.asarray(observation, dtype=np.float32))
        self.last_step = 0

    def act(
        self,
        env,
        observation,
        phase_index,
        use_memory=True,
        actor_phase_index=None,
    ):
        env_id = id(env)
        if self.last_env_id != env_id or self.last_step is None or env.step_count <= self.last_step:
            self.last_env_id = env_id
            self.reset(observation)
        else:
            self.history.append(np.asarray(observation, dtype=np.float32))
        if use_memory:
            sequence_np = self.obs_rms.normalize(self.history.array())
        else:
            current = self.obs_rms.normalize(np.asarray(observation, dtype=np.float32))
            sequence_np = np.repeat(current[None, :], self.history.length, axis=0)
        sequence = torch.as_tensor(sequence_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        phase = torch.as_tensor([int(phase_index)], dtype=torch.long, device=self.device)
        actor_phase = phase if actor_phase_index is None else torch.as_tensor(
            [int(actor_phase_index)], dtype=torch.long, device=self.device
        )
        with torch.inference_mode():
            features = self.agent.encode(sequence, phase)
            mean = self.agent.actor_mean(features, actor_phase)
        self.last_step = int(env.step_count)
        return torch.tanh(mean).cpu().numpy().flatten().astype(np.float32)


class PhasePPOTrainer:
    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = torch.device(cfg.device)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.agent = RecurrentPhaseActorCritic(
            obs_dim,
            act_dim,
            hidden_size=cfg.hidden_size,
            recurrent_hidden_size=cfg.recurrent_hidden_size,
            phase_count=cfg.phase_count,
            shared_policy_head=cfg.shared_policy_head,
            use_phase_context=cfg.use_phase_context,
            phase_observation_start=getattr(env, "phase_observation_start", None),
        ).to(self.device)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,))
        self.reference_controller = ReferenceController(
            env,
            phase_aware_control=cfg.phase_aware_control,
        )

    def train(self):
        cfg = self.cfg
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.shape[0]
        history_length = int(cfg.history_length)
        num_updates = max(1, cfg.total_timesteps // cfg.num_steps)

        seq_buf = torch.zeros((cfg.num_steps, history_length, obs_dim), device=self.device)
        act_buf = torch.zeros((cfg.num_steps, act_dim), device=self.device)
        logp_buf = torch.zeros(cfg.num_steps, device=self.device)
        rew_buf = torch.zeros(cfg.num_steps, device=self.device)
        val_buf = torch.zeros(cfg.num_steps, device=self.device)
        done_buf = torch.zeros(cfg.num_steps, device=self.device)
        phase_buf = torch.zeros(cfg.num_steps, dtype=torch.long, device=self.device)
        previous_phase_buf = torch.zeros(cfg.num_steps, dtype=torch.long, device=self.device)
        switch_buf = torch.zeros(cfg.num_steps, dtype=torch.bool, device=self.device)

        rows = []
        obs, _ = self.env.reset(seed=cfg.seed)
        self.obs_rms.update(np.asarray([obs], dtype=np.float32))
        history = HistoryWindow(history_length, obs_dim)
        history.reset(obs)
        episode_reward = 0.0
        episode_steps = 0
        episode_index = 0
        previous_phase = int(self.env.phase_index)
        just_reset = True

        for update in range(num_updates):
            for step in range(cfg.num_steps):
                phase_index = int(self.env.phase_index)
                sequence_np = self.obs_rms.normalize(history.array())
                sequence = torch.as_tensor(sequence_np, dtype=torch.float32, device=self.device).unsqueeze(0)
                phase = torch.as_tensor([phase_index], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    action, logp, _, value, _ = self.agent.get_action_and_value(sequence, phase)
                action_np = torch.tanh(action).cpu().numpy().flatten().astype(np.float32)

                seq_buf[step] = sequence[0]
                act_buf[step] = action.flatten()
                logp_buf[step] = logp.flatten()[0]
                val_buf[step] = value.flatten()[0]
                phase_buf[step] = phase_index
                previous_phase_buf[step] = previous_phase
                switch_buf[step] = (not just_reset) and phase_index != previous_phase

                reference = self.reference_controller.act()
                executed_action = compose_reference_residual(
                    reference,
                    action_np,
                    phase_index,
                    cfg,
                    phase_aware_control=cfg.phase_aware_control,
                )
                next_obs, reward, terminated, truncated, info = self.env.step(executed_action)
                done = bool(terminated or truncated)
                rew_buf[step] = float(reward)
                done_buf[step] = float(done)
                episode_reward += float(reward)
                episode_steps += 1

                self.obs_rms.update(np.asarray([next_obs], dtype=np.float32))
                previous_phase = phase_index
                just_reset = False

                if done:
                    episode_index += 1
                    rows.append({
                        "update": update + 1,
                        "episode": episode_index,
                        "reward": episode_reward,
                        "steps": episode_steps,
                        "is_success": int(info.get("is_success", 0)),
                        "is_collision": int(info.get("is_collision", 0)),
                        "risk": float(info.get("risk", 0.0)),
                        "min_intruder_sep": float(info.get("min_intruder_sep", np.nan)),
                    })
                    obs, _ = self.env.reset()
                    self.obs_rms.update(np.asarray([obs], dtype=np.float32))
                    history.reset(obs)
                    episode_reward = 0.0
                    episode_steps = 0
                    previous_phase = int(self.env.phase_index)
                    just_reset = True
                else:
                    history.append(next_obs)

            with torch.inference_mode():
                next_sequence = torch.as_tensor(
                    self.obs_rms.normalize(history.array()),
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(0)
                next_phase = torch.as_tensor(
                    [int(self.env.phase_index)], dtype=torch.long, device=self.device
                )
                next_value = self.agent.get_value(next_sequence, next_phase).flatten()[0]

            advantages = torch.zeros_like(rew_buf)
            last_advantage = torch.tensor(0.0, device=self.device)
            for t in reversed(range(cfg.num_steps)):
                next_nonterminal = 1.0 - done_buf[t]
                following_value = next_value if t == cfg.num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * following_value * next_nonterminal - val_buf[t]
                last_advantage = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_advantage
                advantages[t] = last_advantage
            returns = advantages + val_buf

            indices = np.arange(cfg.num_steps)
            for _ in range(cfg.num_epochs):
                np.random.shuffle(indices)
                for start in range(0, cfg.num_steps, cfg.minibatch_size):
                    mb = indices[start:start + cfg.minibatch_size]
                    _, new_logp, entropy, new_value, features = self.agent.get_action_and_value(
                        seq_buf[mb], phase_buf[mb], act_buf[mb]
                    )
                    logratio = new_logp - logp_buf[mb]
                    ratio = torch.exp(logratio)
                    mb_advantage = advantages[mb]
                    mb_advantage = (mb_advantage - mb_advantage.mean()) / (mb_advantage.std() + 1e-8)
                    policy_loss = torch.max(
                        -mb_advantage * ratio,
                        -mb_advantage * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()
                    value_loss = 0.5 * ((new_value.flatten() - returns[mb]) ** 2).mean()

                    switch_loss = torch.tensor(0.0, device=self.device)
                    switch_mask = switch_buf[mb]
                    if len(self.agent.actor_heads) > 1 and torch.any(switch_mask):
                        selected_features = features[switch_mask]
                        current_phases = phase_buf[mb][switch_mask]
                        previous_phases = previous_phase_buf[mb][switch_mask]
                        all_means = torch.stack(
                            [head(selected_features) for head in self.agent.actor_heads], dim=1
                        )
                        gather_shape = (-1, 1, act_dim)
                        current_mean = all_means.gather(
                            1, current_phases.view(-1, 1, 1).expand(*gather_shape)
                        ).squeeze(1)
                        previous_mean = all_means.gather(
                            1, previous_phases.view(-1, 1, 1).expand(*gather_shape)
                        ).squeeze(1)
                        switch_loss = ((current_mean - previous_mean) ** 2).mean()

                    loss = (
                        policy_loss
                        - cfg.ent_coef * entropy.mean()
                        + cfg.vf_coef * value_loss
                        + cfg.switch_loss_coef * switch_loss
                    )
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()
        return rows

    def make_runtime(self):
        return PhasePolicyRuntime(
            self.agent,
            self.obs_rms,
            self.cfg.history_length,
            self.device,
        )

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "agent": self.agent.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.agent.load_state_dict(checkpoint["agent"], strict=False)
        self.obs_rms.load_state_dict(checkpoint["obs_rms"])
