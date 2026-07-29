from __future__ import annotations

from dataclasses import replace

import numpy as np

try:
    from .config import EnvConfig
    from .environment import CommunicationAwareAirspaceEnv
    from .scenarios import build_env_config
except ImportError:
    from config import EnvConfig
    from environment import CommunicationAwareAirspaceEnv
    from scenarios import build_env_config


DEFAULT_CURRICULUM_V11 = [
    [
        ("default", "medium"),
        ("urban_canyon", "low"),
        ("dense_obstacle", "low"),
        ("dynamic_conflict", "low"),
    ],
    [
        ("urban_canyon", "medium"),
        ("dense_obstacle", "medium"),
        ("dynamic_conflict", "medium"),
        ("uncertain_prediction", "medium"),
    ],
    [
        ("corridor_intersection", "medium"),
        ("vertiport_arrival_departure", "medium"),
        ("dynamic_conflict", "medium"),
        ("corridor_intersection", "medium"),
        ("vertiport_arrival_departure", "medium"),
        ("uncertain_prediction", "high"),
    ],
]


class CurriculumAirspaceEnv:
    def __init__(
        self,
        base_cfg: EnvConfig | None = None,
        stages=None,
        stage_episodes=200,
        base_seed=1,
        communication_augmentation=True,
    ):
        self.base_cfg = replace(base_cfg or EnvConfig())
        self.stages = stages or DEFAULT_CURRICULUM_V11
        self.stage_episodes = max(int(stage_episodes), 1)
        self.base_seed = int(base_seed)
        self.communication_augmentation = bool(communication_augmentation)
        self.reset_count = 0
        self.rng = np.random.default_rng(self.base_seed + 8101)
        self.current_stage_idx = 0
        self.current_scenario = ("default", "medium")
        initial_cfg = build_env_config(self.base_cfg, "default", "medium")
        self._env = CommunicationAwareAirspaceEnv(initial_cfg, use_pbrs=True, use_fluid=True)
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space

    def _select_scenario(self):
        stage_index = min(self.reset_count // self.stage_episodes, len(self.stages) - 1)
        stage = self.stages[stage_index]
        scenario_index = self.reset_count % len(stage)
        self.current_stage_idx = stage_index
        self.current_scenario = stage[scenario_index]
        return self.current_scenario

    def _apply_communication_profile(self, cfg):
        if not self.communication_augmentation or self.current_stage_idx == 0:
            cfg.communication_delay_steps = 0
            cfg.packet_loss_rate = 0.0
            return
        profiles = [(0, 0.0), (1, 0.1), (3, 0.2)]
        delay, loss = profiles[int(self.rng.integers(0, len(profiles)))]
        cfg.communication_delay_steps = delay
        cfg.packet_loss_rate = loss

    def reset(self, seed=None):
        scenario, level = self._select_scenario()
        cfg = build_env_config(self.base_cfg, scenario, level)
        self._apply_communication_profile(cfg)
        self._env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space
        episode_seed = self.base_seed + self.reset_count if seed is None else int(seed)
        self.reset_count += 1
        return self._env.reset(seed=episode_seed)

    def step(self, action):
        return self._env.step(action)

    def __getattr__(self, name):
        return getattr(self._env, name)
