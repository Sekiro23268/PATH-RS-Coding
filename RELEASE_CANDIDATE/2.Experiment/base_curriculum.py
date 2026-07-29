from __future__ import annotations

from dataclasses import replace

import numpy as np

try:
    from .base_config import EnvConfig
    from .base_environment import UrbanAirspaceEnv
    from .base_scenarios import build_env_config
except ImportError:
    from base_config import EnvConfig
    from base_environment import UrbanAirspaceEnv
    from base_scenarios import build_env_config


DEFAULT_CURRICULUM = [
    [("default", "medium"), ("urban_canyon", "low"), ("dense_obstacle", "low"), ("dynamic_conflict", "low")],
    [("urban_canyon", "medium"), ("dense_obstacle", "medium"), ("dynamic_conflict", "low"), ("uncertain_prediction", "medium"), ("dynamic_conflict", "medium")],
    [("dynamic_conflict", "medium"), ("corridor_intersection", "medium"), ("dynamic_conflict", "medium"), ("vertiport_arrival_departure", "medium"), ("uncertain_prediction", "high")],
]


class CurriculumAirspaceEnv:
    def __init__(self, base_cfg: EnvConfig | None = None, use_pbrs=True, use_fluid=True, stages=None, stage_episodes=8, base_seed=1):
        self.base_cfg = replace(base_cfg or EnvConfig())
        self.use_pbrs = use_pbrs
        self.use_fluid = use_fluid
        self.stages = stages or DEFAULT_CURRICULUM
        self.stage_episodes = max(int(stage_episodes), 1)
        self.base_seed = int(base_seed)
        self.reset_count = 0
        self.rng = np.random.default_rng(self.base_seed)
        self.current_stage_idx = 0
        self.current_scenario = ("default", "medium")
        self._env = UrbanAirspaceEnv(build_env_config(self.base_cfg, "default", "medium"), use_pbrs=use_pbrs, use_fluid=use_fluid)
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space

    def _select_scenario(self):
        stage_idx = min(self.reset_count // self.stage_episodes, len(self.stages) - 1)
        stage = self.stages[stage_idx]
        scenario_idx = self.reset_count % len(stage)
        self.current_stage_idx = stage_idx
        self.current_scenario = stage[scenario_idx]
        return self.current_scenario

    def reset(self, seed=None):
        scenario, level = self._select_scenario()
        cfg = build_env_config(self.base_cfg, scenario, level)
        self._env = UrbanAirspaceEnv(cfg, use_pbrs=self.use_pbrs, use_fluid=self.use_fluid)
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space
        episode_seed = self.base_seed + self.reset_count if seed is None else int(seed)
        self.reset_count += 1
        return self._env.reset(seed=episode_seed)

    def step(self, action):
        return self._env.step(action)

    def __getattr__(self, name):
        return getattr(self._env, name)
