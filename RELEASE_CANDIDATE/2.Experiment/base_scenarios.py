from dataclasses import replace

import numpy as np

try:
    from .base_config import EnvConfig
except ImportError:
    from base_config import EnvConfig


LEVEL_INDEX = {
    "low": 0,
    "medium": 1,
    "high": 2,
}


def _set_counts(cfg: EnvConfig, static_nfz: int, static_threats: int, dyn_nfz: int, dyn_threats: int):
    cfg.num_static_nfz = static_nfz
    cfg.num_static_threats = static_threats
    cfg.num_dyn_nfz = dyn_nfz
    cfg.num_dyn_threats = dyn_threats


def _dynamic_spec(start, end, radius, speed, phase_offset=0.0):
    return {
        "start": tuple(start),
        "end": tuple(end),
        "radius": float(radius),
        "speed": float(speed),
        "phase_offset": float(phase_offset),
    }


def _validate_custom_layout(cfg: EnvConfig):
    static_nfz = [tuple(item) for item in cfg.custom_static_nfz]
    checks = []
    if cfg.start_override is not None:
        checks.append(("start", np.asarray(cfg.start_override, dtype=np.float32), 0.0))
    if cfg.goal_override is not None:
        checks.append(("goal", np.asarray(cfg.goal_override, dtype=np.float32), float(cfg.goal_tolerance)))
    if cfg.terminal_entry_gate is not None:
        checks.append(("gate", np.asarray(cfg.terminal_entry_gate[:2], dtype=np.float32), float(cfg.terminal_entry_gate[2])))
    if cfg.terminal_zone is not None:
        checks.append(("terminal_zone", np.asarray(cfg.terminal_zone[:2], dtype=np.float32), float(cfg.terminal_zone[2])))
    for name, point, radius in checks:
        for ox, oy, obs_radius in static_nfz:
            margin = obs_radius + radius
            if float(np.linalg.norm(point - np.array([ox, oy], dtype=np.float32))) <= margin:
                raise ValueError(f"Invalid layout: {name} overlaps a static NFZ at {(ox, oy, obs_radius)}")
    for idx, point in enumerate(cfg.corridor_centerline or []):
        point_arr = np.asarray(point, dtype=np.float32)
        for ox, oy, obs_radius in static_nfz:
            if float(np.linalg.norm(point_arr - np.array([ox, oy], dtype=np.float32))) <= obs_radius:
                raise ValueError(f"Invalid layout: corridor point {idx} lies inside static NFZ {(ox, oy, obs_radius)}")


def build_env_config(base: EnvConfig | None = None, scenario: str = "default", level: str = "medium") -> EnvConfig:
    cfg = replace(base or EnvConfig())
    scenario = scenario.lower()
    level = level.lower()
    if level not in LEVEL_INDEX:
        raise ValueError(f"Unsupported level: {level}")
    idx = LEVEL_INDEX[level]
    cfg.scenario_name = f"{scenario}_{level}"

    if scenario in {"default", "main"}:
        return cfg

    if scenario in {"urban_canyon", "urban"}:
        static_sets = [(5, 2), (6, 3), (7, 4)]
        dyn_sets = [(1, 1), (1, 1), (2, 1)]
        static_nfz, static_threats = static_sets[idx]
        dyn_nfz, dyn_threats = dyn_sets[idx]
        _set_counts(cfg, static_nfz, static_threats, dyn_nfz, dyn_threats)
        cfg.start_goal_min_dist = 15500.0
        cfg.obstacle_clearance = 1000.0
        cfg.route_grid_size = 48
        return cfg

    if scenario in {"dense_obstacle", "obstacle_density", "dense"}:
        static_sets = [(4, 2), (6, 3), (8, 4)]
        dyn_sets = [(1, 1), (1, 1), (2, 2)]
        static_nfz, static_threats = static_sets[idx]
        dyn_nfz, dyn_threats = dyn_sets[idx]
        _set_counts(cfg, static_nfz, static_threats, dyn_nfz, dyn_threats)
        cfg.static_nfz_radius_min = 1700.0
        cfg.static_nfz_radius_max = 2500.0
        cfg.static_threat_radius_min = 2800.0
        cfg.static_threat_radius_max = 3600.0
        cfg.route_grid_size = 52
        return cfg

    if scenario in {"dynamic_conflict", "conflict_frequency", "conflict"}:
        dyn_sets = [(1, 1), (2, 2), (3, 2)]
        speed_scales = [1.0, 1.2, 1.4]
        dyn_nfz, dyn_threats = dyn_sets[idx]
        _set_counts(cfg, cfg.num_static_nfz, cfg.num_static_threats, dyn_nfz, dyn_threats)
        scale = speed_scales[idx]
        cfg.dyn_nfz_speed_min *= scale
        cfg.dyn_nfz_speed_max *= scale
        cfg.dyn_threat_speed_min *= scale
        cfg.dyn_threat_speed_max *= scale
        cfg.risk_distance_scale = 800.0
        return cfg

    if scenario in {"uncertain_prediction", "prediction_uncertainty", "uncertain"}:
        noise_levels = [50.0, 150.0, 300.0]
        sigma_scales = [1.0, 1.5, 2.0]
        cfg.prediction_noise_std = noise_levels[idx]
        cfg.risk_sigma_scale = sigma_scales[idx]
        return cfg

    if scenario in {"corridor_intersection", "corridor", "intersection"}:
        center = cfg.map_size / 2.0
        block_shift = [3800.0, 3400.0, 3000.0][idx]
        block_radius = [2300.0, 2500.0, 2700.0][idx]
        dyn_radius = [850.0, 950.0, 1050.0][idx]
        dyn_speed = [65.0, 80.0, 95.0][idx]
        cfg.layout_mode = "custom"
        cfg.start_override = (2500.0, center)
        cfg.goal_override = (cfg.map_size - 2500.0, center)
        cfg.start_goal_min_dist = 14000.0
        cfg.obstacle_clearance = 1200.0
        cfg.route_grid_size = 56
        cfg.custom_static_nfz = [
            (center - block_shift, center - block_shift, block_radius),
            (center + block_shift, center - block_shift, block_radius),
            (center - block_shift, center + block_shift, block_radius),
            (center + block_shift, center + block_shift, block_radius),
        ]
        cfg.custom_static_threats = [
            (center, center, 1850.0 + 200.0 * idx),
        ]
        cfg.custom_dyn_nfz = [
            _dynamic_spec((center, 2600.0), (center, cfg.map_size - 2600.0), dyn_radius, dyn_speed, 0.0),
            _dynamic_spec((center, cfg.map_size - 2600.0), (center, 2600.0), dyn_radius, dyn_speed, 0.6),
        ]
        cfg.custom_dyn_threats = [
            _dynamic_spec((center - 1800.0, cfg.map_size - 3000.0), (center + 1800.0, 3000.0), 1800.0, dyn_speed + 10.0, 0.25),
        ]
        if idx == 2:
            cfg.custom_dyn_nfz.append(
                _dynamic_spec((center - 2200.0, 3200.0), (center + 2200.0, cfg.map_size - 3200.0), dyn_radius, dyn_speed + 10.0, 0.35)
            )
        cfg.corridor_centerline = [
            (2500.0, center),
            (center, center),
            (cfg.map_size - 2500.0, center),
        ]
        cfg.terminal_zone = (cfg.map_size - 2500.0, center, 1200.0)
        cfg.terminal_entry_gate = (cfg.map_size - 4200.0, center, 1200.0)
        cfg.terminal_target_step = [150, 160, 175][idx]
        cfg.terminal_tolerance_steps = 18
        _validate_custom_layout(cfg)
        return cfg

    if scenario in {"vertiport_arrival_departure", "vertiport", "arrival_departure"}:
        goal = (cfg.map_size - 2800.0, 3200.0)
        start = (3200.0, cfg.map_size - 3200.0)
        dyn_speed = [60.0, 75.0, 90.0][idx]
        dyn_radius = [800.0, 900.0, 1000.0][idx]
        cfg.layout_mode = "custom"
        cfg.start_override = start
        cfg.goal_override = goal
        cfg.start_goal_min_dist = 15000.0
        cfg.route_grid_size = 58
        cfg.obstacle_clearance = 1100.0
        cfg.prediction_noise_std = max(cfg.prediction_noise_std, [50.0, 100.0, 180.0][idx])
        cfg.custom_static_nfz = [
            (7600.0, 15600.0, 1400.0),
            (10200.0, 10400.0, 1700.0),
            (14600.0, 7600.0, 1100.0 + 100.0 * idx),
            (13000.0, 2600.0, 1200.0),
        ]
        if idx == 2:
            cfg.custom_static_nfz.append((7600.0, 12600.0, 1200.0))
            cfg.custom_static_nfz.append((17600.0, 6800.0, 900.0))
        cfg.custom_static_threats = [
            (16600.0, 5200.0, 1800.0 + 120.0 * idx),
        ]
        cfg.custom_dyn_nfz = [
            _dynamic_spec((goal[0] - 300.0, goal[1] + 500.0), (10400.0, 11200.0), dyn_radius, dyn_speed, 0.15),
            _dynamic_spec((goal[0] - 1200.0, goal[1] + 1700.0), (11800.0, 13800.0), dyn_radius, dyn_speed + 8.0, 0.65),
        ]
        cfg.custom_dyn_threats = [
            _dynamic_spec((7600.0, 6400.0), (goal[0] - 1200.0, goal[1] + 1400.0), 1800.0, dyn_speed + 12.0, 0.4),
        ]
        if idx == 2:
            cfg.custom_dyn_threats.append(
                _dynamic_spec((9800.0, 15600.0), (goal[0] - 900.0, goal[1] + 1800.0), 1600.0, dyn_speed + 15.0, 0.1)
            )
        cfg.corridor_centerline = [
            start,
            (6200.0, 14900.0),
            (9200.0, 11800.0),
            (12400.0, 8600.0),
            (15400.0, 5000.0),
            goal,
        ]
        cfg.terminal_zone = (goal[0], goal[1], 1500.0)
        cfg.terminal_entry_gate = (15400.0, 5000.0, 1200.0)
        cfg.terminal_target_step = [240, 255, 270][idx]
        cfg.terminal_tolerance_steps = 20
        _validate_custom_layout(cfg)
        return cfg

    raise ValueError(f"Unsupported scenario: {scenario}")
