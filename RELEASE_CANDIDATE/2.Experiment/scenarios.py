from __future__ import annotations

from dataclasses import replace

import numpy as np

try:
    from .config import EnvConfig
    from .base_scenarios import build_env_config
except ImportError:
    from config import EnvConfig
    from base_scenarios import build_env_config


def _point_segment_distance(point, start, end):
    point = np.asarray(point, dtype=np.float32)
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    segment = end - start
    denominator = float(np.dot(segment, segment))
    if denominator <= 1e-9:
        return float(np.linalg.norm(point - start))
    ratio = float(np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0))
    projection = start + ratio * segment
    return float(np.linalg.norm(point - projection))


def _validate_procedure_clearance(cfg):
    points = [np.asarray(point, dtype=np.float32) for point in (cfg.corridor_centerline or [])]
    if len(points) < 2:
        return
    for segment_index, (start, end) in enumerate(zip(points[:-1], points[1:])):
        for ox, oy, radius in cfg.custom_static_nfz or []:
            clearance = _point_segment_distance((ox, oy), start, end) - float(radius)
            if clearance + 1e-6 < float(cfg.obstacle_clearance):
                raise ValueError(
                    f"Procedure segment {segment_index} has {clearance:.1f} m static clearance; "
                    f"required {cfg.obstacle_clearance:.1f} m"
                )


def build_env_config(
    base: EnvConfig | None = None,
    scenario: str = "default",
    level: str = "medium",
):
    cfg = build_env_config(replace(base or EnvConfig()), scenario, level)
    scenario_key = scenario.lower()
    level_index = {"low": 0, "medium": 1, "high": 2}[level.lower()]

    if scenario_key in {"corridor_intersection", "corridor", "intersection"}:
        center = cfg.map_size / 2.0
        clearance_buffer = 300.0
        adjusted = []
        for ox, oy, radius in cfg.custom_static_nfz:
            x_sign = -1.0 if ox < center else 1.0
            y_sign = -1.0 if oy < center else 1.0
            shift = float(radius) + float(cfg.obstacle_clearance) + clearance_buffer
            adjusted.append((center + x_sign * shift, center + y_sign * shift, radius))
        cfg.custom_static_nfz = adjusted
        cfg.terminal_target_step = (190, 210, 230)[level_index]

    if scenario_key in {"dynamic_conflict", "dynamic", "conflict"}:
        cfg.max_steps = 500

    if scenario_key in {"vertiport_arrival_departure", "vertiport", "arrival_departure"}:
        start = tuple(cfg.start_override)
        goal = tuple(cfg.goal_override)
        gate = tuple(cfg.terminal_entry_gate[:2])
        cfg.corridor_centerline = [
            start,
            (5000.0, 11000.0),
            (7600.0, 8000.0),
            (11500.0, 5500.0),
            gate,
            goal,
        ]
        cfg.terminal_target_step = (320, 350, 380)[level_index]
        cfg.max_steps = 500

    _validate_procedure_clearance(cfg)
    return cfg
