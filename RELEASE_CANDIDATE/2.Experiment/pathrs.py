from __future__ import annotations

import numpy as np

try:
    from .baselines import orca_inspired_policy, risk_aware_mpc_policy
    from .parameters import private_sequence, private_value
    from .shield_primitives import ShieldedHierarchicalPolicy
    from .strategic import polyline_lookahead, reference_waypoints
    from .utils import angle_wrap
except ImportError:
    from baselines import orca_inspired_policy, risk_aware_mpc_policy
    from parameters import private_sequence, private_value
    from shield_primitives import ShieldedHierarchicalPolicy
    from strategic import polyline_lookahead, reference_waypoints
    from utils import angle_wrap


def _phase_target(planner):
    env = planner.env
    if not env.cfg.corridor_centerline:
        return env.goal_pos.copy()
    phase = int(env.phase_index)
    if phase == 1:
        points = planner._corridor_points(
            until_gate=(env.cfg.terminal_entry_gate is not None and not env.gate_passed)
        )
        return polyline_lookahead(
            points,
            env.pos,
            private_value("shield.phase_reference_lookahead_m"),
        )
    if phase == 2:
        return np.asarray(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
    return env.goal_pos.copy()


def _strategic_clearance(planner):
    return max(
        private_value("shield.strategic_min_clearance_m"),
        float(planner.env.cfg.obstacle_clearance)
        + float(getattr(planner, "strategic_clearance_offset", 0.0)),
    )


def _phase_reference_action(planner):
    env = planner.env
    target = _phase_target(planner)
    needs_recovery = (
        not env.cfg.corridor_centerline
        or env.corridor_deviation(env.pos)
        > private_value("shield.corridor_recovery_threshold_m")
    )
    if needs_recovery:
        recovery = reference_waypoints(
            env,
            target_pos=target,
            clearance=_strategic_clearance(planner),
            smooth=True,
        )
        target = polyline_lookahead(
            recovery, env.pos, private_value("shield.recovery_lookahead_m")
        )

    vector = target - env.pos
    desired_yaw = float(np.arctan2(vector[1], vector[0]))
    yaw_error = angle_wrap(desired_yaw - env.yaw)
    yaw_command = float(np.clip(
        yaw_error / max(env.cfg.max_yaw_rate * env.cfg.dt, 1e-6),
        -1.0,
        1.0,
    ))

    speed_ratio = 1.0
    if env.cfg.terminal_target_step is not None and env.gate_passed:
        remaining_distance = max(
            float(np.linalg.norm(env.goal_pos - env.pos)) - float(env.cfg.goal_tolerance),
            0.0,
        )
        remaining_steps = float(env.cfg.terminal_target_step - env.step_count)
        if remaining_steps > 1.0:
            speed_ratio = float(np.clip(
                remaining_distance / (remaining_steps * env.cfg.uav_speed),
                0.0,
                1.0,
            ))
    speed_command = 2.0 * speed_ratio - 1.0
    return np.array([yaw_command, 0.0, speed_command], dtype=np.float32)


def _global_reference_action(planner):
    env = planner.env
    target = env.goal_pos.copy()
    recovery = reference_waypoints(
        env,
        target_pos=target,
        clearance=_strategic_clearance(planner),
        smooth=True,
    )
    target = polyline_lookahead(
        recovery, env.pos, private_value("shield.recovery_lookahead_m")
    )
    vector = target - env.pos
    desired_yaw = float(np.arctan2(vector[1], vector[0]))
    yaw_error = angle_wrap(desired_yaw - env.yaw)
    yaw_command = float(np.clip(
        yaw_error / max(env.cfg.max_yaw_rate * env.cfg.dt, 1e-6),
        -1.0,
        1.0,
    ))
    return np.array([yaw_command, 0.0, 1.0], dtype=np.float32)


def compose_reference_residual(
    reference,
    residual,
    phase,
    cfg,
    phase_aware_control=True,
):
    reference = np.asarray(reference, dtype=np.float32)
    residual = np.asarray(residual, dtype=np.float32)
    phase = int(phase)
    phase_yaw_scale = (
        private_sequence("shield.phase_yaw_scales")[phase]
        if phase_aware_control else 1.0
    )
    phase_speed_scale = (
        private_sequence("shield.phase_speed_scales")[phase]
        if phase_aware_control else 1.0
    )
    scales = np.array([
        float(cfg.residual_yaw_scale) * phase_yaw_scale,
        float(cfg.residual_vertical_scale),
        float(cfg.residual_speed_scale) * phase_speed_scale,
    ], dtype=np.float32)
    return np.clip(reference + scales * residual, -1.0, 1.0).astype(np.float32)


class ReferenceController(ShieldedHierarchicalPolicy):
    def __init__(self, env, phase_aware_control=True):
        self.env = env
        self.phase_aware_control = bool(phase_aware_control)
        self.use_reference = True
        self.use_risk = True
        self.use_feasibility = True
        self.strategic_clearance_offset = 0.0
        self._release_delay_cache_key = None
        self._release_delay_cache_value = 0.0

    def act(self):
        if self.phase_aware_control:
            return _phase_reference_action(self)
        return _global_reference_action(self)


class PATHRSPolicy(ShieldedHierarchicalPolicy):
    def __init__(
        self,
        env,
        phase_runtime,
        use_memory=True,
        use_phase_heads=True,
        use_phase_control=True,
        use_hard_shield=True,
        use_aoi_margin=True,
        prefer_fast_safe_actions=None,
        route_efficiency_blend=None,
        strategic_clearance_offset=None,
    ):
        super().__init__(
            env,
            phase_runtime.agent,
            phase_runtime.obs_rms,
            use_reference=True,
            use_risk=True,
            use_feasibility=True,
        )
        self.phase_runtime = phase_runtime
        self.use_memory = bool(use_memory)
        self.use_phase_heads = bool(use_phase_heads)
        self.use_phase_control = bool(use_phase_control)
        self.use_hard_shield = bool(use_hard_shield)
        self.use_aoi_margin = bool(use_aoi_margin)
        self.prefer_fast_safe_actions = bool(
            private_value("shield.prefer_fast_safe_actions", bool)
            if prefer_fast_safe_actions is None else prefer_fast_safe_actions
        )
        if route_efficiency_blend is None:
            route_efficiency_blend = private_value("shield.route_efficiency_blend")
        self.route_efficiency_blend = float(
            np.clip(route_efficiency_blend, 0.0, 1.0)
        )
        self.strategic_clearance_offset = float(
            private_value("shield.strategic_clearance_offset")
            if strategic_clearance_offset is None else strategic_clearance_offset
        )
        self._emergency_active = False
        self._emergency_release_count = 0
        self._last_step = None
        self.last_selected_source = "uninitialized"

    def _phase_target(self):
        if not self.use_phase_control:
            return self.env.goal_pos.copy()
        return _phase_target(self)

    def _phase_reference_action(self):
        if not self.use_phase_control:
            return _global_reference_action(self)
        return _phase_reference_action(self)

    def _in_conflict_clearance_mode(self):
        snapshot = self._dynamic_snapshot()
        if snapshot["count"] == 0:
            return False
        return bool(
            snapshot["nearest_sep"] < private_value("shield.conflict_separation_m")
            or snapshot["close_count"]
            >= private_value("shield.conflict_object_count", int)
            or self._stagnation_level()
            > private_value("shield.stagnation_threshold")
        )

    def _estimated_dynamic_pos(self, obj, future_steps):
        age = float(getattr(self.env, "communication_aoi_steps", 0))
        elapsed = (age + float(future_steps)) * self.env.cfg.dt
        start = np.asarray(obj.get("start", obj["pos"]), dtype=np.float32)
        end = np.asarray(obj.get("end", obj["pos"]), dtype=np.float32)
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= 1e-6:
            return start.copy()
        direction = segment / length
        observed = np.asarray(obj["pos"], dtype=np.float32)
        coordinate = float(np.clip(np.dot(observed - start, direction), 0.0, length))
        velocity = np.asarray(obj.get("vel", np.zeros(2)), dtype=np.float32)
        signed_speed = float(np.dot(velocity, direction))
        if abs(signed_speed) <= 1e-6:
            signed_speed = float(obj.get("speed", 0.0))
        unfolded = coordinate + signed_speed * elapsed
        reflected = unfolded % (2.0 * length)
        if reflected > length:
            reflected = 2.0 * length - reflected
        return (start + reflected * direction).astype(np.float32)

    def _uncertainty_margin(self):
        age = (
            float(getattr(self.env, "communication_aoi_steps", 0))
            if self.use_aoi_margin
            else 0.0
        )
        sensor = max(
            float(self.env.cfg.sensor_error_bound),
            private_value("shield.sensor_noise_multiplier")
            * float(getattr(self.env.cfg, "prediction_noise_std", 0.0)),
        )
        velocity_error = float(self.env.cfg.aoi_velocity_error_bound)
        age_margin = min(
            velocity_error * age * self.env.cfg.dt,
            float(self.env.cfg.max_aoi_uncertainty),
        )
        return sensor + age_margin

    def _lookahead_metrics(self, action):
        phase = int(getattr(self.env, "phase_index", 0))
        phase_horizons = private_sequence("shield.phase_lookahead_steps", int)
        horizon_steps = phase_horizons[phase]
        if self._emergency_active:
            horizon_steps = max(horizon_steps, phase_horizons[0])
        all_dyn = self.env.get_dynamic_obstacles(observed=True) + self.env.get_dynamic_threats(observed=True)
        intruders = self.env.get_dynamic_obstacles(observed=True)
        risk = 0.0
        min_sep = 1e9
        min_static = 1e9
        min_boundary = 1e9
        hard_min_sep = 1e9
        hard_min_static = 1e9
        hard_min_boundary = 1e9
        corridor_deviation = 0.0
        gate_distance = 0.0
        final_gate_distance = current_gate_distance = self._current_gate_distance()
        gate_seen = False
        final_pos = self.env.pos.copy()
        final_speed = float(self.env.current_speed)
        current_goal_distance = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        procedure_points = self._corridor_points(
            until_gate=(self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed)
        )
        current_procedure_remaining = self._polyline_remaining_distance(procedure_points, self.env.pos)

        pos = self.env.pos.copy()
        yaw = float(self.env.yaw)
        hard_horizon_steps = min(
            int(self.env.cfg.hard_safety_horizon_steps),
            horizon_steps,
        )
        dynamic_horizon = int(self.env.cfg.hard_dynamic_horizon_steps)
        if phase == 1:
            dynamic_horizon = int(self.env.cfg.corridor_hard_dynamic_horizon_steps)
        if phase in (2, 3):
            dynamic_horizon = int(self.env.cfg.terminal_hard_dynamic_horizon_steps)
        hard_dynamic_horizon_steps = min(dynamic_horizon, horizon_steps)
        min_speed_scale = float(getattr(self.env.cfg, "min_speed_scale", 0.7))
        speed_scale = min_speed_scale + (1.0 - min_speed_scale) * (float(action[2]) + 1.0) / 2.0
        speed = float(self.env.cfg.uav_speed * speed_scale)
        yaw = float(yaw + float(action[0]) * self.env.cfg.max_yaw_rate * self.env.cfg.dt)
        for step in range(1, horizon_steps + 1):
            pos = pos + np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32) * speed * self.env.cfg.dt
            final_pos = pos
            final_speed = speed
            min_static = min(min_static, self._static_clearance(pos))
            min_boundary = min(min_boundary, self._boundary_clearance(pos))
            if step <= hard_horizon_steps:
                hard_min_static = min(hard_min_static, self._static_clearance(pos))
                hard_min_boundary = min(hard_min_boundary, self._boundary_clearance(pos))
            corridor_deviation += self.env.corridor_deviation(pos)
            if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
                gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
                distance = float(np.linalg.norm(pos - gate))
                final_gate_distance = distance
                gate_distance = distance if not gate_seen else min(gate_distance, distance)
                gate_seen = True
            for obj in intruders:
                separation = float(np.linalg.norm(self._estimated_dynamic_pos(obj, step) - pos) - obj["radius"])
                min_sep = min(min_sep, separation)
                if step <= hard_dynamic_horizon_steps:
                    hard_min_sep = min(hard_min_sep, separation)
            for obj in all_dyn:
                separation = float(np.linalg.norm(self._estimated_dynamic_pos(obj, step) - pos) - obj["radius"])
                sigma = self.env.cfg.risk_sigma_scale * max(
                    private_value("shield.risk_sigma_floor_m"),
                    private_value("shield.risk_sigma_speed_scale") * obj["speed"],
                )
                risk += float(np.exp(-(max(separation, 0.0) ** 2) / (2.0 * sigma ** 2)))

        corridor_deviation /= max(horizon_steps, 1)
        risk /= max(len(all_dyn) * horizon_steps, 1)
        goal_progress = current_goal_distance - float(np.linalg.norm(self.env.goal_pos - final_pos))
        final_procedure_remaining = self._polyline_remaining_distance(procedure_points, final_pos)
        slot_error = 0.0
        if self.env.cfg.terminal_target_step is not None:
            remaining = max(
                self._procedure_remaining_distance(final_pos) - self.env.cfg.goal_tolerance,
                0.0,
            )
            eta = self.env.step_count + horizon_steps + remaining / max(self.env.cfg.uav_speed, 1.0)
            slot_error = abs(eta - self.env.cfg.terminal_target_step) / max(
                float(self.env.cfg.terminal_tolerance_steps), 1.0
            )
        robust_sep = min_sep - self._uncertainty_margin()
        hard_robust_sep = hard_min_sep - self._uncertainty_margin()
        return {
            "risk": float(risk),
            "min_sep": float(min_sep),
            "robust_min_sep": float(robust_sep),
            "hard_robust_min_sep": float(hard_robust_sep),
            "min_static_clearance": float(min_static),
            "hard_min_static_clearance": float(hard_min_static),
            "min_boundary_clearance": float(min_boundary),
            "hard_min_boundary_clearance": float(hard_min_boundary),
            "mean_corridor_dev": float(corridor_deviation),
            "gate_dist": float(gate_distance) if gate_seen else 0.0,
            "final_gate_dist": float(final_gate_distance) if gate_seen else 0.0,
            "gate_crossed_predicted": bool(
                gate_seen and gate_distance <= float(self.env.cfg.terminal_entry_gate[2])
            ),
            "gate_progress": float(current_gate_distance - gate_distance) if gate_seen else 0.0,
            "slot_error": float(slot_error),
            "goal_progress": float(goal_progress),
            "procedure_progress": float(current_procedure_remaining - final_procedure_remaining),
            "final_pos": final_pos,
            "horizon_steps": horizon_steps,
            "hard_horizon_steps": hard_horizon_steps,
            "hard_dynamic_horizon_steps": hard_dynamic_horizon_steps,
        }

    def _predicted_dynamic_positions(self, obj, future_steps):
        future_steps = np.asarray(future_steps, dtype=np.float32)
        age = float(getattr(self.env, "communication_aoi_steps", 0))
        elapsed = (age + future_steps) * self.env.cfg.dt
        start = np.asarray(obj.get("start", obj["pos"]), dtype=np.float32)
        end = np.asarray(obj.get("end", obj["pos"]), dtype=np.float32)
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= 1e-6:
            return np.broadcast_to(start, (len(future_steps), 2)).copy()
        direction = segment / length
        observed = np.asarray(obj["pos"], dtype=np.float32)
        coordinate = float(np.clip(np.dot(observed - start, direction), 0.0, length))
        velocity = np.asarray(obj.get("vel", np.zeros(2)), dtype=np.float32)
        signed_speed = float(np.dot(velocity, direction))
        if abs(signed_speed) <= 1e-6:
            signed_speed = float(obj.get("speed", 0.0))
        unfolded = coordinate + signed_speed * elapsed
        reflected = np.mod(unfolded, 2.0 * length)
        reflected = np.where(reflected > length, 2.0 * length - reflected, reflected)
        return (start[None, :] + reflected[:, None] * direction[None, :]).astype(np.float32)

    @staticmethod
    def _polyline_deviation_batch(positions, points):
        points = [np.asarray(point, dtype=np.float32) for point in points]
        if not points:
            return np.zeros(positions.shape[:2], dtype=np.float32)
        if len(points) == 1:
            return np.linalg.norm(positions - points[0], axis=-1)
        minimum = np.full(positions.shape[:2], np.inf, dtype=np.float32)
        for start, end in zip(points[:-1], points[1:]):
            segment = end - start
            denominator = float(np.dot(segment, segment))
            if denominator <= 1e-6:
                distance = np.linalg.norm(positions - start, axis=-1)
            else:
                fraction = np.clip(
                    np.sum((positions - start) * segment, axis=-1) / denominator,
                    0.0,
                    1.0,
                )
                projection = start + fraction[..., None] * segment
                distance = np.linalg.norm(positions - projection, axis=-1)
            minimum = np.minimum(minimum, distance)
        return minimum

    def _lookahead_metrics_batch(self, candidates):
        actions = np.asarray(candidates, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        phase = int(getattr(self.env, "phase_index", 0))
        phase_horizons = private_sequence("shield.phase_lookahead_steps", int)
        horizon_steps = phase_horizons[phase]
        if self._emergency_active:
            horizon_steps = max(horizon_steps, phase_horizons[0])
        hard_horizon_steps = min(
            int(self.env.cfg.hard_safety_horizon_steps),
            horizon_steps,
        )
        dynamic_horizon = int(self.env.cfg.hard_dynamic_horizon_steps)
        if phase == 1:
            dynamic_horizon = int(self.env.cfg.corridor_hard_dynamic_horizon_steps)
        if phase in (2, 3):
            dynamic_horizon = int(self.env.cfg.terminal_hard_dynamic_horizon_steps)
        hard_dynamic_horizon_steps = min(dynamic_horizon, horizon_steps)

        steps = np.arange(1, horizon_steps + 1, dtype=np.float32)
        min_speed_scale = float(getattr(self.env.cfg, "min_speed_scale", 0.7))
        positions = np.empty((actions.shape[0], horizon_steps, 2), dtype=np.float32)
        for action_index, action in enumerate(actions):
            speed_scale = min_speed_scale + (
                (1.0 - min_speed_scale) * (float(action[2]) + 1.0) / 2.0
            )
            speed = float(self.env.cfg.uav_speed * speed_scale)
            yaw = float(
                self.env.yaw
                + float(action[0]) * self.env.cfg.max_yaw_rate * self.env.cfg.dt
            )
            displacement = (
                np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
                * speed
                * self.env.cfg.dt
            )
            position = self.env.pos.copy()
            for step_index in range(horizon_steps):
                position = position + displacement
                positions[action_index, step_index] = position
        final_positions = positions[:, -1, :]

        if self.env.static_nfz:
            static = np.asarray(self.env.static_nfz, dtype=np.float32)
            static_clearances = (
                np.linalg.norm(
                    positions[:, :, None, :] - static[None, None, :, :2],
                    axis=-1,
                )
                - static[None, None, :, 2]
            )
            static_by_step = np.min(static_clearances, axis=2)
        else:
            static_by_step = np.full(positions.shape[:2], 1e9, dtype=np.float32)
        min_static = np.min(static_by_step, axis=1)
        hard_min_static = np.min(static_by_step[:, :hard_horizon_steps], axis=1)

        boundary_by_step = np.minimum.reduce((
            positions[:, :, 0],
            positions[:, :, 1],
            self.env.cfg.map_size - positions[:, :, 0],
            self.env.cfg.map_size - positions[:, :, 1],
        ))
        min_boundary = np.min(boundary_by_step, axis=1)
        hard_min_boundary = np.min(boundary_by_step[:, :hard_horizon_steps], axis=1)

        corridor_points = (
            self.env.cfg.corridor_centerline
            if self.env.cfg.corridor_centerline
            else [self.env.start_pos, self.env.goal_pos]
        )
        corridor_deviation = np.mean(
            self._polyline_deviation_batch(positions, corridor_points), axis=1
        )

        intruders = self.env.get_dynamic_obstacles(observed=True)
        all_dynamic = intruders + self.env.get_dynamic_threats(observed=True)
        if all_dynamic:
            predicted = np.stack(
                [self._predicted_dynamic_positions(obj, steps) for obj in all_dynamic],
                axis=1,
            )
            radii = np.asarray([obj["radius"] for obj in all_dynamic], dtype=np.float32)
            dynamic_clearances = (
                np.linalg.norm(
                    positions[:, :, None, :] - predicted[None, :, :, :],
                    axis=-1,
                )
                - radii[None, None, :]
            )
            sigmas = np.asarray([
                self.env.cfg.risk_sigma_scale * max(
                    private_value("shield.risk_sigma_floor_m"),
                    private_value("shield.risk_sigma_speed_scale") * obj["speed"],
                )
                for obj in all_dynamic
            ], dtype=np.float32)
            risk = np.mean(
                np.exp(
                    -(np.maximum(dynamic_clearances, 0.0) ** 2)
                    / (2.0 * sigmas[None, None, :] ** 2)
                ),
                axis=(1, 2),
            )
        else:
            dynamic_clearances = None
            risk = np.zeros(actions.shape[0], dtype=np.float32)

        if intruders:
            intruder_clearances = dynamic_clearances[:, :, :len(intruders)]
            min_sep = np.min(intruder_clearances, axis=(1, 2))
            hard_min_sep = np.min(
                intruder_clearances[:, :hard_dynamic_horizon_steps, :],
                axis=(1, 2),
            )
        else:
            min_sep = np.full(actions.shape[0], 1e9, dtype=np.float32)
            hard_min_sep = np.full(actions.shape[0], 1e9, dtype=np.float32)

        gate_seen = bool(
            self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed
        )
        current_gate_distance = self._current_gate_distance()
        if gate_seen:
            gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
            gate_distances = np.linalg.norm(positions - gate, axis=-1)
            gate_distance = np.min(gate_distances, axis=1)
            final_gate_distance = gate_distances[:, -1]
            gate_crossed = gate_distance <= float(self.env.cfg.terminal_entry_gate[2])
            gate_progress = current_gate_distance - gate_distance
        else:
            gate_distance = np.zeros(actions.shape[0], dtype=np.float32)
            final_gate_distance = np.zeros(actions.shape[0], dtype=np.float32)
            gate_crossed = np.zeros(actions.shape[0], dtype=bool)
            gate_progress = np.zeros(actions.shape[0], dtype=np.float32)

        current_goal_distance = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        goal_progress = current_goal_distance - np.linalg.norm(
            self.env.goal_pos[None, :] - final_positions, axis=1
        )
        procedure_points = self._corridor_points(until_gate=gate_seen)
        current_procedure_remaining = self._polyline_remaining_distance(
            procedure_points, self.env.pos
        )
        final_procedure_remaining = np.asarray([
            self._polyline_remaining_distance(procedure_points, final_pos)
            for final_pos in final_positions
        ], dtype=np.float64)
        procedure_progress = current_procedure_remaining - final_procedure_remaining

        slot_error = np.zeros(actions.shape[0], dtype=np.float32)
        if self.env.cfg.terminal_target_step is not None:
            remaining = np.asarray([
                max(
                    self._procedure_remaining_distance(final_pos) - self.env.cfg.goal_tolerance,
                    0.0,
                )
                for final_pos in final_positions
            ], dtype=np.float64)
            eta = (
                self.env.step_count
                + horizon_steps
                + remaining / max(self.env.cfg.uav_speed, 1.0)
            )
            slot_error = np.abs(eta - self.env.cfg.terminal_target_step) / max(
                float(self.env.cfg.terminal_tolerance_steps), 1.0
            )

        uncertainty_margin = self._uncertainty_margin()
        robust_sep = min_sep - uncertainty_margin
        hard_robust_sep = hard_min_sep - uncertainty_margin
        return [
            {
                "risk": float(risk[index]),
                "min_sep": float(min_sep[index]),
                "robust_min_sep": float(robust_sep[index]),
                "hard_robust_min_sep": float(hard_robust_sep[index]),
                "min_static_clearance": float(min_static[index]),
                "hard_min_static_clearance": float(hard_min_static[index]),
                "min_boundary_clearance": float(min_boundary[index]),
                "hard_min_boundary_clearance": float(hard_min_boundary[index]),
                "mean_corridor_dev": float(corridor_deviation[index]),
                "gate_dist": float(gate_distance[index]),
                "final_gate_dist": float(final_gate_distance[index]),
                "gate_crossed_predicted": bool(gate_crossed[index]),
                "gate_progress": float(gate_progress[index]),
                "slot_error": float(slot_error[index]),
                "goal_progress": float(goal_progress[index]),
                "procedure_progress": float(procedure_progress[index]),
                "final_pos": final_positions[index],
                "horizon_steps": horizon_steps,
                "hard_horizon_steps": hard_horizon_steps,
                "hard_dynamic_horizon_steps": hard_dynamic_horizon_steps,
            }
            for index in range(actions.shape[0])
        ]

    def _current_robust_separation(self):
        separations = []
        for obj in self.env.get_dynamic_obstacles(observed=True):
            estimated = self._estimated_dynamic_pos(obj, 0)
            separations.append(float(np.linalg.norm(estimated - self.env.pos) - obj["radius"]))
        return min(separations, default=1e9) - self._uncertainty_margin()

    def _update_emergency_state(self):
        robust_sep = self._current_robust_separation()
        trigger = float(self.env.cfg.emergency_trigger_factor) * self.env.cfg.min_sep
        release = float(self.env.cfg.emergency_release_factor) * self.env.cfg.min_sep
        if robust_sep < trigger:
            if not self._emergency_active:
                self.env.emergency_activations += 1
            self._emergency_active = True
            self._emergency_release_count = 0
        elif self._emergency_active and robust_sep > release:
            self._emergency_release_count += 1
            if self._emergency_release_count >= int(self.env.cfg.emergency_release_steps):
                self._emergency_active = False
                self._emergency_release_count = 0
        else:
            self._emergency_release_count = 0

    @staticmethod
    def _deduplicate(candidates):
        unique = []
        seen = set()
        for candidate in candidates:
            candidate = np.asarray(candidate, dtype=np.float32)
            key = tuple(np.round(candidate, 4))
            if key not in seen:
                seen.add(key)
                unique.append(candidate)
        return unique

    @staticmethod
    def _deduplicate_entries(entries):
        unique = []
        seen = set()
        for source, candidate in entries:
            candidate = np.asarray(candidate, dtype=np.float32)
            key = tuple(np.round(candidate, 4))
            if key not in seen:
                seen.add(key)
                unique.append((source, candidate))
        return unique

    def _candidate_entries(self, learned_proposal, reference, target):
        entries = [
            ("reference", reference),
            ("learned", learned_proposal),
            ("direct", self._steer_to_target(target, speed_cmd=float(reference[2]))),
            ("orca", orca_inspired_policy(self.env)),
            (
                "mpc",
                risk_aware_mpc_policy(
                    self.env,
                    horizon=private_value("shield.candidate_mpc_horizon", int),
                ),
            ),
        ]
        if self.prefer_fast_safe_actions and self.env.cfg.terminal_target_step is None:
            learned_fast = np.asarray(learned_proposal, dtype=np.float32).copy()
            learned_fast[2] = 1.0
            entries.append(("learned_fast", learned_fast))
        if self.route_efficiency_blend is not None and self.env.cfg.terminal_target_step is None:
            route_efficient = (
                np.asarray(reference, dtype=np.float32)
                + self.route_efficiency_blend
                * (
                    np.asarray(learned_proposal, dtype=np.float32)
                    - np.asarray(reference, dtype=np.float32)
                )
            )
            route_efficient[2] = 1.0
            entries.append(("route_efficient", np.clip(route_efficient, -1.0, 1.0)))
        if self._emergency_active or self._in_conflict_clearance_mode():
            entries.extend(
                (f"escape_{index}", candidate)
                for index, candidate in enumerate(self._escape_actions())
            )
        for yaw in np.linspace(
            -1.0, 1.0, private_value("shield.lattice_yaw_count", int)
        ):
            for speed in private_sequence("shield.lattice_speed_commands"):
                entries.append(("lattice", np.array([yaw, 0.0, speed], dtype=np.float32)))
        return self._deduplicate_entries(entries)

    def _candidate_set(self, learned_proposal, reference, target):
        return [
            candidate
            for _, candidate in self._candidate_entries(learned_proposal, reference, target)
        ]

    def _procedure_score(self, metrics, nominal, candidate, target):
        route_cost = private_value("shield.route_cost_weight") * float(
            np.linalg.norm(target - metrics["final_pos"])
        )
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            if int(self.env.phase_index) == 2:
                progress_reward = -private_value(
                    "shield.gate_progress_weight"
                ) * metrics["gate_progress"]
            else:
                progress_reward = -private_value(
                    "shield.corridor_progress_weight"
                ) * metrics["procedure_progress"]
        else:
            progress_reward = -private_value(
                "shield.goal_progress_weight"
            ) * metrics["goal_progress"]
        risk_cost = private_value("shield.risk_cost_weight") * max(
            metrics["risk"] - self.env.cfg.risk_threshold, 0.0
        )
        reserve_shortfall = max(
            private_value("shield.reserve_target_factor")
            - metrics["robust_min_sep"] / max(self.env.cfg.min_sep, 1.0),
            0.0,
        )
        reserve_cost = private_value(
            "shield.reserve_cost_weight"
        ) * reserve_shortfall ** 2
        corridor_cost = (
            private_value("shield.corridor_cost_weight")
            * metrics["mean_corridor_dev"]
            if self.env.cfg.corridor_centerline else 0.0
        )
        gate_cost = 0.0
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed and int(self.env.phase_index) == 2:
            gate_cost = private_value(
                "shield.gate_cost_weight"
            ) * metrics["gate_dist"]
        slot_cost = (
            private_value("shield.slot_cost_weight") * metrics["slot_error"]
            if self.env.cfg.terminal_target_step is not None else 0.0
        )
        action_delta = np.asarray(candidate, dtype=np.float32) - np.asarray(nominal, dtype=np.float32)
        phase = int(self.env.phase_index)
        yaw_weight = private_sequence("shield.phase_yaw_cost_weights")[phase]
        speed_weight = private_sequence("shield.phase_speed_cost_weights")[phase]
        nominal_cost = yaw_weight * float(action_delta[0] ** 2) + speed_weight * float(action_delta[2] ** 2)
        return route_cost + progress_reward + risk_cost + reserve_cost + corridor_cost + gate_cost + slot_cost + nominal_cost

    def _safety_score(self, metrics):
        hard_dyn = metrics["hard_robust_min_sep"] / max(self.env.cfg.min_sep, 1.0)
        hard_static = metrics["hard_min_static_clearance"] / max(self.env.cfg.obstacle_clearance, 1.0)
        hard_boundary = metrics["hard_min_boundary_clearance"] / private_value(
            "shield.boundary_clearance_m"
        )
        long_dyn = metrics["robust_min_sep"] / max(self.env.cfg.min_sep, 1.0)
        long_static = metrics["min_static_clearance"] / max(self.env.cfg.obstacle_clearance, 1.0)
        immediate_margin = min(hard_dyn, hard_static, hard_boundary)
        reserve_margin = min(long_dyn, long_static)
        return (
            immediate_margin
            + private_value("shield.safety_reserve_weight") * reserve_margin
            + private_value("shield.safety_progress_weight")
            * metrics["goal_progress"]
        )

    def _emergency_score(self, metrics):
        has_intruders = bool(self.env.get_dynamic_obstacles(observed=True))
        if has_intruders:
            return (
                metrics["hard_robust_min_sep"],
                metrics["robust_min_sep"],
                metrics["hard_min_static_clearance"],
                metrics["hard_min_boundary_clearance"],
                metrics["goal_progress"],
            )
        return (
            metrics["hard_min_static_clearance"],
            metrics["hard_min_boundary_clearance"],
            metrics["goal_progress"],
        )

    def _record_selection(self, source, action, learned_proposal):
        action = np.asarray(action, dtype=np.float32)
        learned_proposal = np.asarray(learned_proposal, dtype=np.float32)
        equivalent_to_learned = bool(np.allclose(
            action,
            learned_proposal,
            atol=private_value("shield.action_equivalence_tolerance"),
        ))
        effective_source = "learned" if equivalent_to_learned else str(source)
        self.last_selected_source = effective_source
        self.env.learned_candidate_steps += 1
        if not equivalent_to_learned:
            self.env.shield_interventions += 1
            self.env.shield_adjustment_sum += float(np.linalg.norm(action - learned_proposal))
        return action

    def _robust_shield(self, residual, reference):
        self._update_emergency_state()
        target = self._phase_target()
        learned_proposal = np.asarray(residual, dtype=np.float32)
        nominal = np.asarray(reference, dtype=np.float32)
        shield_min_sep = float(
            self.env.cfg.shield_min_sep_factor
        ) * self.env.cfg.min_sep
        evaluated = []
        safe = []
        backup = []
        entries = self._candidate_entries(learned_proposal, reference, target)
        candidates = [candidate for _, candidate in entries]
        for (source, candidate), metrics in zip(entries, self._lookahead_metrics_batch(candidates)):
            item = (candidate, metrics, source)
            evaluated.append(item)
            is_admissible = (
                metrics["hard_min_static_clearance"] >= self.env.cfg.obstacle_clearance
                and metrics["hard_min_boundary_clearance"]
                >= private_value("shield.boundary_clearance_m")
            )
            if self.env.cfg.corridor_centerline and int(self.env.phase_index) in (1, 2):
                is_admissible = (
                    is_admissible
                    and metrics["mean_corridor_dev"]
                    <= private_value("shield.corridor_clearance_m")
                )
            if int(self.env.phase_index) == 2:
                keeps_gate_capture = (
                    metrics["final_gate_dist"]
                    <= self._current_gate_distance()
                    + private_value("shield.gate_capture_slack_m")
                )
                is_admissible = is_admissible and (metrics["gate_crossed_predicted"] or keeps_gate_capture)
            if int(self.env.phase_index) == 3 and self.env.cfg.terminal_target_step is not None:
                remaining_steps = float(self.env.cfg.terminal_target_step - self.env.step_count)
                tolerance = float(self.env.cfg.terminal_tolerance_steps)
                if remaining_steps > tolerance:
                    is_admissible = (
                        is_admissible
                        and float(candidate[2])
                        <= float(reference[2])
                        + private_value("shield.terminal_speed_slack")
                    )
            if is_admissible:
                backup.append(item)
            is_safe = is_admissible and metrics["hard_robust_min_sep"] >= shield_min_sep
            if is_safe:
                safe.append(item)

        if not self.use_hard_shield:
            return self._record_selection("learned_unshielded", learned_proposal, learned_proposal)

        if not safe:
            self.env.emergency_steps += 1
            self.env.empty_safe_set_events += 1
            if not self._emergency_active:
                self._emergency_active = True
                self.env.emergency_activations += 1
            if backup:
                selected = max(backup, key=lambda item: self._emergency_score(item[1]))
                return self._record_selection(selected[2], selected[0], learned_proposal)
            selected = max(evaluated, key=lambda item: self._safety_score(item[1]))
            return self._record_selection(selected[2], selected[0], learned_proposal)

        if self._emergency_active:
            self.env.emergency_steps += 1

        selected = min(
            safe,
            key=lambda item: (
                float(np.sum(
                    (np.asarray(item[0], dtype=np.float32) - learned_proposal) ** 2
                ))
                + private_value("shield.rank_weight")
                * self._procedure_score(item[1], nominal, item[0], target)
            ),
        )
        return self._record_selection(selected[2], selected[0], learned_proposal)

    def act(self, observation):
        if self._last_step is None or self.env.step_count <= self._last_step:
            self._emergency_active = False
            self._emergency_release_count = 0
        phase = int(self.env.phase_index)
        actor_phase = phase if self.use_phase_heads else 0
        residual = self.phase_runtime.act(
            self.env,
            observation,
            phase,
            use_memory=self.use_memory,
            actor_phase_index=actor_phase,
        )
        reference = self._phase_reference_action()
        learned_proposal = compose_reference_residual(
            reference,
            residual,
            phase,
            self.env.cfg,
            phase_aware_control=self.use_phase_control,
        )
        action = self._robust_shield(learned_proposal, reference)
        self._last_step = int(self.env.step_count)
        return np.asarray(action, dtype=np.float32)
