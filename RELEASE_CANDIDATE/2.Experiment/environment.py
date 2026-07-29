from __future__ import annotations

from collections import deque

import numpy as np

try:
    from .config import EnvConfig, PHASE_NAMES
    from .base_environment import SimpleBox, UrbanAirspaceEnv
except ImportError:
    from config import EnvConfig, PHASE_NAMES
    from base_environment import SimpleBox, UrbanAirspaceEnv


class CommunicationAwareAirspaceEnv(UrbanAirspaceEnv):
    """Communication-aware environment with cached procedure data and impaired dynamic messages."""

    def __init__(self, cfg: EnvConfig | None = None, use_pbrs=True, use_fluid=True):
        self._message_history = deque()
        self._last_delivered = ([], [])
        self.communication_aoi_steps = 0
        self.packet_received = True
        self._comm_rng = np.random.default_rng(0)
        self.emergency_activations = 0
        self.emergency_steps = 0
        self.empty_safe_set_events = 0
        self.learned_candidate_steps = 0
        self.shield_interventions = 0
        self.shield_adjustment_sum = 0.0
        self._pre_gate_latched = False
        super().__init__(cfg or EnvConfig(), use_pbrs=use_pbrs, use_fluid=use_fluid)
        base_dim = 14 if use_fluid else 12
        self.dynamic_context_objects = max(
            int(self.cfg.dynamic_context_objects), 1
        )
        self.dynamic_context_size = self.dynamic_context_objects * 5
        self.phase_observation_start = base_dim + self.dynamic_context_size
        # Four phase indicators, normalized slot slack, gate state, AoI, packet-valid flag.
        self.observation_space = SimpleBox(
            -np.inf,
            np.inf,
            (base_dim + self.dynamic_context_size + 8,),
            np.float32,
        )

    @staticmethod
    def _copy_objects(objects):
        copied = []
        for obj in objects:
            copied.append({
                "start": np.asarray(obj["start"], dtype=np.float32).copy(),
                "end": np.asarray(obj["end"], dtype=np.float32).copy(),
                "radius": float(obj["radius"]),
                "speed": float(obj["speed"]),
                "pos": np.asarray(obj["pos"], dtype=np.float32).copy(),
                "true_pos": np.asarray(obj.get("true_pos", obj["pos"]), dtype=np.float32).copy(),
                "vel": np.asarray(obj.get("vel", np.zeros(2)), dtype=np.float32).copy(),
            })
        return copied

    def _fresh_snapshot(self):
        dyn_obs = []
        dyn_threats = []
        for source, target in ((self.dyn_obs_list, dyn_obs), (self.dyn_threat_list, dyn_threats)):
            for obj in source:
                target.append({
                    "start": obj["start"],
                    "end": obj["end"],
                    "radius": obj["radius"],
                    "speed": obj["speed"],
                    "pos": self._observe_pos(obj["pos"]),
                    "true_pos": np.asarray(obj["pos"], dtype=np.float32).copy(),
                    "vel": np.asarray(obj.get("vel", np.zeros(2)), dtype=np.float32).copy(),
                })
        return dyn_obs, dyn_threats

    def _refresh_observations(self):
        fresh = self._fresh_snapshot()
        max_history = max(int(getattr(self.cfg, "communication_delay_steps", 0)) + 2, 2)
        if self._message_history.maxlen != max_history:
            self._message_history = deque(self._message_history, maxlen=max_history)
        self._message_history.append((self.step_count, fresh))

        interval = max(int(getattr(self.cfg, "dynamic_update_interval", 1)), 1)
        scheduled = self.step_count % interval == 0
        dropped = bool(self._comm_rng.random() < float(getattr(self.cfg, "packet_loss_rate", 0.0)))
        can_deliver = scheduled and not dropped

        if can_deliver:
            delay = max(int(getattr(self.cfg, "communication_delay_steps", 0)), 0)
            target_step = self.step_count - delay
            eligible = [item for item in self._message_history if item[0] <= target_step]
            selected_step, selected = eligible[-1] if eligible else self._message_history[0]
            self._last_delivered = (
                self._copy_objects(selected[0]),
                self._copy_objects(selected[1]),
            )
            self.communication_aoi_steps = max(self.step_count - selected_step, 0)
            self.packet_received = True
        else:
            self.communication_aoi_steps = min(
                self.communication_aoi_steps + 1,
                int(self.cfg.max_aoi_steps),
            )
            self.packet_received = False
            if not self._last_delivered[0] and not self._last_delivered[1]:
                self._last_delivered = (
                    self._copy_objects(fresh[0]),
                    self._copy_objects(fresh[1]),
                )

        self.observed_dyn_obs_list = self._copy_objects(self._last_delivered[0])
        self.observed_dyn_threat_list = self._copy_objects(self._last_delivered[1])

    def determine_phase(self):
        has_procedure = bool(self.cfg.corridor_centerline or self.cfg.terminal_entry_gate is not None)
        if not has_procedure:
            return 0
        if self.cfg.terminal_entry_gate is not None and self.gate_passed:
            return 3
        if self.cfg.terminal_entry_gate is not None:
            gate = np.asarray(self.cfg.terminal_entry_gate[:2], dtype=np.float32)
            capture = float(self.cfg.gate_capture_distance)
            if float(np.linalg.norm(self.pos - gate)) <= capture:
                self._pre_gate_latched = True
            if self._pre_gate_latched:
                return 2
        return 1

    @property
    def phase_index(self):
        return self.determine_phase()

    @property
    def phase_name(self):
        return PHASE_NAMES[self.phase_index]

    @staticmethod
    def _polyline_remaining_distance(points, pos):
        points = [np.asarray(point, dtype=np.float32) for point in points]
        position = np.asarray(pos, dtype=np.float32)
        if not points:
            return 0.0
        if len(points) == 1:
            return float(np.linalg.norm(points[0] - position))

        lengths = [
            float(np.linalg.norm(points[index + 1] - points[index]))
            for index in range(len(points) - 1)
        ]
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        best_distance = np.inf
        best_progress = 0.0
        for index, segment_length in enumerate(lengths):
            start = points[index]
            segment = points[index + 1] - start
            denominator = float(np.dot(segment, segment))
            fraction = 0.0 if denominator <= 1e-9 else float(
                np.clip(np.dot(position - start, segment) / denominator, 0.0, 1.0)
            )
            projection = start + fraction * segment
            distance = float(np.linalg.norm(position - projection))
            if distance < best_distance:
                best_distance = distance
                best_progress = float(cumulative[index] + fraction * segment_length)
        return float(best_distance + max(float(cumulative[-1]) - best_progress, 0.0))

    def _terminal_remaining_distance(self, pos=None):
        position = self.pos if pos is None else np.asarray(pos, dtype=np.float32)
        if self.cfg.corridor_centerline:
            route = list(self.cfg.corridor_centerline)
            if np.linalg.norm(np.asarray(route[-1]) - self.goal_pos) > 1.0:
                route.append(self.goal_pos.copy())
            center_distance = self._polyline_remaining_distance(route, position)
        else:
            route = []
            if self.cfg.terminal_entry_gate is not None and not self.gate_passed:
                route.append(np.asarray(self.cfg.terminal_entry_gate[:2], dtype=np.float32))
            route.append(self.goal_pos.copy())
            center_distance = self._polyline_remaining_distance(route, position)
        return max(center_distance - float(self.cfg.goal_tolerance), 0.0)

    def _slot_slack_normalized(self):
        if self.cfg.terminal_target_step is None:
            return 0.0
        remaining = self._terminal_remaining_distance()
        eta = self.step_count + remaining / max(float(self.current_speed), 1.0)
        tolerance = max(float(self.cfg.terminal_tolerance_steps), 1.0)
        return float(np.clip((self.cfg.terminal_target_step - eta) / (3.0 * tolerance), -1.0, 1.0))

    def dynamic_context(self, observed=True):
        if observed:
            obstacles = self.observed_dyn_obs_list
            threats = self.observed_dyn_threat_list
        else:
            obstacles = self.dyn_obs_list
            threats = self.dyn_threat_list
        objects = [(obj, 1.0) for obj in obstacles]
        objects.extend((obj, -1.0) for obj in threats)
        features = []
        scale = max(float(self.cfg.map_size), 1.0)
        for obj, category in objects[: self.dynamic_context_objects]:
            relative = (np.asarray(obj["pos"], dtype=np.float32) - self.pos) / scale
            features.extend([
                float(relative[0]),
                float(relative[1]),
                float(obj["radius"]) / scale,
                category,
                1.0,
            ])
        while len(features) < self.dynamic_context_size:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])
        return np.asarray(features, dtype=np.float32)

    def _obs(self):
        base = self._navigation_obs(include_dynamic=False)
        dynamic = self.dynamic_context(observed=True)
        phase = np.zeros(4, dtype=np.float32)
        phase[self.phase_index] = 1.0
        max_aoi = max(float(self.cfg.max_aoi_steps), 1.0)
        context = np.array([
            self._slot_slack_normalized(),
            float(self.gate_passed),
            float(np.clip(self.communication_aoi_steps / max_aoi, 0.0, 1.0)),
            float(self.packet_received),
        ], dtype=np.float32)
        return np.concatenate([base, dynamic, phase, context]).astype(np.float32)

    def _risk_and_minsep(self):
        risk = 0.0
        all_dyn = self.dyn_obs_list + self.dyn_threat_list
        for obj in all_dyn:
            distance = float(np.linalg.norm(obj["pos"] - self.pos) - obj["radius"])
            risk += float(np.exp(-max(distance, 0.0) / max(self.cfg.risk_distance_scale, 1e-6)))
        risk /= max(len(all_dyn), 1)
        intruder_sep = min(
            (float(np.linalg.norm(obj["pos"] - self.pos) - obj["radius"]) for obj in self.dyn_obs_list),
            default=1e9,
        )
        return float(risk), float(intruder_sep)

    def _risk_source_clearance(self):
        return min(
            (float(np.linalg.norm(obj["pos"] - self.pos) - obj["radius"]) for obj in self.dyn_threat_list),
            default=1e9,
        )

    def reset(self, seed=None):
        seed_value = 0 if seed is None else int(seed)
        self._comm_rng = np.random.default_rng(seed_value + 73001)
        self._message_history = deque()
        self._last_delivered = ([], [])
        self.communication_aoi_steps = 0
        self.packet_received = True
        self.emergency_activations = 0
        self.emergency_steps = 0
        self.empty_safe_set_events = 0
        self.learned_candidate_steps = 0
        self.shield_interventions = 0
        self.shield_adjustment_sum = 0.0
        self._pre_gate_latched = False
        return super().reset(seed=seed)

    def step(self, action):
        previous_phase = self.phase_index
        previous_gate_distance = None
        if self.cfg.terminal_entry_gate is not None and not self.gate_passed:
            gate = np.asarray(self.cfg.terminal_entry_gate[:2], dtype=np.float32)
            previous_gate_distance = float(np.linalg.norm(self.pos - gate))
        obs, reward, terminated, truncated, info = super().step(action)

        procedure_pending = bool(
            terminated
            and info.get("reason") == "goal_reached"
            and self.cfg.terminal_entry_gate is not None
            and not self.gate_passed
        )
        if procedure_pending:
            terminated = False
            reward = float(np.clip(
                reward - self.cfg.coeff_goal,
                -self.cfg.procedure_reward_clip,
                self.cfg.procedure_reward_clip,
            ))
            info.update({
                "is_success": 0,
                "reason": "procedure_pending" if not truncated else "procedure_timeout",
                "gate_compliant": 0.0,
                "procedure_compliant": 0.0,
                "slot_error_steps": np.nan,
            })

        if not terminated:
            shaping = 0.0
            if self.cfg.corridor_centerline and previous_phase in (1, 2, 3):
                shaping -= (
                    self.cfg.corridor_shaping_weight
                    * self.corridor_deviation(self.pos)
                )
            if previous_gate_distance is not None and not self.gate_passed:
                gate = np.asarray(self.cfg.terminal_entry_gate[:2], dtype=np.float32)
                gate_progress = previous_gate_distance - float(np.linalg.norm(self.pos - gate))
                shaping += self.cfg.gate_shaping_weight * gate_progress
            reward += float(self.cfg.procedure_reward_scale) * shaping
            reward = float(np.clip(
                reward,
                -self.cfg.procedure_reward_clip,
                self.cfg.procedure_reward_clip,
            ))

        info["min_intruder_sep"] = float(info.get("min_sep", 1e9))
        info["min_risk_source_clearance"] = self._risk_source_clearance()
        info["communication_aoi_steps"] = int(self.communication_aoi_steps)
        info["packet_received"] = int(self.packet_received)
        info["phase_index"] = int(self.phase_index)
        info["phase_name"] = self.phase_name
        info["emergency_activations"] = int(self.emergency_activations)
        info["emergency_steps"] = int(self.emergency_steps)
        info["empty_safe_set_events"] = int(self.empty_safe_set_events)
        info["learned_candidate_steps"] = int(self.learned_candidate_steps)
        info["shield_interventions"] = int(self.shield_interventions)
        info["shield_adjustment_sum"] = float(self.shield_adjustment_sum)
        return obs, reward, terminated, truncated, info
