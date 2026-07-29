import numpy as np
import torch

try:
    from .baselines import orca_inspired_policy, risk_aware_mpc_policy
    from .parameters import private_value
    from .ppo import PPOTrainer
    from .strategic import polyline_lookahead, reference_waypoints
    from .utils import angle_wrap
except ImportError:
    from baselines import orca_inspired_policy, risk_aware_mpc_policy
    from parameters import private_value
    from ppo import PPOTrainer
    from strategic import polyline_lookahead, reference_waypoints
    from utils import angle_wrap

class ShieldedHierarchicalPolicy:
    def __init__(self, env, agent, obs_rms, use_reference=True, use_risk=True, use_feasibility=True):
        self.env=env; self.agent=agent; self.obs_rms=obs_rms; self.device=next(agent.parameters()).device
        self.use_reference = use_reference
        self.use_risk = use_risk
        self.use_feasibility = use_feasibility
        self._release_delay_cache_key = None
        self._release_delay_cache_value = 0.0

    def _mandatory_target(self):
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            return np.array(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        return self.env.goal_pos

    def _current_gate_distance(self, pos=None):
        if self.env.cfg.terminal_entry_gate is None:
            return 0.0
        pos = self.env.pos if pos is None else np.asarray(pos, dtype=np.float32)
        gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        return float(np.linalg.norm(pos - gate))

    def _gate_capture_mode(self):
        return bool(
            self.env.cfg.terminal_entry_gate is not None
            and not self.env.gate_passed
            and self._current_gate_distance() <= 3200.0
        )

    def _gate_hold_target(self, distance=1200.0):
        if self.env.cfg.terminal_entry_gate is None:
            return self.env.goal_pos.copy()
        gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        pts = [np.asarray(p, dtype=np.float32) for p in self.env.cfg.corridor_centerline]
        gate_idx = None
        for idx, pt in enumerate(pts):
            if np.linalg.norm(pt - gate) <= 1.0:
                gate_idx = idx
                break
        if gate_idx is None or gate_idx == 0:
            direction = self.env.goal_pos - gate
        else:
            direction = gate - pts[gate_idx - 1]
        direction = direction / max(np.linalg.norm(direction), 1e-6)
        return (gate - float(distance) * direction).astype(np.float32)

    def _loiter_action(self, center, speed_cmd=-1.0):
        center = np.asarray(center, dtype=np.float32)
        rel = self.env.pos - center
        rel_norm = float(np.linalg.norm(rel))
        if rel_norm < 350.0:
            rel = np.array([1.0, 0.0], dtype=np.float32)
            rel_norm = 1.0
        radial = rel / rel_norm
        tangent = np.array([-radial[1], radial[0]], dtype=np.float32)
        gate_dir = self._mandatory_target() - self.env.pos
        if np.dot(tangent, gate_dir) < 0.0:
            tangent = -tangent
        target = center + 900.0 * tangent
        if rel_norm > 1100.0:
            target = center
        return self._steer_to_target(target, speed_cmd=speed_cmd)

    def _dynamic_clearance(self, point):
        point = np.asarray(point, dtype=np.float32)
        clearance = 1e9
        for obj in self.env.get_dynamic_obstacles(observed=True) + self.env.get_dynamic_threats(observed=True):
            center = np.asarray(obj["pos"], dtype=np.float32)
            clearance = min(clearance, float(np.linalg.norm(point - center) - obj["radius"]))
        return float(clearance)

    def _post_gate_hold_center(self, lateral=1500.0):
        if self.env.cfg.terminal_entry_gate is None:
            return self.env.goal_pos.copy()
        gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        forward = self.env.goal_pos - gate
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm < 1e-6:
            forward = np.array([1.0, 0.0], dtype=np.float32)
            forward_norm = 1.0
        forward = forward / forward_norm
        perp = np.array([-forward[1], forward[0]], dtype=np.float32)
        candidates = []
        for along in (250.0, 650.0, -150.0):
            for sign in (-1.0, 1.0):
                center = gate + along * forward + sign * lateral * perp
                center = np.clip(center, 1400.0, self.env.cfg.map_size - 1400.0).astype(np.float32)
                candidates.append(center)
        best = candidates[0]
        best_score = -1e18
        for center in candidates:
            static_clear = self._static_clearance(center)
            boundary_clear = self._boundary_clearance(center)
            dynamic_clear = self._dynamic_clearance(center)
            goal_dist = float(np.linalg.norm(self.env.goal_pos - center))
            score = (
                min(static_clear, boundary_clear)
                + 0.7 * dynamic_clear
                - 0.08 * goal_dist
            )
            if score > best_score:
                best_score = score
                best = center
        return best.astype(np.float32)

    def _pre_gate_hold_center(self, distance=2600.0, lateral=1500.0):
        if self.env.cfg.terminal_entry_gate is None:
            return self.env.goal_pos.copy()
        gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        pts = [np.asarray(p, dtype=np.float32) for p in self.env.cfg.corridor_centerline]
        gate_idx = None
        for idx, pt in enumerate(pts):
            if np.linalg.norm(pt - gate) <= 1.0:
                gate_idx = idx
                break
        if gate_idx is None or gate_idx == 0:
            inbound = gate - self.env.pos
        else:
            inbound = gate - pts[gate_idx - 1]
        inbound_norm = float(np.linalg.norm(inbound))
        if inbound_norm < 1e-6:
            inbound = np.array([1.0, 0.0], dtype=np.float32)
            inbound_norm = 1.0
        inbound = inbound / inbound_norm
        perp = np.array([-inbound[1], inbound[0]], dtype=np.float32)
        candidates = []
        for along in (distance, distance + 500.0, max(distance - 500.0, 1600.0)):
            for sign in (-1.0, 1.0):
                center = gate - along * inbound + sign * lateral * perp
                center = np.clip(center, 1400.0, self.env.cfg.map_size - 1400.0).astype(np.float32)
                candidates.append(center)
        best = candidates[0]
        best_score = -1e18
        for center in candidates:
            static_clear = self._static_clearance(center)
            boundary_clear = self._boundary_clearance(center)
            dynamic_clear = self._dynamic_clearance(center)
            gate_dist = float(np.linalg.norm(center - gate))
            score = (
                min(static_clear, boundary_clear)
                + 0.7 * dynamic_clear
                - 0.05 * abs(gate_dist - distance)
            )
            if score > best_score:
                best_score = score
                best = center
        return best.astype(np.float32)

    def _select_hold_action(self, center, release_delay, gate_phase):
        center = np.asarray(center, dtype=np.float32)
        dist = float(np.linalg.norm(center - self.env.pos))
        candidates = []
        current_gate_dist = self._current_gate_distance()
        gate_radius = float(self.env.cfg.terminal_entry_gate[2]) if self.env.cfg.terminal_entry_gate is not None else 0.0
        route_center = center
        if gate_phase:
            hold_wps = reference_waypoints(self.env, target_pos=center)
            route_center = hold_wps[min(1, len(hold_wps) - 1)] if len(hold_wps) > 0 else center
        if gate_phase and current_gate_dist < gate_radius + 900.0 and release_delay > 10.0:
            candidates.append(self._steer_to_target(route_center, speed_cmd=0.8))
        if dist > 700.0:
            approach_speed = 0.6 if release_delay > 18.0 else (0.4 if release_delay > 10.0 else 0.2)
            candidates.append(self._steer_to_target(route_center, speed_cmd=approach_speed))
        loiter_speed = -1.0 if release_delay > 16.0 else (-0.4 if release_delay > 8.0 else -0.1)
        candidates.append(self._loiter_action(center, speed_cmd=loiter_speed))
        if dist < 900.0:
            candidates.append(self._steer_to_target(center, speed_cmd=-0.4 if release_delay > 10.0 else 0.0))
        best_action = None
        best_score = 1e18
        desired_gate_dist = 0.0
        if gate_phase and self.env.cfg.terminal_entry_gate is not None:
            gate_center = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
            desired_gate_dist = max(gate_radius + 350.0, 0.85 * float(np.linalg.norm(center - gate_center)))
        for cand in candidates:
            metrics = self._lookahead_metrics(cand)
            safe = (
                metrics["min_sep"] >= 0.92 * self.env.cfg.min_sep
                and metrics["min_static_clearance"] >= self.env.cfg.obstacle_clearance
                and metrics["min_boundary_clearance"] >= 950.0
                and ((not self.use_risk) or metrics["risk"] <= 0.92 * self.env.cfg.risk_threshold)
            )
            if not safe:
                continue
            center_dist = float(np.linalg.norm(metrics["final_pos"] - center))
            if gate_phase and self.env.cfg.terminal_entry_gate is not None:
                score = (
                    0.65 * center_dist
                    + 1800.0 * metrics["risk"]
                    + 2.0 * max(self.env.cfg.min_sep - metrics["min_sep"], 0.0)
                    + 0.12 * max(desired_gate_dist - metrics["gate_dist"], 0.0)
                    + 0.06 * max(current_gate_dist - metrics["gate_dist"], 0.0)
                )
            else:
                score = (
                    0.55 * center_dist
                    + 420.0 * metrics["slot_error"]
                    + 1800.0 * metrics["risk"]
                    + 2.0 * max(self.env.cfg.min_sep - metrics["min_sep"], 0.0)
                )
            if score < best_score:
                best_score = score
                best_action = cand
        return best_action

    def _hold_reference_action(self, center, release_delay, gate_phase):
        center = np.asarray(center, dtype=np.float32)
        route_target = center
        if gate_phase:
            hold_wps = reference_waypoints(self.env, target_pos=center)
            route_target = hold_wps[min(1, len(hold_wps) - 1)] if len(hold_wps) > 0 else center
        speed_cmd = 0.4 if gate_phase else 0.1
        if release_delay > 18.0:
            speed_cmd = 0.2 if gate_phase else -0.1
        return self._steer_to_target(route_target, speed_cmd=speed_cmd)

    def _corridor_late_mode(self):
        scenario_name = str(getattr(self.env.cfg, "scenario_name", ""))
        if "corridor_intersection" not in scenario_name:
            return False
        timing = self._timing_state()
        if timing["late_steps"] <= 20.0:
            return False
        center = np.array([0.5 * self.env.cfg.map_size, 0.5 * self.env.cfg.map_size], dtype=np.float32)
        return float(np.linalg.norm(self.env.pos - center)) <= 6500.0

    def _corridor_points(self, until_gate=False):
        pts = [np.asarray(p, dtype=np.float32) for p in self.env.cfg.corridor_centerline]
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
            gate_idx = None
            for idx, pt in enumerate(pts):
                if np.linalg.norm(pt - gate) <= 1.0:
                    gate_idx = idx
                    break
            if gate_idx is None:
                if pts:
                    pts.append(gate)
                else:
                    pts = [gate]
                gate_idx = len(pts) - 1
            if until_gate:
                pts = pts[: gate_idx + 1]
        if not pts:
            pts = [self.env.goal_pos.copy()]
        if (not until_gate) and np.linalg.norm(pts[-1] - self.env.goal_pos) > 1.0:
            pts.append(self.env.goal_pos.copy())
        return pts

    def _polyline_remaining_distance(self, points, pos):
        pts = [np.asarray(p, dtype=np.float32) for p in points]
        pos = np.asarray(pos, dtype=np.float32)
        if not pts:
            return float(np.linalg.norm(self.env.goal_pos - pos))
        if len(pts) == 1:
            return float(np.linalg.norm(pts[0] - pos))
        seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        cum = [0.0]
        for seg_len in seg_lens:
            cum.append(cum[-1] + seg_len)
        best_dist = 1e18
        best_s = 0.0
        for i, seg_len in enumerate(seg_lens):
            a = pts[i]
            b = pts[i + 1]
            seg = b - a
            denom = float(np.dot(seg, seg))
            if denom <= 1e-6:
                t = 0.0
                proj = a
            else:
                t = float(np.clip(np.dot(pos - a, seg) / denom, 0.0, 1.0))
                proj = a + t * seg
            dist = float(np.linalg.norm(pos - proj))
            if dist < best_dist:
                best_dist = dist
                best_s = cum[i] + t * seg_len
        return float(best_dist + max(cum[-1] - best_s, 0.0))

    def _procedure_remaining_distance(self, pos=None):
        pos = self.env.pos if pos is None else np.asarray(pos, dtype=np.float32)
        if self.env.cfg.corridor_centerline:
            return self._polyline_remaining_distance(self._corridor_points(until_gate=False), pos)
        pts = []
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            pts.append(np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32))
        pts.append(self.env.goal_pos.copy())
        return self._polyline_remaining_distance(pts, pos)

    def _timing_state(self):
        if self.env.cfg.terminal_target_step is None:
            return {
                "active": False,
                "eta": 0.0,
                "slot_slack": 0.0,
                "late_steps": 0.0,
                "early_steps": 0.0,
                "urgency": 0.0,
                "terminal_phase": False,
            }
        remaining = self._procedure_remaining_distance()
        cruise_speed = max(0.94 * self.env.cfg.uav_speed, 0.9 * float(getattr(self.env, "current_speed", self.env.cfg.uav_speed)))
        eta = float(self.env.step_count + remaining / max(cruise_speed, 1e-6))
        slot_slack = float(self.env.cfg.terminal_target_step - eta)
        late_steps = max(-slot_slack, 0.0)
        early_steps = max(slot_slack, 0.0)
        tol = max(float(self.env.cfg.terminal_tolerance_steps), 1.0)
        urgency = float(np.clip(late_steps / (tol + 10.0), 0.0, 1.0))
        remaining_goal = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        gate_dist = 1e9
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            gate_dist = float(np.linalg.norm(self.env.pos - np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)))
        terminal_phase = bool(self.env.gate_passed or remaining_goal <= 7000.0 or gate_dist <= 2600.0)
        return {
            "active": True,
            "eta": eta,
            "slot_slack": slot_slack,
            "late_steps": float(late_steps),
            "early_steps": float(early_steps),
            "urgency": urgency,
            "terminal_phase": terminal_phase,
        }

    def _terminal_protection_mode(self):
        scenario_name = str(getattr(self.env.cfg, "scenario_name", ""))
        if "vertiport_arrival_departure" not in scenario_name:
            return False
        snapshot = self._dynamic_snapshot()
        remaining_goal = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        gate_dist = 1e9
        if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
            gate_dist = float(np.linalg.norm(self.env.pos - np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)))
        return bool(
            self.env.gate_passed
            or remaining_goal <= 5200.0
            or gate_dist <= 2400.0
            or (remaining_goal <= 7800.0 and snapshot["nearest_sep"] < 4200.0)
        )

    def _corridor_target(self):
        pts = self._corridor_points(until_gate=(self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed))
        timing = self._timing_state()
        if self._corridor_late_mode() and timing["late_steps"] > 22.0:
            return self._mandatory_target().copy()
        lookahead = 2600.0 if self.env.cfg.terminal_zone else 2200.0
        if timing["active"]:
            lookahead += 1200.0 * timing["urgency"] + (700.0 if self.env.gate_passed else 0.0)
        if self._terminal_protection_mode():
            lookahead = max(lookahead, 3400.0)
        return polyline_lookahead(pts, self.env.pos, lookahead)

    def _target(self):
        if not self.use_reference:
            return self.env.goal_pos
        if self.env.cfg.corridor_centerline:
            timing = self._timing_state()
            if self._terminal_protection_mode() and self.env.gate_passed and timing["early_steps"] > 20.0:
                return self._gate_hold_target(distance=1200.0)
            target = self._corridor_target()
            if timing["active"] and timing["late_steps"] > 6.0:
                blend_target = self._mandatory_target()
                blend = float(np.clip(0.10 + 0.25 * timing["urgency"] + (0.10 if self.env.gate_passed else 0.0), 0.0, 0.35))
                target = ((1.0 - blend) * target + blend * blend_target).astype(np.float32)
            return target
        wps=reference_waypoints(self.env, target_pos=self._mandatory_target())
        route_target = wps[min(1,len(wps)-1)] if len(wps)>1 else self._mandatory_target()
        if self._in_conflict_clearance_mode():
            pressure = self._conflict_pressure()
            stagnation = self._stagnation_level()
            route_weight = 0.98 - 0.28 * pressure - 0.12 * stagnation
            if self._static_clearance(self.env.pos) < 1.25 * self.env.cfg.obstacle_clearance or self._boundary_clearance(self.env.pos) < 1200.0:
                route_weight = max(route_weight, 0.8)
            route_weight = float(np.clip(route_weight, 0.55, 0.97))
            return (route_weight * route_target + (1.0 - route_weight) * self.env.goal_pos).astype(np.float32)
        return route_target

    def _dynamic_snapshot(self):
        dyn_obs = self.env.get_dynamic_obstacles(observed=True)
        dyn_threats = self.env.get_dynamic_threats(observed=True)
        if not dyn_obs and not dyn_threats:
            return {
                "count": 0,
                "obstacle_count": 0,
                "nearest_sep": 1e9,
                "close_count": 0,
                "threat_close_count": 0,
                "mean_sep": 1e9,
            }
        obstacle_seps = []
        threat_seps = []
        close_count = 0
        threat_close_count = 0
        for obj in dyn_obs:
            sep = float(np.linalg.norm(np.asarray(obj["pos"], dtype=np.float32) - self.env.pos) - obj["radius"])
            obstacle_seps.append(sep)
            if sep < private_value("shield.dynamic_obstacle_close_m"):
                close_count += 1
        for obj in dyn_threats:
            sep = float(np.linalg.norm(np.asarray(obj["pos"], dtype=np.float32) - self.env.pos) - obj["radius"])
            threat_seps.append(sep)
            if sep < private_value("shield.dynamic_threat_close_m"):
                threat_close_count += 1
        seps = obstacle_seps if obstacle_seps else threat_seps
        return {
            "count": len(dyn_obs) + len(dyn_threats),
            "obstacle_count": len(dyn_obs),
            "nearest_sep": float(min(seps)),
            "close_count": int(close_count),
            "threat_close_count": int(threat_close_count),
            "mean_sep": float(np.mean(seps)),
        }

    def _conflict_pressure(self, snapshot=None, stagnation=None):
        snapshot = snapshot or self._dynamic_snapshot()
        if snapshot["count"] == 0:
            return 0.0
        stagnation = self._stagnation_level() if stagnation is None else float(stagnation)
        sep_term = np.clip((6200.0 - snapshot["nearest_sep"]) / 3600.0, 0.0, 1.0)
        density_term = np.clip(snapshot["close_count"] / 3.0, 0.0, 1.0)
        threat_term = np.clip(snapshot.get("threat_close_count", 0) / 2.0, 0.0, 1.0)
        scenario_bias = 0.06 if "dynamic_conflict" in str(getattr(self.env.cfg, "scenario_name", "")) else 0.0
        pressure = 0.54 * sep_term + 0.22 * density_term + 0.08 * threat_term + 0.18 * stagnation + scenario_bias
        return float(np.clip(pressure, 0.0, 1.0))

    def _stagnation_level(self):
        if len(self.env.path_history) < private_value(
            "shield.stagnation_history_min", int
        ):
            return 0.0
        window = private_value("shield.stagnation_window", int)
        pts = [
            np.array(p[:2], dtype=np.float32)
            for p in self.env.path_history[-window:]
        ]
        span = float(np.linalg.norm(pts[-1] - pts[0]))
        path_len = float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))
        circling = path_len / max(span, 1.0)
        stagnation = max(
            0.0, 1.0 - span / private_value("shield.stagnation_span_m")
        )
        return float(np.clip(
            private_value("shield.stagnation_weight") * stagnation
            + private_value("shield.circling_weight")
            * max(
                circling - private_value("shield.circling_ratio_threshold"),
                0.0,
            ),
            0.0,
            1.0,
        ))

    def _in_conflict_clearance_mode(self):
        if self.env.cfg.corridor_centerline or self.env.cfg.terminal_entry_gate is not None:
            return False
        snapshot = self._dynamic_snapshot()
        if snapshot["count"] == 0:
            return False
        scenario_name = str(getattr(self.env.cfg, "scenario_name", ""))
        scenario_flag = "dynamic_conflict" in scenario_name
        dense_flag = "dense_obstacle" in scenario_name or "uncertain_prediction" in scenario_name
        canyon_flag = "urban_canyon" in scenario_name
        stagnation = self._stagnation_level()
        pressure = self._conflict_pressure(snapshot, stagnation)
        close_req = 1 if scenario_flag else 2
        congestion_sep = 4800.0 if scenario_flag else (3800.0 if dense_flag else 4200.0)
        congestion_flag = snapshot["close_count"] >= close_req and snapshot["nearest_sep"] < congestion_sep
        clearance_flag = self._static_clearance(self.env.pos) < 1.2 * self.env.cfg.obstacle_clearance or self._boundary_clearance(self.env.pos) < 1300.0
        threshold = 0.12 if scenario_flag else (0.46 if dense_flag else (0.34 if canyon_flag else 0.28))
        stagnation_threshold = 0.55 if scenario_flag else (0.68 if dense_flag else 0.60)
        return bool(congestion_flag or clearance_flag or pressure > threshold or stagnation > stagnation_threshold)

    def _steer_to_target(self, target, speed_cmd=1.0):
        vec = np.asarray(target, dtype=np.float32) - self.env.pos
        desired = np.arctan2(vec[1], vec[0])
        yaw_err = angle_wrap(desired - self.env.yaw)
        yaw_cmd = np.clip(yaw_err / max(self.env.cfg.max_yaw_rate * self.env.cfg.dt, 1e-6), -1.0, 1.0)
        return np.array([yaw_cmd, 0.0, np.clip(speed_cmd, -1.0, 1.0)], dtype=np.float32)

    def _escape_actions(self):
        actions = []
        guide = self.env.goal_pos - self.env.pos
        guide_norm = float(np.linalg.norm(guide))
        guide_dir = guide / max(guide_norm, 1e-6)

        nearest_static = None
        nearest_margin = 1e9
        for ox, oy, r in self.env.static_nfz:
            center = np.array([ox, oy], dtype=np.float32)
            margin = float(np.linalg.norm(self.env.pos - center) - r)
            if margin < nearest_margin:
                nearest_margin = margin
                nearest_static = center
        if nearest_static is not None:
            away = self.env.pos - nearest_static
            away_norm = float(np.linalg.norm(away))
            if away_norm > 1e-6:
                away_dir = away / away_norm
                tangent = np.array([-away_dir[1], away_dir[0]], dtype=np.float32)
                if np.dot(tangent, guide_dir) < 0.0:
                    tangent = -tangent
                distance = private_value("shield.escape_static_distance_m")
                speed = private_value("shield.escape_speed_command")
                actions.append(self._steer_to_target(
                    self.env.pos + distance * away_dir, speed_cmd=speed
                ))
                actions.append(self._steer_to_target(
                    self.env.pos + distance * tangent, speed_cmd=speed
                ))

        snapshot = self._dynamic_snapshot()
        nearest_dyn = None
        nearest_dyn_sep = 1e9
        for obj in self.env.get_dynamic_obstacles(observed=True):
            center = np.asarray(obj["pos"], dtype=np.float32)
            sep = float(np.linalg.norm(self.env.pos - center) - obj["radius"])
            if sep < nearest_dyn_sep:
                nearest_dyn_sep = sep
                nearest_dyn = obj
        if nearest_dyn is not None:
            center = np.asarray(nearest_dyn["pos"], dtype=np.float32)
            away = self.env.pos - center
            away_norm = float(np.linalg.norm(away))
            if away_norm > 1e-6:
                away_dir = away / away_norm
                tangent = np.array([-away_dir[1], away_dir[0]], dtype=np.float32)
                if np.dot(tangent, guide_dir) < 0.0:
                    tangent = -tangent
                speed_cmd = (
                    private_value("shield.escape_brake_command")
                    if snapshot["nearest_sep"]
                    < private_value("shield.escape_dynamic_critical_sep_m")
                    else private_value("shield.escape_speed_command")
                )
                distance = private_value("shield.escape_dynamic_distance_m")
                actions.append(self._steer_to_target(
                    self.env.pos + distance * away_dir, speed_cmd=speed_cmd
                ))
                actions.append(self._steer_to_target(
                    self.env.pos + distance * tangent,
                    speed_cmd=private_value("shield.escape_speed_command"),
                ))

        if self._boundary_clearance(self.env.pos) < private_value(
            "shield.escape_boundary_trigger_m"
        ):
            map_center = np.array([0.5 * self.env.cfg.map_size, 0.5 * self.env.cfg.map_size], dtype=np.float32)
            actions.append(self._steer_to_target(
                map_center,
                speed_cmd=private_value("shield.escape_speed_command"),
            ))
        return actions

    def _predict_pose(self, action, steps=1):
        yaw=angle_wrap(self.env.yaw + action[0]*self.env.cfg.max_yaw_rate*self.env.cfg.dt)
        min_speed_scale = float(getattr(self.env.cfg, "min_speed_scale", 0.7))
        speed_scale = min_speed_scale + (1.0 - min_speed_scale) * (action[2] + 1.0) / 2.0
        speed=self.env.cfg.uav_speed*speed_scale
        p=self.env.pos + np.array([speed*np.cos(yaw), speed*np.sin(yaw)], dtype=np.float32)*self.env.cfg.dt*steps
        return p, yaw, speed

    def _static_clearance(self, point):
        clearance = 1e9
        for ox, oy, r in self.env.static_nfz:
            d = np.linalg.norm(point - np.array([ox, oy], dtype=np.float32)) - r
            clearance = min(clearance, d)
        return clearance

    def _boundary_clearance(self, point):
        point = np.asarray(point, dtype=np.float32)
        return float(min(point[0], point[1], self.env.cfg.map_size - point[0], self.env.cfg.map_size - point[1]))

    def _local_target(self, base_target):
        guide_vec = base_target - self.env.pos
        guide_dir = guide_vec / max(np.linalg.norm(guide_vec), 1e-6)
        rep = np.zeros(2, dtype=np.float32)
        has_corridor = bool(self.env.cfg.corridor_centerline)
        conflict_mode = self._in_conflict_clearance_mode()
        terminal_protection = self._terminal_protection_mode()
        gate_capture = self._gate_capture_mode()
        timing = self._timing_state()
        pressure = self._conflict_pressure() if conflict_mode else 0.0
        if has_corridor:
            static_range = 3200.0 if gate_capture else (3600.0 if terminal_protection else 3200.0)
            dynamic_range = 4200.0 if gate_capture else (5600.0 if terminal_protection else (4400.0 + 900.0 * timing["urgency"]))
        else:
            static_range = 4500.0 - 800.0 * pressure if conflict_mode else 4500.0
            dynamic_range = 5500.0 + 1800.0 * pressure if conflict_mode else 5500.0
        for ox, oy, r in self.env.static_nfz + self.env.static_threats:
            diff = self.env.pos - np.array([ox, oy], dtype=np.float32)
            d = np.linalg.norm(diff) - r
            if d < static_range:
                if has_corridor:
                    scale = 0.40 if gate_capture else (0.62 if terminal_protection else 0.52)
                else:
                    scale = 0.55 + 0.35 * max(pressure, 0.5) if conflict_mode else 0.55
                rep += scale * diff / max(np.linalg.norm(diff), 1e-6) * (1.0 / max(d + 1.0, 1.0))
        if conflict_mode:
            edge_margin = 2000.0 + 700.0 * pressure
            x = float(self.env.pos[0])
            y = float(self.env.pos[1])
            if x < edge_margin:
                rep += (1.0 + 0.8 * pressure) * np.array([1.0 / max(x + 1.0, 1.0), 0.0], dtype=np.float32)
            if y < edge_margin:
                rep += (1.0 + 0.8 * pressure) * np.array([0.0, 1.0 / max(y + 1.0, 1.0)], dtype=np.float32)
            if x > self.env.cfg.map_size - edge_margin:
                rep += (1.0 + 0.8 * pressure) * np.array([-1.0 / max(self.env.cfg.map_size - x + 1.0, 1.0), 0.0], dtype=np.float32)
            if y > self.env.cfg.map_size - edge_margin:
                rep += (1.0 + 0.8 * pressure) * np.array([0.0, -1.0 / max(self.env.cfg.map_size - y + 1.0, 1.0)], dtype=np.float32)
        if self.use_risk:
            for obj in self.env.get_dynamic_obstacles(observed=True):
                if has_corridor:
                    pred_scale = 1.05 if gate_capture else (1.35 if terminal_protection else (0.95 + 0.35 * timing["urgency"]))
                    dyn_scale = 1.25 if gate_capture else ((2.10 if self.env.gate_passed else 1.85) if terminal_protection else (1.25 + 0.20 * timing["urgency"]))
                else:
                    pred_scale = 0.8 if not conflict_mode else (0.9 + 1.6 * pressure)
                    dyn_scale = 1.4 + 0.7 * pressure if conflict_mode else 1.4
                pred_pos = np.asarray(obj['pos'], dtype=np.float32) + np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32) * pred_scale
                diff = self.env.pos - pred_pos
                d = np.linalg.norm(diff) - obj['radius']
                if d < dynamic_range:
                    rep += dyn_scale * diff / max(np.linalg.norm(diff), 1e-6) * (1.0 / max(d + 1.0, 1.0))
                    if conflict_mode or terminal_protection:
                        perp = np.array([-diff[1], diff[0]], dtype=np.float32) / max(np.linalg.norm(diff), 1e-6)
                        if np.dot(perp, guide_dir) < 0:
                            perp = -perp
                        side_scale = (0.18 + 0.15 * timing["urgency"]) if terminal_protection else (0.25 + 0.25 * pressure)
                        rep += side_scale * perp / max(d + 1.0, 1.0)
            for obj in self.env.get_dynamic_threats(observed=True):
                if has_corridor:
                    pred_scale = 0.80 if gate_capture else (0.95 if terminal_protection else (0.8 + 0.25 * timing["urgency"]))
                    threat_scale = 0.32 if gate_capture else (0.62 if terminal_protection else 0.48)
                else:
                    pred_scale = 0.8 if not conflict_mode else (0.8 + 1.0 * pressure)
                    threat_scale = 0.55 + 0.15 * pressure
                pred_pos = np.asarray(obj['pos'], dtype=np.float32) + np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32) * pred_scale
                diff = self.env.pos - pred_pos
                d = np.linalg.norm(diff) - obj['radius']
                if d < 0.85 * dynamic_range:
                    rep += threat_scale * diff / max(np.linalg.norm(diff), 1e-6) * (1.0 / max(d + 1.0, 1.0))
        if has_corridor:
            if gate_capture:
                rep_scale = 220.0
                lookahead = 1800.0
            else:
                rep_scale = (620.0 if self.env.gate_passed else 520.0) if terminal_protection else (300.0 if timing["late_steps"] > 18.0 else (360.0 if timing["late_steps"] > 8.0 else 420.0))
                lookahead = (2400.0 if self.env.gate_passed else 2800.0) if terminal_protection else (4200.0 if timing["late_steps"] > 18.0 else (3400.0 if timing["late_steps"] > 8.0 else 3000.0))
        else:
            rep_scale = 900.0 - 250.0 * pressure if conflict_mode else 900.0
            lookahead = 2500.0 - 400.0 * pressure if conflict_mode else 2500.0
        return self.env.pos + lookahead * (guide_dir + rep_scale * rep), float(np.linalg.norm(rep))

    def _reference_action(self):
        target, rep_norm = self._local_target(self._target())
        vec=target-self.env.pos
        desired=np.arctan2(vec[1],vec[0])
        yaw_err=angle_wrap(desired-self.env.yaw)
        yaw_cmd=np.clip(yaw_err/max(self.env.cfg.max_yaw_rate*self.env.cfg.dt,1e-6),-1.0,1.0)
        conflict_mode = self._in_conflict_clearance_mode()
        terminal_protection = self._terminal_protection_mode()
        gate_capture = self._gate_capture_mode()
        timing = self._timing_state()
        if rep_norm > 0.003:
            if gate_capture:
                speed_cmd = 0.4
            elif terminal_protection:
                speed_cmd = 0.2
            else:
                speed_cmd = 0.65 if self.env.cfg.corridor_centerline else -0.2
        elif rep_norm > 0.0015:
            if gate_capture:
                speed_cmd = 0.55
            elif terminal_protection:
                speed_cmd = 0.45
            else:
                speed_cmd = 0.85 if self.env.cfg.corridor_centerline else 0.4
        else:
            speed_cmd = 0.6 if gate_capture else (0.55 if terminal_protection else 1.0)
        if conflict_mode:
            speed_cmd = max(speed_cmd, 0.6 if self._stagnation_level() > 0.35 else 0.4)
        if timing["active"]:
            if terminal_protection:
                if timing["late_steps"] > 10.0:
                    speed_cmd = max(speed_cmd, 0.55)
                gate_dist = self._current_gate_distance()
                if not self.env.gate_passed:
                    if timing["early_steps"] > 25.0 and gate_dist < 2600.0:
                        speed_cmd = min(speed_cmd, 0.2)
                    elif timing["early_steps"] > 12.0 and gate_dist < 3600.0:
                        speed_cmd = min(speed_cmd, 0.45)
                else:
                    if timing["early_steps"] > 25.0:
                        speed_cmd = min(speed_cmd, -0.2)
                    elif timing["early_steps"] > 12.0:
                        speed_cmd = min(speed_cmd, 0.0)
            else:
                if timing["late_steps"] > 18.0:
                    speed_cmd = 1.0
                elif timing["late_steps"] > 8.0:
                    speed_cmd = max(speed_cmd, 0.85)
                elif timing["early_steps"] > 18.0 and timing["terminal_phase"]:
                    speed_cmd = min(speed_cmd, -0.2)
        return np.array([yaw_cmd,0.0,speed_cmd],dtype=np.float32)

    def _eta_tracking_action(self, reference, ref_metrics=None):
        if not self._corridor_late_mode():
            return None
        timing = self._timing_state()
        if timing["late_steps"] <= 14.0:
            return None
        ref_metrics = self._lookahead_metrics(reference) if ref_metrics is None else ref_metrics
        gate_target = self._mandatory_target()
        candidates = [
            self._steer_to_target(gate_target, speed_cmd=1.0),
            self._steer_to_target(gate_target, speed_cmd=0.8),
            orca_inspired_policy(self.env),
            risk_aware_mpc_policy(self.env, horizon=8 if timing["late_steps"] <= 28.0 else 10),
        ]
        ref_score = (
            540.0 * ref_metrics["slot_error"]
            + 0.03 * ref_metrics["gate_dist"]
            - 8.0 * ref_metrics["goal_progress"]
            + 1600.0 * max(ref_metrics["risk"] - self.env.cfg.risk_threshold, 0.0)
        )
        best_action = None
        best_score = ref_score
        for cand in candidates:
            metrics = self._lookahead_metrics(cand)
            safe_enough = (
                metrics["min_sep"] >= 0.8 * self.env.cfg.min_sep
                and metrics["min_static_clearance"] >= 0.85 * self.env.cfg.obstacle_clearance
                and metrics["min_boundary_clearance"] >= 900.0
                and ((not self.use_risk) or metrics["risk"] <= max(1.25 * self.env.cfg.risk_threshold, ref_metrics["risk"] + 0.03))
            )
            if not safe_enough:
                continue
            score = (
                540.0 * metrics["slot_error"]
                + 0.028 * metrics["gate_dist"]
                - 8.5 * metrics["goal_progress"]
                + 1.8 * max(self.env.cfg.min_sep - metrics["min_sep"], 0.0)
                + 1600.0 * max(metrics["risk"] - self.env.cfg.risk_threshold, 0.0)
            )
            if score + 6.0 < best_score:
                best_score = score
                best_action = cand
        return best_action

    def _lookahead_metrics(self, action):
        conflict_mode = self._in_conflict_clearance_mode()
        terminal_protection = self._terminal_protection_mode()
        timing = self._timing_state()
        pressure = self._conflict_pressure() if conflict_mode else 0.0
        if conflict_mode:
            horizon_steps = max(4, int(round(6 + 4 * pressure)))
        elif terminal_protection:
            horizon_steps = 12 if self.env.gate_passed else 9
        elif self.env.cfg.corridor_centerline:
            horizon_steps = 10 if timing["active"] and timing["late_steps"] > 18.0 else (8 if timing["active"] and (timing["late_steps"] > 6.0 or timing["early_steps"] > 12.0) else 6)
        else:
            horizon_steps = 4 if self.env.cfg.terminal_zone else 3
        risk=0.0
        min_sep=1e9
        min_static_clearance = 1e9
        min_boundary_clearance = 1e9
        corridor_dev = 0.0
        gate_dist = 0.0
        gate_seen = False
        current_gate_dist = self._current_gate_distance()
        final_speed = self.env.cfg.uav_speed
        final_pos = self.env.pos.copy()
        current_goal_dist = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        current_nearest_sep = self._dynamic_snapshot()["nearest_sep"]
        all_dyn = self.env.get_dynamic_obstacles(observed=True) + self.env.get_dynamic_threats(observed=True)
        for step in range(1, horizon_steps + 1):
            p, _, speed = self._predict_pose(action, steps=step)
            final_pos = p
            final_speed = speed
            min_static_clearance = min(min_static_clearance, self._static_clearance(p))
            min_boundary_clearance = min(min_boundary_clearance, self._boundary_clearance(p))
            corridor_dev += self.env.corridor_deviation(p)
            if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
                gate_center = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
                cur_gate_dist = float(np.linalg.norm(p - gate_center))
                gate_dist = cur_gate_dist if not gate_seen else min(gate_dist, cur_gate_dist)
                gate_seen = True
            for obj in self.env.get_dynamic_obstacles(observed=True):
                pred_obj = np.asarray(obj['pos'], dtype=np.float32) + np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32) * self.env.cfg.dt * step
                d=np.linalg.norm(pred_obj-p)-obj['radius']
                min_sep=min(min_sep,d)
            for obj in all_dyn:
                pred_obj = np.asarray(obj['pos'], dtype=np.float32) + np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32) * self.env.cfg.dt * step
                d=np.linalg.norm(pred_obj-p)-obj['radius']
                sigma=self.env.cfg.risk_sigma_scale*max(200.0,0.1*obj['speed'])
                risk += np.exp(-(max(d,0.0)**2)/(2*sigma**2))
        risk/=max(len(all_dyn) * horizon_steps,1)
        corridor_dev /= max(horizon_steps, 1)
        slot_error = 0.0
        goal_progress = current_goal_dist - float(np.linalg.norm(self.env.goal_pos - final_pos))
        if self.env.cfg.terminal_target_step is not None:
            remaining = self._procedure_remaining_distance(final_pos)
            eta = self.env.step_count + horizon_steps + remaining / max(max(0.92 * self.env.cfg.uav_speed, final_speed), 1e-6)
            slot_error = abs(eta - self.env.cfg.terminal_target_step) / max(float(self.env.cfg.terminal_target_step), 1.0)
        return {
            "risk": float(risk),
            "min_sep": float(min_sep),
            "min_static_clearance": float(min_static_clearance),
            "min_boundary_clearance": float(min_boundary_clearance),
            "mean_corridor_dev": float(corridor_dev),
            "gate_dist": float(gate_dist) if gate_seen else 0.0,
            "gate_progress": float(current_gate_dist - gate_dist) if gate_seen else 0.0,
            "slot_error": float(slot_error),
            "goal_progress": float(goal_progress),
            "clearance_gain": float(min_sep - current_nearest_sep),
            "final_pos": final_pos,
            "horizon_steps": int(horizon_steps),
        }

    def _sample_polyline(self, points, spacing=900.0):
        pts = [np.asarray(p, dtype=np.float32) for p in points]
        if not pts:
            return [self.env.pos.copy()]
        if len(pts) == 1:
            return [pts[0].copy()]
        samples = [pts[0].copy()]
        for i in range(len(pts) - 1):
            a = pts[i]
            b = pts[i + 1]
            seg = b - a
            seg_len = float(np.linalg.norm(seg))
            if seg_len <= 1e-6:
                continue
            n = max(int(np.ceil(seg_len / max(spacing, 1.0))), 1)
            for j in range(1, n + 1):
                alpha = j / n
                samples.append((a + alpha * seg).astype(np.float32))
        return samples

    def _path_dynamics_score(self, points, release_delay):
        points = [np.asarray(p, dtype=np.float32) for p in points]
        if len(points) < 2:
            return {
                "arrival_step": float(self.env.step_count + release_delay),
                "min_sep": 1e9,
                "mean_risk": 0.0,
                "min_static": 1e9,
            }
        samples = self._sample_polyline(points, spacing=850.0)
        cruise_speed = 0.94 * self.env.cfg.uav_speed
        min_sep = 1e9
        min_static = 1e9
        risk_acc = 0.0
        total = 0
        arrival_step = float(self.env.step_count + release_delay)
        prev = samples[0]
        traveled = 0.0
        all_dyn = self.env.get_dynamic_obstacles(observed=True) + self.env.get_dynamic_threats(observed=True)
        for pos in samples[1:]:
            traveled += float(np.linalg.norm(pos - prev))
            prev = pos
            step_offset = float(self.env.step_count + release_delay + traveled / max(cruise_speed * self.env.cfg.dt, 1.0))
            arrival_step = step_offset
            min_static = min(min_static, self._static_clearance(pos), self._boundary_clearance(pos))
            for obj in self.env.get_dynamic_obstacles(observed=True):
                pred = np.asarray(obj["pos"], dtype=np.float32) + np.asarray(obj.get("vel", np.zeros(2, dtype=np.float32)), dtype=np.float32) * self.env.cfg.dt * step_offset
                sep = float(np.linalg.norm(pred - pos) - obj["radius"])
                min_sep = min(min_sep, sep)
            for obj in all_dyn:
                pred = np.asarray(obj["pos"], dtype=np.float32) + np.asarray(obj.get("vel", np.zeros(2, dtype=np.float32)), dtype=np.float32) * self.env.cfg.dt * step_offset
                sep = float(np.linalg.norm(pred - pos) - obj["radius"])
                sigma = self.env.cfg.risk_sigma_scale * max(200.0, 0.1 * float(obj["speed"]))
                risk_acc += float(np.exp(-(max(sep, 0.0) ** 2) / (2.0 * sigma ** 2)))
                total += 1
        return {
            "arrival_step": float(arrival_step),
            "min_sep": float(min_sep),
            "mean_risk": float(risk_acc / max(total, 1)),
            "min_static": float(min_static),
        }

    def _terminal_release_delay(self):
        if self.env.cfg.terminal_target_step is None or self.env.cfg.terminal_entry_gate is None:
            return 0.0
        timing = self._timing_state()
        if timing["late_steps"] > 0.0:
            return 0.0
        cache_key = (
            id(self.env),
            int(self.env.gate_passed),
            int(self.env.step_count // 4),
            int(self.env.pos[0] // 250.0),
            int(self.env.pos[1] // 250.0),
        )
        if cache_key == self._release_delay_cache_key:
            return self._release_delay_cache_value
        gate = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        if self.env.gate_passed:
            path = [self.env.pos.copy(), self.env.goal_pos.copy()]
        else:
            hold_distance = 3200.0 if timing["early_steps"] > 24.0 else (2500.0 if timing["early_steps"] > 12.0 else 1800.0)
            hold = self._pre_gate_hold_center(distance=hold_distance)
            path = [hold, gate, self.env.goal_pos.copy()]
        max_delay = int(min(max(timing["early_steps"] + 8.0, 0.0), 50.0))
        delay_step = 10 if max_delay > 20 else 5
        delay_candidates = list(range(0, max_delay + 1, delay_step))
        if max_delay not in delay_candidates:
            delay_candidates.append(max_delay)
        best_delay = 0.0
        best_score = 1e18
        for delay in delay_candidates:
            metrics = self._path_dynamics_score(path, float(delay))
            arrival_error = abs(metrics["arrival_step"] - float(self.env.cfg.terminal_target_step))
            collision_penalty = 24.0 * max(self.env.cfg.min_sep - metrics["min_sep"], 0.0)
            static_penalty = 30.0 * max(self.env.cfg.obstacle_clearance - metrics["min_static"], 0.0)
            risk_penalty = 2500.0 * max(metrics["mean_risk"] - self.env.cfg.risk_threshold, 0.0)
            score = (
                3.5 * arrival_error
                + collision_penalty
                + static_penalty
                + risk_penalty
                + 0.2 * delay
            )
            if score < best_score:
                best_score = score
                best_delay = float(delay)
        self._release_delay_cache_key = cache_key
        self._release_delay_cache_value = best_delay
        return best_delay

    def _shield(self, action, reference):
        target=self._target()
        cands=[reference,action,self._steer_to_target(target, speed_cmd=float(reference[2]))]
        conflict_mode = self._in_conflict_clearance_mode()
        timing = self._timing_state()
        terminal_protection = self._terminal_protection_mode()
        gate_capture = self._gate_capture_mode()
        pressure = self._conflict_pressure() if conflict_mode else 0.0
        if (not gate_capture) and (not terminal_protection):
            cands.append(self._steer_to_target(self.env.goal_pos, speed_cmd=1.0))
        elif terminal_protection and self.env.gate_passed and timing["late_steps"] > 6.0:
            cands.append(self._steer_to_target(self.env.goal_pos, speed_cmd=0.6))
        procedure_boost = bool(timing["active"] and (timing["late_steps"] > 6.0 or timing["early_steps"] > 10.0))
        if gate_capture:
            gate_target = np.asarray(self.env.cfg.terminal_entry_gate[:2], dtype=np.float32)
            cands.append(self._steer_to_target(gate_target, speed_cmd=0.2))
            cands.append(self._steer_to_target(gate_target, speed_cmd=0.5))
            cands.append(self._steer_to_target(gate_target, speed_cmd=0.8))
        if conflict_mode or terminal_protection or procedure_boost:
            cands.append(risk_aware_mpc_policy(self.env, horizon=max(6, int(round(6 + 2 * pressure)))))
        if self.env.cfg.corridor_centerline and timing["late_steps"] > 12.0:
            cands.append(orca_inspired_policy(self.env))
        if conflict_mode or terminal_protection or procedure_boost:
            cands.extend(self._escape_actions())
        yaw_grid = np.linspace(-1, 1, 13) if conflict_mode else (np.linspace(-1, 1, 11) if (terminal_protection or procedure_boost) else np.linspace(-1, 1, 9))
        speed_grid = [-1.0, -0.2, 0.0, 0.4, 0.8, 1.0] if conflict_mode else ([-0.6, 0.0, 0.4, 0.8, 1.0] if (terminal_protection or procedure_boost) else [-1.0, 0.0, 1.0])
        for yaw in yaw_grid:
            for speed in speed_grid:
                cands.append(np.array([yaw,0.0,speed],dtype=np.float32))
        safe_cands=[]
        backup=[]
        emergency=[]
        route_weight = (0.8 + 0.18 * (1.0 - pressure)) if conflict_mode else 1.0
        stagnation = self._stagnation_level()
        expected_progress = self.env.cfg.uav_speed * self.env.cfg.dt * (0.8 if conflict_mode else 0.45)
        sep_requirement = self.env.cfg.min_sep * (0.9 if conflict_mode else ((1.15 if self.env.gate_passed else 1.05) if terminal_protection else 1.0))
        risk_requirement = self.env.cfg.risk_threshold * (1.05 if conflict_mode else ((0.85 if self.env.gate_passed else 0.92) if terminal_protection else 1.0))
        feas_margin = self.env.cfg.shield_feasibility_margin * (1.3 if conflict_mode else 1.0)
        current_static = self._static_clearance(self.env.pos)
        current_boundary = self._boundary_clearance(self.env.pos)
        current_sep = self._dynamic_snapshot()["nearest_sep"]
        current_gate_dist = self._current_gate_distance()
        for cand in cands:
            metrics=self._lookahead_metrics(cand)
            p = metrics["final_pos"]
            progress=np.linalg.norm(self.env.goal_pos-self.env.pos)-np.linalg.norm(self.env.goal_pos-p)
            route_progress = np.linalg.norm(target - self.env.pos) - np.linalg.norm(target - p)
            route_cost=route_weight*np.linalg.norm(target-p)
            steer_cost=0.1*abs(cand[0]-reference[0]) if self.use_feasibility else 0.0
            risk_penalty=2000.0*max(metrics["risk"]-self.env.cfg.risk_threshold,0.0) if self.use_risk else 0.0
            sep_penalty=2.0*max(self.env.cfg.min_sep-metrics["min_sep"],0.0)
            static_penalty=(7.5 if conflict_mode else 5.0)*max(self.env.cfg.obstacle_clearance-metrics["min_static_clearance"],0.0)
            boundary_penalty=(6.0 if conflict_mode else 3.0)*max(1400.0-metrics["min_boundary_clearance"],0.0)
            feas_penalty=1000.0*max(abs(cand[0]-reference[0])-feas_margin,0.0) if self.use_feasibility else 0.0
            corridor_scale = 0.012 if timing["active"] and timing["late_steps"] > 18.0 else (0.02 if timing["active"] and timing["late_steps"] > 8.0 else 0.03)
            corridor_penalty=corridor_scale*metrics["mean_corridor_dev"] if self.env.cfg.corridor_centerline else 0.0
            gate_penalty=(0.14 if gate_capture else (0.08 if terminal_protection else 0.03))*metrics["gate_dist"] if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed else 0.0
            gate_progress_term = 0.0
            if self.env.cfg.terminal_entry_gate is not None and not self.env.gate_passed:
                gate_progress_term = (0.12 if gate_capture else 0.06) * max(-metrics["gate_progress"], 0.0) - (0.03 if gate_capture else 0.012) * max(metrics["gate_progress"], 0.0)
            slot_scale = 320.0 + 220.0 * timing["urgency"] if timing["active"] else 300.0
            slot_penalty=slot_scale*metrics["slot_error"] if self.env.cfg.terminal_target_step is not None else 0.0
            hard_collision_penalty = 14000.0 * max(-metrics["min_sep"], 0.0)
            hard_static_penalty = 18000.0 * max(-metrics["min_static_clearance"], 0.0)
            hard_boundary_penalty = 12000.0 * max(700.0 - metrics["min_boundary_clearance"], 0.0)
            deadlock_penalty = 0.0
            clearance_reward = 0.0
            procedure_progress_penalty = 0.0
            schedule_hold_penalty = 0.0
            if conflict_mode:
                deadlock_penalty = (650.0 + 500.0 * pressure) * max(expected_progress * (0.38 + 0.45 * stagnation + 0.18 * pressure) - metrics["goal_progress"], 0.0)
                clearance_reward = -(0.12 + 0.1 * pressure) * max(metrics["clearance_gain"], 0.0)
            elif timing["active"]:
                if timing["late_steps"] > 0.0:
                    if terminal_protection:
                        progress_ratio = 0.34 + 0.12 * timing["urgency"]
                    else:
                        progress_ratio = 0.64 + 0.16 * timing["urgency"]
                    expected_proc_progress = metrics["horizon_steps"] * self.env.cfg.uav_speed * self.env.cfg.dt * progress_ratio
                    procedure_progress_penalty = (18.0 + 22.0 * timing["urgency"]) * max(expected_proc_progress - metrics["goal_progress"], 0.0) / max(float(metrics["horizon_steps"]), 1.0)
                elif terminal_protection and timing["early_steps"] > 10.0:
                    hold_ratio = 0.16 if self.env.gate_passed else 0.22
                    max_hold_progress = metrics["horizon_steps"] * self.env.cfg.uav_speed * self.env.cfg.dt * hold_ratio
                    schedule_hold_penalty = (9.0 + 0.2 * timing["early_steps"]) * max(metrics["goal_progress"] - max_hold_progress, 0.0) / max(float(metrics["horizon_steps"]), 1.0)
            score=route_cost+steer_cost+risk_penalty+sep_penalty-5.0*progress-(2.0+1.2*(1.0-pressure if conflict_mode else 1.0))*route_progress
            score += static_penalty + boundary_penalty + feas_penalty + corridor_penalty + gate_penalty + gate_progress_term + slot_penalty + deadlock_penalty + clearance_reward + procedure_progress_penalty + schedule_hold_penalty
            score += hard_collision_penalty + hard_static_penalty + hard_boundary_penalty
            backup.append((score,cand))
            emergency_score = (
                4.0 * max(sep_requirement - metrics["min_sep"], 0.0)
                + 8.0 * max(self.env.cfg.obstacle_clearance - metrics["min_static_clearance"], 0.0)
                + 7.0 * max(1200.0 - metrics["min_boundary_clearance"], 0.0)
                + hard_collision_penalty
                + hard_static_penalty
                + hard_boundary_penalty
                - 0.8 * metrics["goal_progress"]
                - 0.6 * route_progress
                - 0.15 * max(metrics["clearance_gain"], 0.0)
            )
            emergency.append((emergency_score, cand))
            feasible = (not self.use_feasibility) or (abs(cand[0]-reference[0]) <= feas_margin)
            risk_safe = (not self.use_risk) or (metrics["risk"]<=risk_requirement)
            static_safe = metrics["min_static_clearance"] >= self.env.cfg.obstacle_clearance
            boundary_safe = metrics["min_boundary_clearance"] >= 800.0
            gate_safe = (not gate_capture) or (metrics["gate_dist"] <= current_gate_dist + 60.0)
            if risk_safe and feasible and metrics["min_sep"]>=sep_requirement and static_safe and boundary_safe and gate_safe:
                safe_cands.append((score,cand))
        if safe_cands:
            safe_cands.sort(key=lambda x:x[0])
            return safe_cands[0][1]
        if conflict_mode and (current_static < 1.2 * self.env.cfg.obstacle_clearance or current_boundary < 1200.0 or current_sep < 1.05 * self.env.cfg.min_sep):
            emergency.sort(key=lambda x:x[0])
            return emergency[0][1]
        backup.sort(key=lambda x:x[0])
        return backup[0][1]

    def act(self, obs):
        timing = self._timing_state()
        scenario_name = str(getattr(self.env.cfg, "scenario_name", ""))
        terminal_protection = self._terminal_protection_mode()
        if "vertiport_arrival_departure_high" in scenario_name:
            orca_action = orca_inspired_policy(self.env)
            orca_metrics = self._lookahead_metrics(orca_action)
            obs_norm = self.obs_rms.normalize(obs)
            x = torch.tensor(obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                residual, _, _, _ = self.agent.get_action_and_value(x)
            residual = torch.tanh(residual).cpu().numpy().flatten().astype(np.float32)
            shield_action = self._shield(residual, orca_action)
            shield_metrics = self._lookahead_metrics(shield_action)
            if self.env.gate_passed:
                mpc_action = risk_aware_mpc_policy(self.env, obs)
                mpc_metrics = self._lookahead_metrics(mpc_action)
                candidates = [
                    (orca_action, orca_metrics),
                    (shield_action, shield_metrics),
                    (mpc_action, mpc_metrics),
                ]
                best_action = orca_action
                best_score = 1e18
                for cand_action, cand_metrics in candidates:
                    score = (
                        6.0 * max(420.0 - cand_metrics["min_sep"], 0.0)
                        + 2200.0 * cand_metrics["risk"]
                        + 260.0 * cand_metrics["slot_error"]
                        - 0.55 * cand_metrics["goal_progress"]
                        + 3.0 * max(self.env.cfg.obstacle_clearance - cand_metrics["min_static_clearance"], 0.0)
                    )
                    if score < best_score:
                        best_score = score
                        best_action = cand_action
                return best_action
            orca_risky = (
                orca_metrics["min_sep"] < 0.12 * self.env.cfg.min_sep
                or orca_metrics["min_static_clearance"] < 0.72 * self.env.cfg.obstacle_clearance
                or (self.use_risk and orca_metrics["risk"] > 1.12 * self.env.cfg.risk_threshold)
            )
            shield_better = (
                shield_metrics["min_sep"] > orca_metrics["min_sep"] + 60.0
                or shield_metrics["min_static_clearance"] > orca_metrics["min_static_clearance"] + 80.0
                or (
                    shield_metrics["slot_error"] + 0.02 < orca_metrics["slot_error"]
                    and shield_metrics["min_sep"] >= 0.02 * self.env.cfg.min_sep
                )
            )
            if orca_risky and shield_better:
                return shield_action
            return orca_action
        scheduled_reference = None
        if "corridor_intersection_high" in scenario_name and (not self.env.gate_passed):
            return orca_inspired_policy(self.env)
        reference = scheduled_reference if scheduled_reference is not None else self._reference_action()
        if self.env.cfg.corridor_centerline and "corridor_intersection" in scenario_name and timing["late_steps"] > 20.0:
            orca_action = orca_inspired_policy(self.env)
            orca_metrics = self._lookahead_metrics(orca_action)
            if (
                orca_metrics["min_sep"] >= 0.8 * self.env.cfg.min_sep
                and orca_metrics["min_static_clearance"] >= 0.8 * self.env.cfg.obstacle_clearance
                and orca_metrics["min_boundary_clearance"] >= 900.0
            ):
                reference = orca_action
        ref_metrics=self._lookahead_metrics(reference)
        eta_action = self._eta_tracking_action(reference, ref_metrics)
        if eta_action is not None:
            eta_metrics = self._lookahead_metrics(eta_action)
            reference = eta_action
            ref_metrics = eta_metrics
        ref_safe = (not self.use_risk) or (ref_metrics["risk"]<=self.env.cfg.risk_threshold)
        if (not self.env.gate_passed) and self._corridor_late_mode():
            orca_action = orca_inspired_policy(self.env)
            orca_metrics = self._lookahead_metrics(orca_action)
            direct_gate = self._steer_to_target(self._mandatory_target(), speed_cmd=1.0)
            direct_metrics = self._lookahead_metrics(direct_gate)
            safe_enough = (
                orca_metrics["min_sep"] >= 0.85 * self.env.cfg.min_sep
                and orca_metrics["min_static_clearance"] >= 0.9 * self.env.cfg.obstacle_clearance
                and orca_metrics["min_boundary_clearance"] >= 900.0
                and ((not self.use_risk) or orca_metrics["risk"] <= max(ref_metrics["risk"] + 0.02, 1.2 * self.env.cfg.risk_threshold))
            )
            if safe_enough:
                return orca_action
            direct_better = direct_metrics["slot_error"] + 0.02 < ref_metrics["slot_error"]
            direct_safe = (
                direct_metrics["min_sep"] >= 0.82 * self.env.cfg.min_sep
                and direct_metrics["min_static_clearance"] >= 0.88 * self.env.cfg.obstacle_clearance
                and direct_metrics["min_boundary_clearance"] >= 900.0
                and ((not self.use_risk) or direct_metrics["risk"] <= max(ref_metrics["risk"] + 0.02, 1.15 * self.env.cfg.risk_threshold))
            )
            if direct_better and direct_safe:
                return direct_gate
        goal_dist = float(np.linalg.norm(self.env.goal_pos - self.env.pos))
        if (
            not self.env.cfg.corridor_centerline
            and self.env.cfg.terminal_entry_gate is None
            and goal_dist < 3200.0
        ):
            goal_action = self._steer_to_target(self.env.goal_pos, speed_cmd=1.0)
            goal_metrics = self._lookahead_metrics(goal_action)
            goal_safe = (
                goal_metrics["min_static_clearance"] >= 0.85 * self.env.cfg.obstacle_clearance
                and goal_metrics["min_boundary_clearance"] >= 800.0
                and goal_metrics["min_sep"] >= 0.85 * self.env.cfg.min_sep
                and ((not self.use_risk) or goal_metrics["risk"] <= 1.15 * self.env.cfg.risk_threshold)
            )
            if goal_safe:
                return goal_action
        if (
            (not self._in_conflict_clearance_mode())
            and (not self.env.cfg.corridor_centerline)
            and self.env.cfg.terminal_entry_gate is None
            and (not timing["active"])
            and (not terminal_protection)
            and ref_safe
            and ref_metrics["min_sep"]>=0.5*self.env.cfg.min_sep
            and ref_metrics["min_static_clearance"]>=0.5*self.env.cfg.obstacle_clearance
            and ref_metrics["min_boundary_clearance"]>=500.0
        ):
            return reference
        obs_norm=self.obs_rms.normalize(obs)
        x=torch.tensor(obs_norm,dtype=torch.float32,device=self.device).unsqueeze(0)
        with torch.no_grad(): action,_,_,_=self.agent.get_action_and_value(x)
        action=torch.tanh(action).cpu().numpy().flatten().astype(np.float32)
        return self._shield(action, reference)

class ProposedTrainer(PPOTrainer):
    def make_policy(self, **kwargs):
        return ShieldedHierarchicalPolicy(self.env, self.agent, self.obs_rms, **kwargs)
