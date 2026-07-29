import numpy as np

try:
    from .strategic import polyline_lookahead, reference_waypoints
    from .utils import angle_wrap
except ImportError:
    from strategic import polyline_lookahead, reference_waypoints
    from utils import angle_wrap


class _MCTSNode:
    def __init__(self, pos, yaw, time_offset, gate_reached, action=None, parent=None):
        self.pos = np.asarray(pos, dtype=np.float32)
        self.yaw = float(yaw)
        self.time_offset = int(time_offset)
        self.gate_reached = bool(gate_reached)
        self.action = None if action is None else np.asarray(action, dtype=np.float32)
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.untried_actions = None


def _steer(env, target, speed_cmd=1.0):
    return _steer_state(env, env.pos, env.yaw, target, speed_cmd)


def _steer_state(env, pos, yaw, target, speed_cmd=1.0):
    vec = np.asarray(target, dtype=np.float32) - np.asarray(pos, dtype=np.float32)
    desired = np.arctan2(vec[1], vec[0])
    yaw_err = angle_wrap(desired - yaw)
    yaw_cmd = np.clip(yaw_err / max(env.cfg.max_yaw_rate * env.cfg.dt, 1e-6), -1.0, 1.0)
    return np.array([yaw_cmd, 0.0, np.clip(speed_cmd, -1.0, 1.0)], dtype=np.float32)


def _velocity_from_action(env, yaw, action):
    next_yaw = angle_wrap(yaw + float(action[0]) * env.cfg.max_yaw_rate * env.cfg.dt)
    min_speed_scale = float(getattr(env.cfg, "min_speed_scale", 0.7))
    speed_scale = min_speed_scale + (1.0 - min_speed_scale) * (float(action[2]) + 1.0) / 2.0
    speed = env.cfg.uav_speed * speed_scale
    vel = np.array([speed * np.cos(next_yaw), speed * np.sin(next_yaw)], dtype=np.float32)
    return vel, next_yaw, speed


def _mandatory_target(env):
    if env.cfg.terminal_entry_gate is not None and not getattr(env, "gate_passed", False):
        return np.array(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
    return env.goal_pos


def _route_target(env):
    mandatory = _mandatory_target(env)
    wps = reference_waypoints(env, target_pos=mandatory)
    return wps[min(1, len(wps) - 1)]


def _own_velocity(env):
    return np.array([np.cos(env.yaw), np.sin(env.yaw)], dtype=np.float32) * float(getattr(env, "current_speed", env.cfg.uav_speed))


def _corridor_target(env):
    if env.cfg.corridor_centerline:
        return _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False))
    return _route_target(env)


def _predict_dynamic(obj, dt_steps, dt):
    return np.asarray(obj["pos"], dtype=np.float32) + np.asarray(obj.get("vel", np.zeros(2, dtype=np.float32)), dtype=np.float32) * dt * dt_steps


def _simulate_step(env, pos, yaw, action):
    vel, next_yaw, speed = _velocity_from_action(env, yaw, action)
    pos = np.asarray(pos, dtype=np.float32) + vel * env.cfg.dt
    return pos.astype(np.float32), next_yaw, speed


def _static_clearance(env, pos):
    clearance = 1e9
    pos = np.asarray(pos, dtype=np.float32)
    for ox, oy, r in env.static_nfz:
        clearance = min(clearance, float(np.linalg.norm(pos - np.array([ox, oy], dtype=np.float32)) - r))
    return clearance


def _corridor_deviation_from_cfg(env, pos):
    if env.cfg.corridor_centerline:
        pts = [np.asarray(p, dtype=np.float32) for p in env.cfg.corridor_centerline]
    else:
        pts = [env.start_pos, env.goal_pos]
    if len(pts) == 1:
        return float(np.linalg.norm(np.asarray(pos, dtype=np.float32) - pts[0]))
    pos = np.asarray(pos, dtype=np.float32)
    best = 1e9
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        seg = b - a
        denom = float(np.dot(seg, seg))
        if denom <= 1e-6:
            dist = float(np.linalg.norm(pos - a))
        else:
            t = float(np.clip(np.dot(pos - a, seg) / denom, 0.0, 1.0))
            proj = a + t * seg
            dist = float(np.linalg.norm(pos - proj))
        best = min(best, dist)
    return best


def _update_gate_state(env, pos, gate_reached):
    if gate_reached or env.cfg.terminal_entry_gate is None:
        return gate_reached
    gate_center = np.array(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
    gate_radius = float(env.cfg.terminal_entry_gate[2])
    return bool(np.linalg.norm(np.asarray(pos, dtype=np.float32) - gate_center) <= gate_radius)


def _procedure_target_for_state(env, pos, gate_reached):
    if env.cfg.corridor_centerline:
        pts = [np.asarray(p, dtype=np.float32) for p in env.cfg.corridor_centerline]
        if env.cfg.terminal_entry_gate is not None and not gate_reached:
            gate = np.asarray(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
            for idx, pt in enumerate(pts):
                if np.linalg.norm(pt - gate) <= 1.0:
                    pts = pts[: idx + 1]
                    break
            else:
                pts.append(gate)
        return polyline_lookahead(pts, np.asarray(pos, dtype=np.float32), lookahead=2500.0 if env.cfg.terminal_zone else 2200.0)
    if env.cfg.terminal_entry_gate is not None and not gate_reached:
        return np.array(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
    return env.goal_pos


def _dynamic_metrics_at_state(env, pos, step_offset):
    min_sep = 1e9
    risk = 0.0
    dyn_all = env.get_dynamic_obstacles(observed=True) + env.get_dynamic_threats(observed=True)
    for obj in dyn_all:
        pred = _predict_dynamic(obj, step_offset, env.cfg.dt)
        sep = float(np.linalg.norm(pred - np.asarray(pos, dtype=np.float32)) - obj["radius"])
        min_sep = min(min_sep, sep)
        sigma = env.cfg.risk_sigma_scale * max(200.0, 0.1 * obj["speed"])
        risk += float(np.exp(-(max(sep, 0.0) ** 2) / (2.0 * sigma ** 2)))
    risk /= max(len(dyn_all), 1)
    return float(min_sep), float(risk)


def _normalized_slot_error(env, pos, step_offset):
    if env.cfg.terminal_target_step is None:
        return 0.0
    goal_dist = float(np.linalg.norm(env.goal_pos - np.asarray(pos, dtype=np.float32)))
    eta = env.step_count + step_offset + goal_dist / max(env.cfg.uav_speed, 1e-6)
    return float(abs(eta - env.cfg.terminal_target_step) / max(float(env.cfg.terminal_target_step), 1.0))


def _planning_cost(env, pos, step_offset, gate_reached):
    pos = np.asarray(pos, dtype=np.float32)
    goal_dist = float(np.linalg.norm(env.goal_pos - pos))
    corridor_dev = _corridor_deviation_from_cfg(env, pos)
    static_clear = _static_clearance(env, pos)
    min_sep, dynamic_risk = _dynamic_metrics_at_state(env, pos, step_offset)
    cost = 0.004 * goal_dist + 0.015 * corridor_dev
    cost += 1800.0 * max(dynamic_risk - env.cfg.risk_threshold, 0.0)
    cost += 1.2 * max(env.cfg.min_sep - min_sep, 0.0)
    cost += 3.0 * max(env.cfg.obstacle_clearance - static_clear, 0.0)
    if static_clear < 0.0:
        cost += 20000.0
    if env.cfg.terminal_entry_gate is not None and not gate_reached:
        gate_center = np.array(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        cost += 0.02 * float(np.linalg.norm(pos - gate_center))
    cost += 220.0 * _normalized_slot_error(env, pos, step_offset)
    return float(cost), float(min_sep), float(dynamic_risk), float(static_clear), float(corridor_dev)


def _sample_tree_point(env, target):
    r = np.random.rand()
    if r < 0.28:
        return np.asarray(target, dtype=np.float32).copy()
    if env.cfg.corridor_centerline and r < 0.58:
        pts = [np.asarray(p, dtype=np.float32) for p in env.cfg.corridor_centerline]
        seg_idx = np.random.randint(0, len(pts) - 1)
        alpha = np.random.rand()
        return pts[seg_idx] + alpha * (pts[seg_idx + 1] - pts[seg_idx])
    sample = np.random.uniform(0.0, env.cfg.map_size, size=2).astype(np.float32)
    return 0.35 * sample + 0.65 * np.asarray(target, dtype=np.float32)


def _edge_metrics(env, start, end, start_step, gate_reached, samples=7):
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    travel_dist = float(np.linalg.norm(end - start))
    if travel_dist <= 1e-6:
        return {"safe": True, "edge_cost": 0.0, "time_steps": 1, "gate_reached": gate_reached}
    travel_steps = max(int(np.ceil(travel_dist / max(env.cfg.uav_speed * env.cfg.dt, 1.0))), 1)
    uncertainty_margin = 0.35 * env.cfg.prediction_noise_std + 100.0 * env.cfg.risk_sigma_scale
    gate_state = bool(gate_reached)
    edge_cost = 0.0
    min_sep = 1e9
    min_static = 1e9
    mean_risk = 0.0
    for idx in range(1, samples + 1):
        alpha = idx / samples
        pos = start + alpha * (end - start)
        step_offset = start_step + max(int(np.ceil(alpha * travel_steps)), 1)
        gate_state = _update_gate_state(env, pos, gate_state)
        cost, sep, risk, static_clear, corridor_dev = _planning_cost(env, pos, step_offset, gate_state)
        edge_cost += cost + 0.02 * corridor_dev
        min_sep = min(min_sep, sep)
        min_static = min(min_static, static_clear)
        mean_risk += risk
    mean_risk /= max(samples, 1)
    safe = min_static >= env.cfg.obstacle_clearance and (min_sep - uncertainty_margin) >= 0.85 * env.cfg.min_sep and mean_risk <= 1.15 * env.cfg.risk_threshold
    return {
        "safe": bool(safe),
        "edge_cost": float(edge_cost + travel_dist),
        "time_steps": int(travel_steps),
        "gate_reached": gate_state,
    }


def _recover_tree_path(nodes, idx):
    path = []
    while idx >= 0:
        path.append(np.asarray(nodes[idx]["pos"], dtype=np.float32))
        idx = nodes[idx]["parent"]
    return path[::-1]


def _risk_aware_mpc_policy_scalar(env, obs=None, horizon=6):
    target = _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False))
    ref_action = _steer(env, target, 1.0)
    candidate_actions = []
    for yaw in [-1.0, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0]:
        for speed in [-1.0, -0.2, 0.4, 1.0]:
            candidate_actions.append(np.array([np.clip(ref_action[0] + yaw, -1.0, 1.0), 0.0, speed], dtype=np.float32))
    best_cost = 1e18
    best_action = ref_action
    for cand in candidate_actions:
        pos = env.pos.copy().astype(np.float32)
        yaw = float(env.yaw)
        cost = 0.0
        gate_reached = getattr(env, "gate_passed", False)
        for step in range(1, horizon + 1):
            pos, yaw, _ = _simulate_step(env, pos, yaw, cand)
            gate_reached = _update_gate_state(env, pos, gate_reached)
            goal_dist = float(np.linalg.norm(env.goal_pos - pos))
            progress = float(np.linalg.norm(env.goal_pos - env.pos) - goal_dist)
            step_cost, _, _, _, _ = _planning_cost(env, pos, step, gate_reached)
            cost += step_cost - 2.0 * progress
        cost += 0.25 * abs(float(cand[0]) - float(ref_action[0]))
        if cost < best_cost:
            best_cost = cost
            best_action = cand
    return best_action.astype(np.float32)


def _corridor_deviation_batch(env, positions):
    if env.cfg.corridor_centerline:
        points = [np.asarray(point, dtype=np.float32) for point in env.cfg.corridor_centerline]
    else:
        points = [env.start_pos, env.goal_pos]
    if len(points) == 1:
        return np.linalg.norm(positions - points[0], axis=1)
    minimum = np.full(positions.shape[0], np.inf, dtype=np.float32)
    for start, end in zip(points[:-1], points[1:]):
        segment = end - start
        denominator = float(np.dot(segment, segment))
        if denominator <= 1e-6:
            distance = np.linalg.norm(positions - start, axis=1)
        else:
            fraction = np.clip(
                np.sum((positions - start) * segment, axis=1) / denominator,
                0.0,
                1.0,
            )
            projection = start + fraction[:, None] * segment
            distance = np.linalg.norm(positions - projection, axis=1)
        minimum = np.minimum(minimum, distance)
    return minimum


def risk_aware_mpc_policy(env, obs=None, horizon=6):
    target = _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False))
    ref_action = _steer(env, target, 1.0)
    candidates = np.asarray([
        [np.clip(ref_action[0] + yaw, -1.0, 1.0), 0.0, speed]
        for yaw in (-1.0, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0)
        for speed in (-1.0, -0.2, 0.4, 1.0)
    ], dtype=np.float32)
    count = candidates.shape[0]
    positions = np.broadcast_to(env.pos, (count, 2)).copy().astype(np.float32)
    yaws = np.full(count, float(env.yaw), dtype=np.float64)
    min_speed_scale = float(getattr(env.cfg, "min_speed_scale", 0.7))
    speeds = np.asarray([
        env.cfg.uav_speed
        * (
            min_speed_scale
            + (1.0 - min_speed_scale) * (float(action[2]) + 1.0) / 2.0
        )
        for action in candidates
    ], dtype=np.float64)
    gate_reached = np.full(count, bool(getattr(env, "gate_passed", False)), dtype=bool)
    costs = np.zeros(count, dtype=np.float64)
    current_goal_distance = float(np.linalg.norm(env.goal_pos - env.pos))
    dynamic = env.get_dynamic_obstacles(observed=True) + env.get_dynamic_threats(observed=True)
    if env.static_nfz:
        static = np.asarray(env.static_nfz, dtype=np.float32)
    else:
        static = None
    gate = (
        np.asarray(env.cfg.terminal_entry_gate[:2], dtype=np.float32)
        if env.cfg.terminal_entry_gate is not None
        else None
    )

    for step in range(1, int(horizon) + 1):
        yaws = (
            yaws
            + candidates[:, 0].astype(np.float64)
            * env.cfg.max_yaw_rate
            * env.cfg.dt
            + np.pi
        ) % (2.0 * np.pi) - np.pi
        velocities = np.stack(
            (speeds * np.cos(yaws), speeds * np.sin(yaws)), axis=1
        ).astype(np.float32)
        positions = (positions + velocities * env.cfg.dt).astype(np.float32)

        if gate is not None:
            gate_reached |= (
                np.linalg.norm(positions - gate, axis=1)
                <= float(env.cfg.terminal_entry_gate[2])
            )
        goal_distance = np.linalg.norm(env.goal_pos - positions, axis=1)
        progress = current_goal_distance - goal_distance
        corridor_deviation = _corridor_deviation_batch(env, positions)

        if static is None:
            static_clearance = np.full(count, 1e9, dtype=np.float32)
        else:
            static_clearance = np.min(
                np.linalg.norm(
                    positions[:, None, :] - static[None, :, :2], axis=2
                )
                - static[None, :, 2],
                axis=1,
            )

        if dynamic:
            predicted = np.stack([
                _predict_dynamic(obj, step, env.cfg.dt) for obj in dynamic
            ], axis=0)
            radii = np.asarray([obj["radius"] for obj in dynamic], dtype=np.float32)
            separation = (
                np.linalg.norm(
                    positions[:, None, :] - predicted[None, :, :], axis=2
                )
                - radii[None, :]
            )
            min_separation = np.min(separation, axis=1)
            sigmas = np.asarray([
                env.cfg.risk_sigma_scale * max(200.0, 0.1 * obj["speed"])
                for obj in dynamic
            ], dtype=np.float32)
            dynamic_risk = np.mean(
                np.exp(
                    -(np.maximum(separation, 0.0) ** 2)
                    / (2.0 * sigmas[None, :] ** 2)
                ),
                axis=1,
            )
        else:
            min_separation = np.full(count, 1e9, dtype=np.float32)
            dynamic_risk = np.zeros(count, dtype=np.float32)

        step_cost = 0.004 * goal_distance + 0.015 * corridor_deviation
        step_cost += 1800.0 * np.maximum(dynamic_risk - env.cfg.risk_threshold, 0.0)
        step_cost += 1.2 * np.maximum(env.cfg.min_sep - min_separation, 0.0)
        step_cost += 3.0 * np.maximum(env.cfg.obstacle_clearance - static_clearance, 0.0)
        step_cost += np.where(static_clearance < 0.0, 20000.0, 0.0)
        if gate is not None:
            step_cost += np.where(
                gate_reached,
                0.0,
                0.02 * np.linalg.norm(positions - gate, axis=1),
            )
        if env.cfg.terminal_target_step is not None:
            eta = (
                env.step_count
                + step
                + goal_distance / max(env.cfg.uav_speed, 1e-6)
            )
            normalized_slot_error = np.abs(eta - env.cfg.terminal_target_step) / max(
                float(env.cfg.terminal_target_step), 1.0
            )
            step_cost += 220.0 * normalized_slot_error
        costs += step_cost - 2.0 * progress

    costs += 0.25 * np.abs(candidates[:, 0] - float(ref_action[0]))
    return candidates[int(np.argmin(costs))].astype(np.float32)


def cc_rrt_star_policy(env, obs=None, samples=140, step_len=1800.0, rewire_radius=2600.0):
    target = _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False))
    root_gate = getattr(env, "gate_passed", False)
    nodes = [{
        "pos": env.pos.copy().astype(np.float32),
        "parent": -1,
        "cost": 0.0,
        "time_offset": 0,
        "gate_reached": root_gate,
    }]
    for _ in range(samples):
        sample = _sample_tree_point(env, target)
        nearest = min(range(len(nodes)), key=lambda i: float(np.linalg.norm(nodes[i]["pos"] - sample)))
        nearest_pos = nodes[nearest]["pos"]
        direction = sample - nearest_pos
        dist = float(np.linalg.norm(direction))
        if dist <= 1e-6:
            continue
        new_pos = nearest_pos + direction / dist * min(step_len, dist)
        edge = _edge_metrics(env, nearest_pos, new_pos, nodes[nearest]["time_offset"], nodes[nearest]["gate_reached"])
        if not edge["safe"]:
            continue
        near_nodes = [i for i in range(len(nodes)) if float(np.linalg.norm(nodes[i]["pos"] - new_pos)) <= rewire_radius]
        best_parent = nearest
        best_edge = edge
        best_cost = nodes[nearest]["cost"] + edge["edge_cost"]
        for idx in near_nodes:
            cand_edge = _edge_metrics(env, nodes[idx]["pos"], new_pos, nodes[idx]["time_offset"], nodes[idx]["gate_reached"])
            if cand_edge["safe"]:
                cand_cost = nodes[idx]["cost"] + cand_edge["edge_cost"]
                if cand_cost < best_cost:
                    best_parent = idx
                    best_edge = cand_edge
                    best_cost = cand_cost
        nodes.append({
            "pos": new_pos.astype(np.float32),
            "parent": best_parent,
            "cost": best_cost,
            "time_offset": nodes[best_parent]["time_offset"] + best_edge["time_steps"],
            "gate_reached": best_edge["gate_reached"],
        })
        new_idx = len(nodes) - 1
        for idx in near_nodes:
            if idx == 0:
                continue
            cand_edge = _edge_metrics(env, new_pos, nodes[idx]["pos"], nodes[new_idx]["time_offset"], nodes[new_idx]["gate_reached"])
            if cand_edge["safe"]:
                cand_cost = nodes[new_idx]["cost"] + cand_edge["edge_cost"]
                if cand_cost < nodes[idx]["cost"]:
                    nodes[idx]["parent"] = new_idx
                    nodes[idx]["cost"] = cand_cost
    best_idx = 0
    best_score = 1e18
    for idx, node in enumerate(nodes):
        goal_dist = float(np.linalg.norm(target - node["pos"]))
        terminal_bias = 0.0 if node["gate_reached"] or env.cfg.terminal_entry_gate is None else 3000.0
        score = node["cost"] + 0.8 * goal_dist + terminal_bias
        if score < best_score:
            best_score = score
            best_idx = idx
    path = _recover_tree_path(nodes, best_idx)
    if len(path) > 1:
        return _steer(env, path[1], 1.0)
    return _steer(env, target, 1.0)


def astar_policy(env, obs=None):
    target = _route_target(env)
    return _steer(env, target, 1.0)


def rrtstar_policy(env, obs=None, samples=150):
    best = env.goal_pos
    best_score = 1e18
    for _ in range(samples):
        s = np.random.uniform(0, env.cfg.map_size, 2)
        score = np.linalg.norm(env.goal_pos - s) + 0.2 * np.linalg.norm(env.pos - s)
        for ox, oy, r in env.static_nfz:
            d = np.linalg.norm(s - np.array([ox, oy])) - r
            score += 1e6 if d < 0 else 1000 / (d + 1)
        if score < best_score:
            best_score = score
            best = s
    return _steer(env, best.astype(np.float32), 1.0)


def apf_policy(env, obs=None):
    goal_vec = env.goal_pos - env.pos
    goal_dir = goal_vec / max(np.linalg.norm(goal_vec), 1e-6)
    rep = np.zeros(2, dtype=np.float32)
    for ox, oy, r in env.static_nfz + env.static_threats:
        diff = env.pos - np.array([ox, oy], dtype=np.float32)
        d = np.linalg.norm(diff) - r
        if d < 4000.0:
            rep += diff / max(np.linalg.norm(diff), 1e-6) * (1.0 / max(d + 1.0, 1.0))
    for obj in env.get_dynamic_obstacles(observed=True) + env.get_dynamic_threats(observed=True):
        diff = env.pos - obj["pos"]
        d = np.linalg.norm(diff) - obj["radius"]
        if d < 5000.0:
            rep += 1.5 * diff / max(np.linalg.norm(diff), 1e-6) * (1.0 / max(d + 1.0, 1.0))
    target = env.pos + 2500.0 * (goal_dir + 600.0 * rep)
    speed_cmd = 0.5 if np.linalg.norm(rep) > 0.003 else 1.0
    return _steer(env, target.astype(np.float32), speed_cmd)


def orca_inspired_policy(env, obs=None, horizon=18.0):
    target = _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False))
    goal_vec = target - env.pos
    goal_dir = goal_vec / max(np.linalg.norm(goal_vec), 1e-6)
    preferred_speed = env.cfg.uav_speed
    preferred_vel = goal_dir * preferred_speed
    candidate_vels = [preferred_vel]
    goal_heading = float(np.arctan2(goal_dir[1], goal_dir[0]))
    for angle_offset in np.linspace(-1.2, 1.2, 13):
        heading = goal_heading + angle_offset
        for scale in [0.2, 0.5, 0.8, 1.0]:
            candidate_vels.append(np.array([np.cos(heading), np.sin(heading)], dtype=np.float32) * preferred_speed * scale)
    candidate_vels.append(np.zeros(2, dtype=np.float32))
    best_cost = 1e18
    best_vel = preferred_vel
    safety_margin = env.cfg.min_sep * 0.6
    for cand_vel in candidate_vels:
        cost = 0.02 * float(np.linalg.norm(cand_vel - preferred_vel))
        for obj in env.get_dynamic_obstacles(observed=True) + env.get_dynamic_threats(observed=True):
            rel_pos = np.asarray(obj["pos"], dtype=np.float32) - env.pos
            rel_vel = cand_vel - np.asarray(obj.get("vel", np.zeros(2, dtype=np.float32)), dtype=np.float32)
            rel_speed_sq = float(np.dot(rel_vel, rel_vel))
            if rel_speed_sq <= 1e-6:
                ttc = 0.0
            else:
                ttc = float(np.dot(rel_pos, rel_vel)) / rel_speed_sq
            if ttc < 0.0 or ttc > horizon:
                continue
            closest = rel_pos - rel_vel * ttc
            closest_dist = float(np.linalg.norm(closest))
            combined_radius = obj["radius"] + safety_margin
            if closest_dist < combined_radius:
                violation = (combined_radius - closest_dist) / max(combined_radius, 1.0)
                cost += 3500.0 * violation + 400.0 / max(ttc + 1.0, 1.0)
        preview_pos = env.pos + cand_vel / max(np.linalg.norm(cand_vel), 1e-6) * 2200.0 if np.linalg.norm(cand_vel) > 1e-6 else env.pos.copy()
        static_clear = _static_clearance(env, preview_pos)
        cost += 2.0 * max(env.cfg.obstacle_clearance - static_clear, 0.0)
        cost += 0.01 * _corridor_deviation_from_cfg(env, preview_pos)
        if cost < best_cost:
            best_cost = cost
            best_vel = cand_vel
    speed = float(np.linalg.norm(best_vel))
    speed_scale = np.clip(speed / max(preferred_speed, 1e-6), 0.0, 1.0)
    speed_cmd = np.clip((speed_scale - 0.7) / 0.15 - 1.0, -1.0, 1.0)
    target = env.pos + best_vel / max(np.linalg.norm(best_vel), 1e-6) * 2200.0 if np.linalg.norm(best_vel) > 1e-6 else target
    return _steer(env, target.astype(np.float32), speed_cmd)


def _candidate_actions_for_state(env, pos, yaw, gate_reached):
    target = _procedure_target_for_state(env, pos, gate_reached)
    ref_action = _steer_state(env, pos, yaw, target, 1.0)
    actions = []
    for yaw_offset in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        for speed in [-0.2, 0.4, 1.0]:
            actions.append(np.array([np.clip(ref_action[0] + yaw_offset, -1.0, 1.0), 0.0, speed], dtype=np.float32))
    return actions


def _simulate_transition(env, pos, yaw, gate_reached, time_offset, action):
    next_pos, next_yaw, _ = _simulate_step(env, pos, yaw, action)
    next_time = time_offset + 1
    next_gate = _update_gate_state(env, next_pos, gate_reached)
    current_goal = float(np.linalg.norm(env.goal_pos - np.asarray(pos, dtype=np.float32)))
    next_goal = float(np.linalg.norm(env.goal_pos - next_pos))
    progress = current_goal - next_goal
    cost, min_sep, risk, static_clear, corridor_dev = _planning_cost(env, next_pos, next_time, next_gate)
    reward = 5.0 * progress - 0.004 * cost
    reward += 0.05 * max(min_sep, 0.0) / max(env.cfg.min_sep, 1.0)
    reward -= 0.01 * corridor_dev
    if static_clear < 0.0:
        reward -= 120.0
    if next_goal <= env.cfg.goal_tolerance:
        reward += 180.0
    return next_pos, next_yaw, next_gate, next_time, float(reward)


def _rollout_value(env, pos, yaw, gate_reached, time_offset, depth_limit):
    total = 0.0
    discount = 1.0
    cur_pos = np.asarray(pos, dtype=np.float32).copy()
    cur_yaw = float(yaw)
    cur_gate = bool(gate_reached)
    cur_time = int(time_offset)
    for _ in range(depth_limit):
        actions = _candidate_actions_for_state(env, cur_pos, cur_yaw, cur_gate)
        best_action = None
        best_score = -1e18
        for action in actions[:7]:
            next_pos, next_yaw, next_gate, next_time, reward = _simulate_transition(env, cur_pos, cur_yaw, cur_gate, cur_time, action)
            heuristic = -0.004 * float(np.linalg.norm(env.goal_pos - next_pos))
            score = reward + heuristic
            if score > best_score:
                best_score = score
                best_action = action
        if best_action is None:
            break
        cur_pos, cur_yaw, cur_gate, cur_time, reward = _simulate_transition(env, cur_pos, cur_yaw, cur_gate, cur_time, best_action)
        total += discount * reward
        if float(np.linalg.norm(env.goal_pos - cur_pos)) <= env.cfg.goal_tolerance:
            break
        discount *= 0.95
    return float(total)


def mcts_policy(env, obs=None, iterations=55, depth_limit=6, explore_c=1.1):
    root = _MCTSNode(env.pos, env.yaw, 0, getattr(env, "gate_passed", False))
    root.untried_actions = _candidate_actions_for_state(env, root.pos, root.yaw, root.gate_reached)
    for _ in range(iterations):
        node = root
        path = [root]
        total_reward = 0.0
        while node.untried_actions == [] and node.children and node.time_offset < depth_limit:
            parent_visits = max(node.visits, 1)
            node = max(
                node.children,
                key=lambda child: (child.value_sum / max(child.visits, 1)) + explore_c * np.sqrt(np.log(parent_visits + 1.0) / max(child.visits, 1)),
            )
            total_reward += _simulate_transition(env, node.parent.pos, node.parent.yaw, node.parent.gate_reached, node.parent.time_offset, node.action)[4]
            path.append(node)
        if node.time_offset < depth_limit and node.untried_actions is None:
            node.untried_actions = _candidate_actions_for_state(env, node.pos, node.yaw, node.gate_reached)
        if node.time_offset < depth_limit and node.untried_actions:
            action = node.untried_actions.pop(np.random.randint(0, len(node.untried_actions)))
            next_pos, next_yaw, next_gate, next_time, reward = _simulate_transition(env, node.pos, node.yaw, node.gate_reached, node.time_offset, action)
            child = _MCTSNode(next_pos, next_yaw, next_time, next_gate, action=action, parent=node)
            child.untried_actions = _candidate_actions_for_state(env, child.pos, child.yaw, child.gate_reached) if child.time_offset < depth_limit else []
            node.children.append(child)
            node = child
            path.append(node)
            total_reward += reward
        rollout_depth = max(depth_limit - node.time_offset, 0)
        total_reward += _rollout_value(env, node.pos, node.yaw, node.gate_reached, node.time_offset, rollout_depth)
        for item in path:
            item.visits += 1
            item.value_sum += total_reward
    if not root.children:
        return _steer(env, _procedure_target_for_state(env, env.pos, getattr(env, "gate_passed", False)), 1.0)
    best_child = max(root.children, key=lambda child: child.visits)
    return best_child.action.astype(np.float32)


def deterministic_constrained_policy(env, obs=None):
    rep = np.zeros(2, dtype=np.float32)
    for obj in env.get_dynamic_obstacles(observed=True) + env.get_dynamic_threats(observed=True):
        diff = env.pos - obj["pos"]
        d = np.linalg.norm(diff) - obj["radius"]
        if d < 3000:
            rep += diff / (max(np.linalg.norm(diff), 1e-6) ** 2)
    target = env.pos + (env.goal_pos - env.pos) + 2_000_000.0 * rep
    action = _steer(env, target, 0.7)
    action[0] = np.clip(action[0], -0.7, 0.7)
    return action
