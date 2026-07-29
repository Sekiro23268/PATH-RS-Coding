from __future__ import annotations

import numpy as np

try:
    from .base_config import EnvConfig
    from .utils import angle_wrap
except ImportError:
    from base_config import EnvConfig
    from utils import angle_wrap


def _segment_distance(point, start, end):
    point = np.asarray(point, dtype=np.float32)
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    seg = end - start
    denom = float(np.dot(seg, seg))
    if denom <= 1e-6:
        return float(np.linalg.norm(point - start))
    t = float(np.clip(np.dot(point - start, seg) / denom, 0.0, 1.0))
    proj = start + t * seg
    return float(np.linalg.norm(point - proj))


class SimpleBox:
    def __init__(self, low, high, shape, dtype):
        self.low = low; self.high = high; self.shape = shape; self.dtype = dtype

class UrbanAirspaceEnv:
    def __init__(self, cfg: EnvConfig | None = None, use_pbrs=True, use_fluid=True):
        self.cfg = cfg or EnvConfig()
        self.use_pbrs = use_pbrs
        self.use_fluid = use_fluid
        self.action_space = SimpleBox(-1.0, 1.0, (3,), np.float32)
        obs_dim = 14 if use_fluid else 12
        self.observation_space = SimpleBox(-np.inf, np.inf, (obs_dim,), np.float32)
        self.start_pos = np.zeros(2, np.float32)
        self.goal_pos = np.zeros(2, np.float32)
        self.pos = np.zeros(2, np.float32)
        self.z = 0.5
        self.yaw = 0.0
        self.yaw_rate = 0.0
        self.vz = 0.0
        self.current_speed = self.cfg.uav_speed
        self.step_count = 0
        self.static_nfz = []
        self.static_threats = []
        self.dyn_obs_list = []
        self.dyn_threat_list = []
        self.observed_dyn_obs_list = []
        self.observed_dyn_threat_list = []
        self.terrain_phase_x = 0.0
        self.terrain_phase_y = 0.0
        self.path_history = []
        self.gate_passed = False
        self.gate_pass_step = -1
        self.terminal_time = 0

    def _terrain(self, x, y):
        base = 4.0
        nx = x / self.cfg.map_size * base * np.pi + self.terrain_phase_x
        ny = y / self.cfg.map_size * base * np.pi + self.terrain_phase_y
        h = np.sin(nx) * np.cos(ny) + 0.5*np.sin(2*nx+ny) + 0.25*np.cos(3*nx-2*ny) + 0.125*np.sin(5*nx)*np.cos(5*ny)
        return float(np.clip((h + 1.875)/(2*1.875),0,1))

    def _random_start_goal(self):
        if self.cfg.start_override is not None and self.cfg.goal_override is not None:
            start = np.asarray(self.cfg.start_override, dtype=np.float32)
            goal = np.asarray(self.cfg.goal_override, dtype=np.float32)
            return start.copy(), goal.copy()
        margin = 2000.0
        for _ in range(10000):
            s = np.random.uniform(margin, self.cfg.map_size-margin, 2)
            g = np.random.uniform(margin, self.cfg.map_size-margin, 2)
            if np.linalg.norm(s-g) >= self.cfg.start_goal_min_dist:
                return s.astype(np.float32), g.astype(np.float32)
        return np.array([margin, margin], np.float32), np.array([self.cfg.map_size-margin]*2, np.float32)

    def _observe_pos(self, pos):
        if self.cfg.prediction_noise_std <= 0.0:
            return np.asarray(pos, dtype=np.float32).copy()
        noise = np.random.normal(0.0, self.cfg.prediction_noise_std, size=2)
        return np.clip(np.asarray(pos, dtype=np.float32) + noise, 0.0, self.cfg.map_size).astype(np.float32)

    def _refresh_observations(self):
        self.observed_dyn_obs_list = []
        self.observed_dyn_threat_list = []
        for obj in self.dyn_obs_list:
            self.observed_dyn_obs_list.append({
                'start': obj['start'],
                'end': obj['end'],
                'radius': obj['radius'],
                'speed': obj['speed'],
                'pos': self._observe_pos(obj['pos']),
                'true_pos': np.asarray(obj['pos'], dtype=np.float32).copy(),
                'vel': np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32).copy(),
            })
        for obj in self.dyn_threat_list:
            self.observed_dyn_threat_list.append({
                'start': obj['start'],
                'end': obj['end'],
                'radius': obj['radius'],
                'speed': obj['speed'],
                'pos': self._observe_pos(obj['pos']),
                'true_pos': np.asarray(obj['pos'], dtype=np.float32).copy(),
                'vel': np.asarray(obj.get('vel', np.zeros(2, dtype=np.float32)), dtype=np.float32).copy(),
            })

    def get_dynamic_obstacles(self, observed=True):
        return self.observed_dyn_obs_list if observed else self.dyn_obs_list

    def get_dynamic_threats(self, observed=True):
        return self.observed_dyn_threat_list if observed else self.dyn_threat_list

    def corridor_deviation(self, pos=None):
        pos = np.asarray(self.pos if pos is None else pos, dtype=np.float32)
        if self.cfg.corridor_centerline:
            pts = [np.asarray(p, dtype=np.float32) for p in self.cfg.corridor_centerline]
        else:
            pts = [self.start_pos, self.goal_pos]
        if len(pts) == 1:
            return float(np.linalg.norm(pos - pts[0]))
        return min(_segment_distance(pos, pts[i], pts[i + 1]) for i in range(len(pts) - 1))

    def _clone_dynamic_object(self, spec):
        start = np.asarray(spec["start"], dtype=np.float32)
        end = np.asarray(spec["end"], dtype=np.float32)
        obj = {
            "start": start.copy(),
            "end": end.copy(),
            "radius": float(spec["radius"]),
            "speed": float(spec["speed"]),
            "phase_offset": float(spec.get("phase_offset", 0.0)),
            "pos": start.copy(),
            "vel": np.zeros(2, dtype=np.float32),
        }
        return obj

    def _random_dynamic_object(self, u1, u2, radius, speed):
        path = self.goal_pos - self.start_pos
        n = np.linalg.norm(path)
        d = path / max(n, 1e-6)
        perp = np.array([-d[1], d[0]])
        u = np.random.uniform(u1, u2)
        inter = self.start_pos + u * path
        sweep = np.random.uniform(self.cfg.dyn_sweep_min, self.cfg.dyn_sweep_max)
        st = np.clip(inter + perp * sweep, radius, self.cfg.map_size - radius)
        ed = np.clip(inter - perp * sweep, radius, self.cfg.map_size - radius)
        return {
            "start": st.astype(np.float32),
            "end": ed.astype(np.float32),
            "radius": float(radius),
            "speed": float(speed),
            "phase_offset": float(np.random.uniform(0.0, 2.0)),
            "pos": np.copy(st).astype(np.float32),
            "vel": np.zeros(2, dtype=np.float32),
        }

    def _gen_scenario(self):
        self.start_pos, self.goal_pos = self._random_start_goal()
        if self.cfg.custom_static_nfz or self.cfg.custom_static_threats or self.cfg.custom_dyn_nfz or self.cfg.custom_dyn_threats:
            self.static_nfz = [[float(x), float(y), float(r)] for x, y, r in self.cfg.custom_static_nfz]
            self.static_threats = [[float(x), float(y), float(r)] for x, y, r in self.cfg.custom_static_threats]
            self.dyn_obs_list = [self._clone_dynamic_object(spec) for spec in self.cfg.custom_dyn_nfz]
            self.dyn_threat_list = [self._clone_dynamic_object(spec) for spec in self.cfg.custom_dyn_threats]
            self.terrain_phase_x = np.random.uniform(0, 2 * np.pi)
            self.terrain_phase_y = np.random.uniform(0, 2 * np.pi)
            self._update_dynamic()
            return
        grid_dim = 3
        cell = self.cfg.map_size / grid_dim

        def sample_center(radius, existing, cells, preferred_index):
            ordered_cells = cells[preferred_index:] + cells[:preferred_index]
            for i, j in ordered_cells:
                lower_x = i * cell + radius
                upper_x = (i + 1) * cell - radius
                lower_y = j * cell + radius
                upper_y = (j + 1) * cell - radius
                if lower_x >= upper_x or lower_y >= upper_y:
                    continue
                for _ in range(80):
                    center = np.array([
                        np.random.uniform(lower_x, upper_x),
                        np.random.uniform(lower_y, upper_y),
                    ])
                    if np.linalg.norm(center - self.start_pos) <= self.cfg.safe_radius + radius:
                        continue
                    if np.linalg.norm(center - self.goal_pos) <= self.cfg.safe_radius + radius:
                        continue
                    if any(
                        np.linalg.norm(center - other_center)
                        < radius + other_radius + self.cfg.obstacle_clearance
                        for other_center, other_radius in existing
                    ):
                        continue
                    return center
            return None

        def has_clearance_route():
            grid_size = int(self.cfg.route_grid_size)
            route_cell = self.cfg.map_size / grid_size
            coordinates = (np.arange(grid_size, dtype=np.float32) + 0.5) * route_cell
            xx, yy = np.meshgrid(coordinates, coordinates, indexing="ij")
            occupied = np.zeros((grid_size, grid_size), dtype=bool)
            inflation = float(self.cfg.obstacle_clearance) + 100.0
            for ox, oy, radius in self.static_nfz:
                occupied |= (xx - ox) ** 2 + (yy - oy) ** 2 <= (radius + inflation) ** 2
            start = tuple(np.clip((self.start_pos / route_cell).astype(int), 0, grid_size - 1))
            goal = tuple(np.clip((self.goal_pos / route_cell).astype(int), 0, grid_size - 1))
            if occupied[start] or occupied[goal]:
                return False
            stack = [start]
            visited = {start}
            while stack:
                current = stack.pop()
                if current == goal:
                    return True
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    neighbor = (current[0] + di, current[1] + dj)
                    if not (0 <= neighbor[0] < grid_size and 0 <= neighbor[1] < grid_size):
                        continue
                    if occupied[neighbor] or neighbor in visited:
                        continue
                    visited.add(neighbor)
                    stack.append(neighbor)
            return False

        layout_generated = False
        for layout_attempt in range(100):
            if layout_attempt > 0:
                self.start_pos, self.goal_pos = self._random_start_goal()
            cells = [(i, j) for i in range(grid_dim) for j in range(grid_dim)]
            np.random.shuffle(cells)
            self.static_nfz = []
            existing = []
            for obstacle_index in range(self.cfg.num_static_nfz):
                radius = np.random.uniform(
                    self.cfg.static_nfz_radius_min,
                    self.cfg.static_nfz_radius_max,
                )
                center = sample_center(
                    radius,
                    existing,
                    cells,
                    obstacle_index % len(cells),
                )
                if center is None:
                    break
                self.static_nfz.append([float(center[0]), float(center[1]), float(radius)])
                existing.append((center, radius))
            if len(self.static_nfz) != self.cfg.num_static_nfz or not has_clearance_route():
                continue

            self.static_threats = []
            existing = []
            for threat_index in range(self.cfg.num_static_threats):
                radius = np.random.uniform(
                    self.cfg.static_threat_radius_min,
                    self.cfg.static_threat_radius_max,
                )
                center = sample_center(
                    radius,
                    existing,
                    cells,
                    (self.cfg.num_static_nfz + threat_index) % len(cells),
                )
                if center is None:
                    break
                self.static_threats.append([float(center[0]), float(center[1]), float(radius)])
                existing.append((center, radius))
            if len(self.static_threats) == self.cfg.num_static_threats:
                layout_generated = True
                break
        if not layout_generated:
            raise RuntimeError("Unable to generate a connected static layout with the required clearances")
        self.dyn_obs_list = [
            self._random_dynamic_object(
                self.cfg.dyn_path_u_min,
                0.75,
                np.random.uniform(self.cfg.dyn_nfz_radius_min, self.cfg.dyn_nfz_radius_max),
                np.random.uniform(self.cfg.dyn_nfz_speed_min, self.cfg.dyn_nfz_speed_max),
            )
            for _ in range(self.cfg.num_dyn_nfz)
        ]
        self.dyn_threat_list = [
            self._random_dynamic_object(
                0.2,
                self.cfg.dyn_path_u_max,
                np.random.uniform(self.cfg.dyn_threat_radius_min, self.cfg.dyn_threat_radius_max),
                np.random.uniform(self.cfg.dyn_threat_speed_min, self.cfg.dyn_threat_speed_max),
            )
            for _ in range(self.cfg.num_dyn_threats)
        ]
        self.terrain_phase_x=np.random.uniform(0,2*np.pi); self.terrain_phase_y=np.random.uniform(0,2*np.pi)
        self._update_dynamic()

    def _update_dynamic(self):
        for obj in self.dyn_obs_list + self.dyn_threat_list:
            total=np.linalg.norm(obj['end']-obj['start'])
            if total<1e-6:
                obj['pos'] = np.asarray(obj['start'], dtype=np.float32).copy()
                obj['vel'] = np.zeros(2, dtype=np.float32)
                continue
            cycle=max(total/max(obj['speed'], 1e-6)/self.cfg.dt, 1.0)
            phase=((self.step_count / cycle) + obj.get('phase_offset', 0.0)) % 2.0
            if phase <= 1.0:
                direction = obj['end'] - obj['start']
                obj['pos']=obj['start'] + phase*direction
                obj['vel']=(direction / max(total, 1e-6) * obj['speed']).astype(np.float32)
            else:
                direction = obj['start'] - obj['end']
                obj['pos']=obj['end'] + (phase-1.0)*direction
                obj['vel']=(direction / max(total, 1e-6) * obj['speed']).astype(np.float32)
        self._refresh_observations()

    def _fluid(self, pos):
        diff_goal=self.goal_pos-pos; dist=np.linalg.norm(diff_goal); v_goal=diff_goal/(dist**2+1e-5)
        v_obs=np.zeros(2)
        for ox,oy,r in self.static_nfz:
            diff=pos-np.array([ox,oy]); d=np.linalg.norm(diff)
            if d < r*2: v_obs += diff/(d**3+1e-5)*(r**2)
        v=v_goal+v_obs; return v/(np.linalg.norm(v)+1e-5)

    def _risk_and_minsep(self):
        risk=0.0; min_sep=1e9
        all_dyn=self.dyn_obs_list+self.dyn_threat_list
        for obj in all_dyn:
            d=np.linalg.norm(obj['pos']-self.pos)-obj['radius']
            min_sep=min(min_sep,d)
            risk += float(np.exp(-max(d,0.0)/max(self.cfg.risk_distance_scale,1e-6)))
        risk/=max(len(all_dyn),1)
        return risk, min_sep

    def _navigation_obs(self, include_dynamic=True):
        dist_goal=np.linalg.norm(self.goal_pos-self.pos)/self.cfg.map_size
        dir_goal=angle_wrap(np.arctan2(self.goal_pos[1]-self.pos[1], self.goal_pos[0]-self.pos[0]) - self.yaw)
        obs=[]; all_obs=[]; all_obs.extend(self.static_nfz); all_obs.extend(self.static_threats)
        if include_dynamic:
            for d in self.get_dynamic_obstacles(observed=True)+self.get_dynamic_threats(observed=True): all_obs.append([d['pos'][0],d['pos'][1],d['radius']])
        info=[]
        for o in all_obs:
            dd=np.linalg.norm(np.array(o[:2])-self.pos)/self.cfg.map_size; ang=angle_wrap(np.arctan2(o[1]-self.pos[1], o[0]-self.pos[0]) - self.yaw); info.append((dd,ang))
        info.sort(key=lambda x:x[0])
        arr=[dist_goal, np.sin(dir_goal)]
        for d,a in info[:5]: arr.extend([d,np.sin(a)])
        while len(arr)<12: arr.extend([1.0,0.0])
        if self.use_fluid: arr.extend(self._fluid(self.pos).tolist())
        return np.array(arr, dtype=np.float32)

    def _obs(self):
        return self._navigation_obs(include_dynamic=True)

    def reset(self, seed=None):
        if seed is not None: np.random.seed(seed)
        self.step_count = 0
        self._gen_scenario()
        self.pos=self.start_pos.copy(); self.yaw=float(np.arctan2(self.goal_pos[1]-self.pos[1], self.goal_pos[0]-self.pos[0])); self.yaw_rate=0.0; self.vz=0.0; self.current_speed=self.cfg.uav_speed; self.z=self._terrain(*self.pos); self.path_history=[(float(self.pos[0]), float(self.pos[1]), self.z)]; self.gate_passed=False; self.gate_pass_step=-1; self.terminal_time=0; self._refresh_observations()
        return self._obs(), {}

    def step(self, action):
        action=np.asarray(action, dtype=np.float32).reshape(-1)
        prev_goal=np.linalg.norm(self.goal_pos-self.pos)
        self.yaw_rate=float(action[0])*self.cfg.max_yaw_rate
        self.vz=float(action[1])*self.cfg.max_vz
        min_speed_scale = float(getattr(self.cfg, "min_speed_scale", 0.7))
        speed_scale=min_speed_scale + (1.0-min_speed_scale)*(float(action[2])+1.0)/2.0
        speed=self.cfg.uav_speed*speed_scale
        self.current_speed = speed
        self.yaw=angle_wrap(self.yaw + self.yaw_rate*self.cfg.dt)
        self.pos[0]+=speed*np.cos(self.yaw)*self.cfg.dt
        self.pos[1]+=speed*np.sin(self.yaw)*self.cfg.dt
        self.z=float(np.clip(self.z + self.vz*self.cfg.dt/300.0,0,1))
        self._update_dynamic(); self.step_count += 1
        reward=self.cfg.coeff_step; terminated=False; truncated=self.step_count>=self.cfg.max_steps
        info={'is_success':0,'is_collision':0,'reason':'running'}
        if self.cfg.terminal_entry_gate is not None and not self.gate_passed:
            gx, gy, gr = self.cfg.terminal_entry_gate
            if np.linalg.norm(self.pos - np.array([gx, gy], dtype=np.float32)) <= gr:
                self.gate_passed = True
                self.gate_pass_step = self.step_count
        if self.cfg.terminal_zone is not None:
            tx, ty, tr = self.cfg.terminal_zone
            if np.linalg.norm(self.pos - np.array([tx, ty], dtype=np.float32)) <= tr:
                self.terminal_time += 1
        if self.pos[0] < 0 or self.pos[0] > self.cfg.map_size or self.pos[1] < 0 or self.pos[1] > self.cfg.map_size:
            gate_metric = float(int(self.gate_passed)) if self.cfg.terminal_entry_gate is not None else np.nan
            on_time_metric = 0.0 if self.cfg.terminal_target_step is not None else np.nan
            procedure_metric = 0.0 if (self.cfg.terminal_entry_gate is not None or self.cfg.terminal_target_step is not None) else np.nan
            return self._obs(), self.cfg.coeff_collision, True, False, {'is_success':0,'is_collision':1,'reason':'out_of_bounds','risk':1.0,'min_sep':0.0,'gate_compliant':gate_metric,'on_time_arrival':on_time_metric,'procedure_compliant':procedure_metric,'slot_error_steps':np.nan}
        curr_goal=np.linalg.norm(self.goal_pos-self.pos)
        norm=(prev_goal-curr_goal)/max(self.cfg.uav_speed*self.cfg.dt,1e-6)
        reward += self.cfg.coeff_forward*norm if norm>0 else self.cfg.coeff_backward*(norm**2)
        target=np.arctan2(self.goal_pos[1]-self.pos[1], self.goal_pos[0]-self.pos[0]); yaw_diff=angle_wrap(target-self.yaw); reward += self.cfg.coeff_dir*(1.0-abs(yaw_diff)/np.pi)
        reward += self.cfg.coeff_curve*(self.yaw_rate**2)
        reward += self.cfg.coeff_height*self._terrain(*self.pos)
        for thr in self.static_threats + [[obj['pos'][0],obj['pos'][1],obj['radius']] for obj in self.dyn_threat_list]:
            d=np.linalg.norm(np.array(thr[:2])-self.pos)
            if d < thr[2]: reward += self.cfg.coeff_threat*((1.0-d/thr[2])**3)
        if self.use_pbrs:
            phi_prev=self.cfg.pbrs_scale*(1.0-prev_goal/self.cfg.map_size); phi_curr=self.cfg.pbrs_scale*(1.0-curr_goal/self.cfg.map_size); reward += self.cfg.gamma*phi_curr - phi_prev
        for obs in self.static_nfz + [[obj['pos'][0],obj['pos'][1],obj['radius']] for obj in self.dyn_obs_list]:
            if np.linalg.norm(np.array(obs[:2])-self.pos) < obs[2]: reward += self.cfg.coeff_collision; terminated=True; info={'is_success':0,'is_collision':1,'reason':'collision'}; break
        if curr_goal < self.cfg.goal_tolerance:
            reward += self.cfg.coeff_goal
            terminated=True
            slot_error = np.nan
            on_time = 1
            if self.cfg.terminal_target_step is not None:
                slot_error = float(abs(self.step_count - self.cfg.terminal_target_step))
                on_time = int(slot_error <= self.cfg.terminal_tolerance_steps)
            gate_ok = int(self.cfg.terminal_entry_gate is None or self.gate_passed)
            info={
                'is_success':1,
                'is_collision':0,
                'reason':'goal_reached',
                'gate_compliant':float(gate_ok) if self.cfg.terminal_entry_gate is not None else np.nan,
                'on_time_arrival':float(on_time) if self.cfg.terminal_target_step is not None else np.nan,
                'procedure_compliant':float(int(gate_ok and on_time)) if (self.cfg.terminal_entry_gate is not None or self.cfg.terminal_target_step is not None) else np.nan,
                'slot_error_steps':slot_error,
                'gate_pass_step':self.gate_pass_step,
                'terminal_time':self.terminal_time,
            }
        if not terminated: reward=float(np.clip(reward,-3,3))
        risk,min_sep=self._risk_and_minsep(); info['risk']=risk; info['min_sep']=min_sep; info['risk_violation']=int(risk > self.cfg.risk_threshold); info['goal_distance']=curr_goal; info['position']=self.pos.copy(); info['yaw_rate']=self.yaw_rate; info['corridor_deviation']=self.corridor_deviation(self.pos); info['gate_compliant']=info.get('gate_compliant', float(int(self.gate_passed)) if self.cfg.terminal_entry_gate is not None else np.nan); info['on_time_arrival']=info.get('on_time_arrival', 0.0 if self.cfg.terminal_target_step is not None else np.nan); info['procedure_compliant']=info.get('procedure_compliant', 0.0 if (self.cfg.terminal_entry_gate is not None or self.cfg.terminal_target_step is not None) else np.nan); info['slot_error_steps']=info.get('slot_error_steps', np.nan); info['gate_pass_step']=info.get('gate_pass_step', self.gate_pass_step); info['terminal_time']=info.get('terminal_time', self.terminal_time); self.path_history.append((float(self.pos[0]), float(self.pos[1]), self._terrain(*self.pos)))
        return self._obs(), reward, terminated, truncated, info
