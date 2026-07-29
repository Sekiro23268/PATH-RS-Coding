import heapq

import numpy as np

def build_static_occ(env, grid_size=None, clearance=None):
    grid_size = grid_size or env.cfg.route_grid_size
    inflation = 300.0 if clearance is None else float(clearance)
    cache_key = (
        int(grid_size),
        float(inflation),
        float(env.cfg.map_size),
        tuple(tuple(float(value) for value in obstacle) for obstacle in env.static_nfz),
    )
    cache = getattr(env, "_static_occupancy_cache", {})
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]
    occ=np.zeros((grid_size,grid_size),dtype=np.uint8); cell=env.cfg.map_size/grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            p=np.array([(i+0.5)*cell,(j+0.5)*cell])
            for ox,oy,r in env.static_nfz:
                if np.linalg.norm(p-np.array([ox,oy])) <= r+inflation: occ[i,j]=1; break
    if not isinstance(cache, dict):
        cache = {}
    cache[cache_key] = occ
    env._static_occupancy_cache = cache
    return occ

def to_cell(env, pos, grid_size=None):
    grid_size = grid_size or env.cfg.route_grid_size
    cell=env.cfg.map_size/grid_size
    return int(np.clip(pos[0]/cell,0,grid_size-1)), int(np.clip(pos[1]/cell,0,grid_size-1))

def to_world(env, c, grid_size=None):
    grid_size = grid_size or env.cfg.route_grid_size
    cell=env.cfg.map_size/grid_size
    return np.array([(c[0]+0.5)*cell,(c[1]+0.5)*cell], dtype=np.float32)


def polyline_lookahead(points, pos, lookahead):
    pts = [np.asarray(p, dtype=np.float32) for p in points]
    pos = np.asarray(pos, dtype=np.float32)
    if not pts:
        return pos.copy()
    if len(pts) == 1:
        return pts[0].copy()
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
    target_s = min(best_s + float(lookahead), cum[-1])
    for i, seg_len in enumerate(seg_lens):
        if target_s <= cum[i + 1] or i == len(seg_lens) - 1:
            if seg_len <= 1e-6:
                return pts[i + 1].copy()
            ratio = (target_s - cum[i]) / max(seg_len, 1e-6)
            return (pts[i] + ratio * (pts[i + 1] - pts[i])).astype(np.float32)
    return pts[-1].copy()

def astar(occ, start, goal):
    neigh=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    pq=[(0,start)]; came={}; g={start:0.0}
    h=lambda a,b: abs(a[0]-b[0])+abs(a[1]-b[1])
    while pq:
        _,cur=heapq.heappop(pq)
        if cur==goal:
            path=[cur]
            while cur in came: cur=came[cur]; path.append(cur)
            return path[::-1]
        for di,dj in neigh:
            ni,nj=cur[0]+di, cur[1]+dj
            if not (0<=ni<occ.shape[0] and 0<=nj<occ.shape[1]): continue
            if occ[ni,nj]==1: continue
            cand=g[cur]+np.hypot(di,dj); nxt=(ni,nj)
            if cand < g.get(nxt,1e18): g[nxt]=cand; came[nxt]=cur; heapq.heappush(pq,(cand+h(nxt,goal),nxt))
    return [start,goal]

def _segment_has_clearance(start, end, obstacles, clearance):
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    segment = end - start
    denominator = float(np.dot(segment, segment))
    for ox, oy, radius in obstacles:
        center = np.array([ox, oy], dtype=np.float32)
        if denominator <= 1e-6:
            fraction = 0.0
        else:
            fraction = float(np.clip(
                np.dot(center - start, segment) / denominator,
                0.0,
                1.0,
            ))
        closest = start + fraction * segment
        if float(np.linalg.norm(closest - center)) < float(radius) + clearance:
            return False
    return True


def _smooth_waypoints(env, points, target, clearance):
    points = [env.pos.copy(), *points, np.asarray(target, dtype=np.float32).copy()]
    if len(points) <= 2:
        return points
    smoothed = [points[0]]
    current = 0
    while current < len(points) - 1:
        next_index = len(points) - 1
        while next_index > current + 1 and not _segment_has_clearance(
            points[current],
            points[next_index],
            env.static_nfz,
            float(clearance),
        ):
            next_index -= 1
        smoothed.append(points[next_index])
        current = next_index
    return smoothed


def reference_waypoints(
    env,
    grid_size=None,
    target_pos=None,
    clearance=None,
    smooth=False,
):
    grid_size = grid_size or env.cfg.route_grid_size
    occ=build_static_occ(env,grid_size,clearance=clearance)
    target = env.goal_pos if target_pos is None else np.asarray(target_pos, dtype=np.float32)
    path=astar(occ,to_cell(env,env.pos,grid_size),to_cell(env,target,grid_size))
    points = [to_world(env,c,grid_size) for c in path]
    if smooth:
        inflation = 300.0 if clearance is None else float(clearance)
        return _smooth_waypoints(env, points, target, inflation)
    return points
