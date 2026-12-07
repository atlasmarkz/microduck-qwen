"""Hooks called from Co-NavGPT2's main.py (patched in by conav_patch.py at install time; their code is not stored here).

- assign(): the frontier assignment each global step. CONAV_PLANNER selects it:
    vlm           Co-NavGPT: the VLM (here the local Qwen3-VL-4B server) assigns frontiers from the candidate maps
    cover         CoVer-Nav (ours, cover_nav.py): team hypothesis posterior + explore-or-verify allocation
    greedy        each robot goes to its nearest frontier (geodesic, FMM over the obstacle map), no coordination
    cost_utility  Burgard et al. (T-RO 2005): robot-frontier pairs picked greedily by utility - BETA * cost, the
                  utility of frontiers within DISCOUNT_M of an assigned frontier reduced linearly
    random        Co-NavGPT's "Random Sample on Map": a uniformly random map cell per robot (changed 2026-12-06 from a
                  random frontier, to match the official baseline before the pipeline check)
  Constants are those of the MuJoCo implementation (microduck_qwen/coordination.py), fixed a priori.
- task_text(): the user text of the VLM request ("<n> robots need to find a <goal>"), n from the run, not fixed at two.
- episode_end(): one JSON line per episode (CONAV_EPISODE_LOG) with habitat's metrics, so per-episode values survive
  (main.py itself only prints running averages). CONAV_MAX_EPISODES > 0 ends the run after that many episodes
  (short functional checks; benchmark runs leave it unset).
"""

import json
import os
import time

import numpy as np

MODE = os.environ.get("CONAV_PLANNER", "vlm")
LOG = os.environ.get("CONAV_EPISODE_LOG", "")
NUM_AGENTS = int(os.environ.get("CONAV_NUM_AGENTS", "2"))
CELL_M = 0.05                       # Co-NavGPT2 map resolution (5 cm)
BETA = 0.5                          # cost weight per metre (as coordination.CostUtility)
DISCOUNT_M = 1.5                    # utility discount radius (as coordination.CostUtility)
MAX_EPISODES = int(os.environ.get("CONAV_MAX_EPISODES", "0"))
RNG = np.random.default_rng(int(os.environ.get("CONAV_SEED", "0")))
_state = {"start": time.time(), "calls": 0, "episodes": 0}


def task_text(goal):
    return f"{NUM_AGENTS} robot{'s' if NUM_AGENTS != 1 else ''} need{'' if NUM_AGENTS != 1 else 's'} to find a {goal}"


def _geodesic(obstacle_map, start):
    """Metres from `start` (row, col) over non-obstacle cells (FMM); inf where unreachable."""
    import skfmm

    free = np.asarray(obstacle_map) == 0
    r, c = int(start[0]), int(start[1])
    free[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = True
    phi = np.ones(free.shape)
    phi[r, c] = -1
    try:
        d = skfmm.distance(np.ma.MaskedArray(phi, ~free), dx=CELL_M)
        return np.ma.filled(d, np.inf)
    except ValueError:
        return np.full(free.shape, np.inf)


def _frontier_cost(field, point, start):
    """Geodesic cost to a frontier centroid (nearest reachable cell within 0.5 m), Euclidean as a last resort."""
    r, c = int(point[0]), int(point[1])
    k = int(0.5 / CELL_M)
    window = field[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1]
    best = float(np.min(window)) if window.size else np.inf
    return best if np.isfinite(best) else float(np.hypot(r - start[0], c - start[1]) * CELL_M)


def assign(message, chat, frontier_sizes, points, agents, obstacle_map, num_agents):
    _state["calls"] += 1
    if MODE == "vlm":
        return chat(message)
    n = len(points)
    if MODE == "random":
        # Co-NavGPT's "Random Sample on Map": "randomly samples long-term goals from the map" (SemExp's random-samples
        # baseline), i.e. a uniform cell of the whole map, as Co-NavGPT2's own fallback in main.py. The point is
        # appended to the frontier list (a plain list main.py indexes) and returned by index.
        choice = {}
        for i in range(num_agents):
            points.append([int(v) for v in RNG.random(2) * (np.asarray(obstacle_map).shape[0] - 1)])
            choice[f"robot_{i}"] = f"frontier_{len(points) - 1}"
        return choice
    starts = [agents[i].current_grid_pose for i in range(num_agents)]
    costs = np.array([[_frontier_cost(_geodesic(obstacle_map, s), p, s) for p in points] for s in starts])
    if MODE == "greedy":
        return {f"robot_{i}": f"frontier_{int(np.argmin(costs[i]))}" for i in range(num_agents)}
    if MODE == "cost_utility":
        utility = np.ones(n)
        choice, free_robots = {}, set(range(num_agents))
        while free_robots:
            best = max(((utility[j] - BETA * costs[i, j], i, j) for i in free_robots for j in range(n)))
            _, i, j = best
            choice[f"robot_{i}"] = f"frontier_{j}"
            free_robots.discard(i)
            for k in range(n):
                d = float(np.hypot(*(np.subtract(points[k], points[j])))) * CELL_M
                if d < DISCOUNT_M:
                    utility[k] -= 1.0 - d / DISCOUNT_M
        return choice
    raise ValueError(f"unknown CONAV_PLANNER {MODE!r}")


def top_view_update(z_buffer, top_view_map, points, colors, ii, jj):
    """Vectorised form of Co-NavGPT2's per-point z-buffer loop in explored_map_utils.Map_Extraction (identical result):
    per cell, the highest point replaces the stored height and colour when strictly higher; among equal heights the
    first point in order wins, as in the loop. Speed only (the loop was about half of each step's wall time)."""
    y = points[:, 1]
    idx = np.nonzero(~np.isnan(y))[0]
    if idx.size == 0:
        return
    rows, cols = ii[idx] % z_buffer.shape[0], jj[idx] % z_buffer.shape[1]
    cell = rows.astype(np.int64) * z_buffer.shape[1] + cols
    order = np.lexsort((idx, -y[idx], cell))        # by cell, then highest first, then first in order
    cell_sorted = cell[order]
    first = np.ones(order.size, bool)
    first[1:] = cell_sorted[1:] != cell_sorted[:-1]
    win = order[first]                              # positions in idx of each cell's winner
    r, c, p = rows[win], cols[win], idx[win]
    higher = y[p] > z_buffer[r, c]
    r, c, p = r[higher], c[higher], p[higher]
    z_buffer[r, c] = y[p]
    top_view_map[r, c] = (colors[p] * 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# Detection diagnostics and the oracle-verification ceiling (CoVer-Nav gate, PLAN-OURS-MULTI.md step 3).
# A detection is "on target" when most of its points lie within ON_TARGET_M (horizontal) of a ground-truth viewpoint
# of the episode's goal objects (viewpoints: navigable points within 1 m of a goal instance with it visible) and on the
# same floor. This is a diagnostic label for the analysis, never an input to any evaluated method. With
# CONAV_ORACLE_VERIFY=1 detections that are not on target are dropped: the ceiling of perfect verification.
ORACLE = os.environ.get("CONAV_ORACLE_VERIFY", "0") == "1"
ON_TARGET_M = 1.5
_gt = {"tree": None, "vp_y": None, "agents": {}}
_RX = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])


_done = {}


def skip_done(env):
    """CONAV_SKIP_DONE=FILE (lines "scene.basis.glb/episode_id"): episodes already finished by an interrupted run are
    skipped (reset only, no steps, no record), so a resumed run finishes exactly the missing ones. Behaviour on the
    episodes that do run is unchanged."""
    path = os.environ.get("CONAV_SKIP_DONE", "")
    if not path:
        return False
    if "set" not in _done:
        _done["set"] = {line.strip() for line in open(path) if line.strip()}
    ep = env.current_episode
    if f"{os.path.basename(ep.scene_id)}/{ep.episode_id}" in _done["set"]:
        _state["start"] = time.time()
        return True
    return False


def episode_start(env):
    global RNG
    from scipy.spatial import cKDTree
    import zlib

    # Random: reseeded per episode from (CONAV_SEED, scene, episode id), so outcomes do not depend on how the split's
    # scenes are grouped into processes or shards (Colab groups, Kaggle shards)
    ep = env.current_episode
    RNG = np.random.default_rng([int(os.environ.get("CONAV_SEED", "0")),
                                 zlib.crc32(f"{os.path.basename(ep.scene_id)}/{ep.episode_id}".encode())])

    vps = [vp.agent_state.position for g in env.current_episode.goals for vp in (g.view_points or [])]
    vps = np.asarray(vps, dtype=np.float64).reshape(-1, 3)
    _gt.update(tree=cKDTree(vps[:, [0, 2]]) if len(vps) else None, vp_y=vps[:, 1], agents={})
    if MODE == "cover":
        import cover_nav
        _cover["team"] = cover_nav.Team()


def _on_target(agent, pts, sample=200):
    """Fraction of `pts` (Open3D frame of `agent`, as Co-NavGPT2's object_pcd) on a goal instance (see above)."""
    if _gt["tree"] is None or len(pts) == 0:
        return 0.0
    if len(pts) > sample:
        pts = pts[np.linspace(0, len(pts) - 1, sample).astype(int)]
    world = pts @ (agent.init_sim_rotation @ _RX.T).T + agent.init_agent_position   # as VLM_Agent.act()
    dist, idx = _gt["tree"].query(world[:, [0, 2]])
    dy = world[:, 1] - _gt["vp_y"][idx]
    return float(np.mean((dist <= ON_TARGET_M) & (dy > -0.5) & (dy < 2.5)))


DET_DIR = os.environ.get("CONAV_DET_DIR", "")   # per-detection records + crops (calibration data, train split only)
CROPS_PER_EPISODE = 40


def _log_detection(agent, frac, conf, xyxy, image, depth, mask):
    import cv2

    os.makedirs(DET_DIR, exist_ok=True)
    episode = _state["episodes"] + 1
    s = _gt["agents"][agent.agent_id]
    crop = None
    if s["crops"] < CROPS_PER_EPISODE:
        h, w = image.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in xyxy]
        mx, my = (x1 - x0) // 5, (y1 - y0) // 5
        patch = image[max(y0 - my, 0):min(y1 + my, h), max(x0 - mx, 0):min(x1 + mx, w)]
        if patch.size:
            scale = 224.0 / max(patch.shape[:2])
            if scale < 1:
                patch = cv2.resize(patch, (int(patch.shape[1] * scale), int(patch.shape[0] * scale)))
            crop = f"ep{episode:04d}_r{agent.agent_id}_s{agent.l_step:03d}_{s['crops']:02d}.jpg"
            cv2.imwrite(os.path.join(DET_DIR, crop), patch, [cv2.IMWRITE_JPEG_QUALITY, 85])
            s["crops"] += 1
    d = np.asarray(depth)[np.asarray(mask, bool)] if mask is not None else np.array([])
    rec = {"episode": episode, "robot": agent.agent_id, "step": int(agent.l_step), "conf": round(conf, 4),
           "xyxy": [round(float(v), 1) for v in xyxy], "depth_median": round(float(np.median(d)), 3) if d.size else None,
           "mask_px": int(d.size), "on_target": round(frac, 3), "crop": crop}
    with open(os.path.join(DET_DIR, "detections.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def keep_detection(agent, camera_object_pcd, conf=None, xyxy=None, image=None, depth=None, mask=None):
    """Called for every target-class detection before Co-NavGPT2 adds it to agent.object_pcd; returns whether to add."""
    frac = _on_target(agent, np.asarray(camera_object_pcd.points))
    on = frac >= 0.5
    s = _gt["agents"].setdefault(agent.agent_id, {"det_true": 0, "det_false": 0, "first_det_step": None,
                                                   "first_det_true": None, "first_false_step": None, "crops": 0})
    s["det_true" if on else "det_false"] += 1
    if DET_DIR and conf is not None and image is not None:
        _log_detection(agent, frac, conf, xyxy, image, depth, mask)
    if s["first_det_step"] is None:
        s.update(first_det_step=int(agent.l_step), first_det_true=bool(on))
    if not on and s["first_false_step"] is None:
        s["first_false_step"] = int(agent.l_step)
    if MODE == "cover":            # CoVer-Nav owns the goal: detections become hypothesis evidence, never the goal
        if _cover["team"] is not None and (on or not ORACLE):
            _cover["team"].detection(agent, np.asarray(camera_object_pcd.points), conf if conf is not None else 0.5,
                                     xyxy, image)
        return False
    return on or not ORACLE


_cover = {"team": None}


def frame_observed(agent, full_scene_pcd):
    """Each robot's current point cloud (shared frame), for CoVer-Nav's negative evidence; no-op otherwise."""
    if MODE == "cover" and _cover["team"] is not None:
        _cover["team"].frame(agent, np.asarray(full_scene_pcd.points)[::5])


def cover_step(agents, obstacle_map, explored_map, top_view_map, map_process, pose_pred):
    return _cover["team"].step(agents, obstacle_map, explored_map, top_view_map, map_process, pose_pred)


def _diagnostics(agents):
    out = []
    for a in agents:
        s = {k: v for k, v in _gt["agents"].get(a.agent_id, {}).items() if k != "crops"}
        pts = np.asarray(a.object_pcd.points)
        s.update(found_goal=bool(a.found_goal), object_points=int(len(pts)),
                 object_on_target=round(_on_target(a, pts, sample=500), 3) if len(pts) else None)
        out.append(s)
    return out


def episode_end(env, metrics, count, agents, args):
    if not LOG:
        raise SystemExit("CONAV_EPISODE_LOG is not set")
    episode = env.current_episode
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub, v in value.items():
                flat[f"{key}/{sub}"] = float(v) if np.isscalar(v) else None
        else:
            flat[key] = float(value) if np.isscalar(value) else None
    now = time.time()
    record = {"count": count, "episode_id": str(episode.episode_id), "scene": os.path.basename(episode.scene_id),
              "goal": episode.object_category, "planner": MODE, "num_agents": args.num_agents,
              "steps": int(agents[0].l_step), "assign_calls": _state["calls"], "wall_s": round(now - _state["start"], 1),
              "metrics": flat, "oracle_verify": ORACLE, "robots": _diagnostics(agents),
              "platform": os.environ.get("CONAV_PLATFORM", "colab")}
    if MODE == "cover" and _cover["team"] is not None:
        team = _cover["team"]
        record["cover"] = dict(team.stats, ablate=sorted(__import__("cover_nav").ABLATE), hypotheses=[
            {"id": h.id, "status": h.status, "p": round(h.p, 3), "n_det": h.n_det, "n_neg": h.n_neg, "n_vlm": h.n_vlm,
             "on_target": round(_on_target(agents[0], h.pts), 3)} for h in team.hyps])
    _state.update(start=now, calls=0, episodes=_state["episodes"] + 1)
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    if MAX_EPISODES and _state["episodes"] >= MAX_EPISODES:
        print(f"CONAV_MAX_EPISODES {MAX_EPISODES} reached", flush=True)
        os._exit(0)
