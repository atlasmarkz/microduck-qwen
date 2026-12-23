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


def skip_done(env):
    """Episodes this run does not play (episode_filter: CONAV_ONLY subset, CONAV_SKIP_DONE resume): reset past, no
    steps, no record, so a resumed or subset run plays exactly the wanted ones. Behaviour on those is unchanged."""
    import episode_filter

    if episode_filter.skip(env.current_episode):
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
    _gt.update(tree=cKDTree(vps[:, [0, 2]]) if len(vps) else None, vp_y=vps[:, 1], agents={}, views=[], log_errors=0, weak_errors=0,
               episode={"scene": os.path.basename(ep.scene_id), "episode_id": str(ep.episode_id),
                        "goal": ep.object_category})
    if DET_DIR or WEAK_DIR:
        _semantic_start(env)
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


DET_DIR = os.environ.get("CONAV_DET_DIR", "")   # per-detection records + crops (signal pilot, train split only)
WEAK_DIR = os.environ.get("CONAV_WEAK_DIR", "")  # every step's pose, goal visibility and weak boxes (PLAN-WEAK-EVIDENCE.md)
VIEWS_PER_EPISODE = 40              # crop pairs kept per episode, one per (robot, instance, viewpoint bin)
SECTOR_DEG, RING_M = 30, 1.0        # viewpoint bin: bearing from the instance to the robot x distance (PILOT-SIGNALS 4.1)
CAMERA_HEIGHT_M = 0.88              # Co-NavGPT2's sensor height: floor = camera y - this
STRUCTURE = {"wall", "floor", "ceiling", "unknown", "misc", "", "object", "objects", "void", "stairs", "door frame"}
# candidate maps from the semantic boxes' axes to habitat world axes: index permutation, then sign
AXIS_MAPS = {"identity": ([0, 1, 2], np.array([1, 1, 1])), "zup_a": ([0, 2, 1], np.array([1, 1, -1])),
             "zup_b": ([0, 2, 1], np.array([1, -1, 1]))}
_sem = {"ok": False}                # the scene's annotated objects (habitat semantic scene), per episode


def _world(agent, pts):
    """Open3D frame of `agent` (Co-NavGPT2's object_pcd) -> habitat world frame. The Open3D origin is the camera at the
    start pose, CAMERA_HEIGHT_M above the agent's start position (habitat's agent position is on the floor);
    VLM_Agent.act() uses only x and z, so it leaves the height out (pilot-smoke2: every point 0.88 m low)."""
    up = np.array([0.0, CAMERA_HEIGHT_M, 0.0])
    return (np.asarray(pts, dtype=np.float64).reshape(-1, 3) @ (agent.init_sim_rotation @ _RX.T).T
            + agent.init_agent_position + up)


def _semantic_start(env):
    """Index the scene's annotated objects (box centre, half size, category) and find each goal object among them.
    Falls back (ok=False) when the semantic scene does not load or does not line up with the episode's goals; the
    pilot then labels by goal view points only (PILOT-SIGNALS.md section 3)."""
    _sem.clear()
    _sem.update(ok=False, n=0, goal_offset_m=None, goal_ids=[], goal_sizes=[], goal_centres=[], error=None)
    try:
        objs = [o for o in env.sim.semantic_annotations().objects if o is not None]
        keep = []
        for o in objs:
            name = o.category.name().strip().lower() if o.category is not None else ""
            size = np.asarray(o.aabb.sizes, dtype=np.float64)
            if name in STRUCTURE or not np.all(np.isfinite(size)) or size.max() > 5.0 or size.max() <= 0:
                continue
            keep.append((str(o.id), name, np.asarray(o.aabb.center, dtype=np.float64), size / 2))
        _sem["n"] = len(keep)
        if not keep:
            _sem["error"] = f"no usable semantic objects ({len(objs)} raw)"
            return
        centre, half = np.stack([k[2] for k in keep]), np.stack([k[3] for k in keep])
        # Goal objects: the box whose centre is the dataset's goal position (the dataset was made from these boxes).
        goal_j = []
        for g in env.current_episode.goals:
            d = np.linalg.norm(centre - np.asarray(g.position, dtype=np.float64), axis=1)
            goal_j.append((int(np.argmin(d)), [vp.agent_state.position for vp in (g.view_points or [])]))
        # The boxes are in habitat's world axes ("identity"). Until 2026-12-24 the axes were chosen per episode as those that
        # brought the goals closest to their view points, which picked a wrong map in 53 of the pilot's 320 episodes
        # (PILOT-SIGNALS.md, correction). The residuals of the other maps are still recorded.
        best, _sem["axis_residuals"] = None, {}
        for name, (perm, sign) in AXIS_MAPS.items():
            res = []
            for j, vps in goal_j:
                if len(vps):
                    c = centre[j][perm] * sign
                    res.append(float(np.min(np.hypot(*(np.asarray(vps)[:, [0, 2]] - c[[0, 2]]).T))))
            _sem["axis_residuals"][name] = round(float(np.median(res)), 3) if res else None
            if res and name == "identity":
                best = (name, float(np.median(res)))
        if best is None:
            _sem["error"] = "goals have no view points"
            return
        perm, sign = AXIS_MAPS[best[0]]
        _sem.update(ids=[k[0] for k in keep], cats=[k[1] for k in keep], centre=centre[:, perm] * sign,
                    half=half[:, perm], axes=best[0], goal_offset_m=round(best[1], 3))
        _sem["volume"] = np.prod(2 * _sem["half"], axis=1)
        for j, _ in goal_j:
            _sem["goal_ids"].append(_sem["ids"][j])
            _sem["goal_sizes"].append([round(float(v), 3) for v in 2 * _sem["half"][j]])
            _sem["goal_centres"].append([round(float(v), 3) for v in _sem["centre"][j]])
        # a view point is within about 1 m of its object; the box centre can be up to half the object's size further
        _sem["ok"] = best[1] <= 2.0
        if not _sem["ok"]:
            _sem["error"] = f"the goal boxes are not near their view points ({best[1]:.2f} m)"
    except Exception as e:                      # the pilot must never stop the run
        _sem["error"] = f"{type(e).__name__}: {e}"[:200]


def _instance(world_pts, sample=200):
    """Annotated object most of these world points fall in (smallest containing box per point, 10 cm slack): its id,
    category and share of the points; (None, None, share) when no object holds at least 30% of them."""
    if not _sem.get("ok") or len(world_pts) == 0:
        return None, None, 0.0
    p = world_pts if len(world_pts) <= sample else world_pts[np.linspace(0, len(world_pts) - 1, sample).astype(int)]
    inside = np.all(np.abs(p[:, None, :] - _sem["centre"][None]) <= _sem["half"][None] + 0.1, axis=2)   # (points, objs)
    vol = np.where(inside, _sem["volume"][None], np.inf)
    has = inside.any(axis=1)
    if not has.any():
        return None, None, 0.0
    ids, counts = np.unique(np.argmin(vol[has], axis=1), return_counts=True)
    j, share = int(ids[np.argmax(counts)]), float(counts.max()) / len(p)
    if share < 0.3:
        return None, None, round(share, 3)
    return _sem["ids"][j], _sem["cats"][j], round(share, 3)


def _crop(image, xyxy, margin):
    import cv2

    h, w = image.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in xyxy]
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    patch = image[max(y0 - my, 0):min(y1 + my, h), max(x0 - mx, 0):min(x1 + mx, w)]
    if not patch.size:
        return None
    scale = 336.0 / max(patch.shape[:2])
    if scale < 1:
        patch = cv2.resize(patch, (int(patch.shape[1] * scale), int(patch.shape[0] * scale)))
    return patch


def _log_detection(agent, frac, conf, xyxy, image, depth, mask, camera_pts):
    import cv2

    os.makedirs(DET_DIR, exist_ok=True)
    episode = _state["episodes"] + 1
    s = _gt["agents"][agent.agent_id]
    world = _world(agent, camera_pts)
    centroid = np.median(world, axis=0)
    lo, hi = np.percentile(world, [5, 95], axis=0)
    cam = _world(agent, agent.camera_position)[0]
    floor_y = cam[1] - CAMERA_HEIGHT_M
    inst, cat, share = _instance(world)
    # viewpoint bin: bearing from the instance (or, unmatched, its 1 m cell) to the robot, and distance ring
    key = inst if inst is not None else f"u{int(np.floor(centroid[0]))}_{int(np.floor(centroid[2]))}"
    dx, dz = cam[0] - centroid[0], cam[2] - centroid[2]
    view_bin = (int(np.degrees(np.arctan2(dz, dx)) % 360 // SECTOR_DEG), int(np.hypot(dx, dz) // RING_M))
    view = (agent.agent_id, key, view_bin)
    crop = None
    if view not in s["views"] and len(_gt["views"]) < VIEWS_PER_EPISODE:
        tight, context = _crop(image, xyxy, 0.2), _crop(image, xyxy, 1.0)
        if tight is not None and context is not None:
            crop = f"ep{episode:04d}_r{agent.agent_id}_s{agent.l_step:03d}_{len(_gt['views']):02d}"
            cv2.imwrite(os.path.join(DET_DIR, crop + "_t.jpg"), tight, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(os.path.join(DET_DIR, crop + "_c.jpg"), context, [cv2.IMWRITE_JPEG_QUALITY, 90])
            s["views"].add(view)
            _gt["views"].append(view)
    d = np.asarray(depth)[np.asarray(mask, bool)] if mask is not None else np.array([])
    ep = _gt["episode"]
    rec = {"episode": episode, "scene": ep["scene"], "episode_id": ep["episode_id"], "goal": ep["goal"],
           "robot": agent.agent_id, "step": int(agent.l_step), "conf": round(conf, 4),
           "xyxy": [round(float(v), 1) for v in xyxy], "depth_median": round(float(np.median(d)), 3) if d.size else None,
           "mask_px": int(d.size), "n_points": int(len(world)), "on_target": round(frac, 3),
           "centroid": [round(float(v), 3) for v in centroid], "extent": [round(float(v), 3) for v in hi - lo],
           "bottom_above_floor": round(float(lo[1] - floor_y), 3), "robot_pos": [round(float(v), 3) for v in cam],
           "instance": inst, "instance_cat": cat, "instance_share": share,
           "is_goal_instance": (inst in _sem.get("goal_ids", [])) if inst is not None else None,
           "view_bin": list(view_bin), "crop": crop}
    with open(os.path.join(DET_DIR, "detections.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def raw_detections(agent, detections, depth, camera_T):
    """Weak-evidence diagnostic (CONAV_WEAK=1): called with every frame's boxes before Co-NavGPT2's confidence cut.
    Reads only, draws no random numbers, returns nothing: the agent behaves the same with it on or off."""
    if not WEAK_DIR:
        return
    try:
        _log_frame(agent, detections, np.asarray(depth), np.asarray(camera_T, float))
    except Exception as e:                      # the diagnostic must never stop the run
        _gt["weak_errors"] = _gt.get("weak_errors", 0) + 1
        if _gt["weak_errors"] <= 3:
            print("WEAK LOG ERROR", type(e).__name__, e, flush=True)


def _log_frame(agent, det, depth, T):
    import weak_evidence as W

    K = agent.camera_K
    v0, u0 = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    cam = _world(agent, T[:3, 3])[0]
    px, goal = 0, None
    if _sem.get("ok"):
        shared = W.back_project(depth, K.fx, K.fy, K.cx, K.cy) @ T[:3, :3].T + T[:3, 3]
        px, j = W.visible_goal(_world(agent, shared), _sem["centre"], _sem["half"],
                               [_sem["ids"].index(g) for g in _sem["goal_ids"]])
        if j is not None:
            goal = {"id": _sem["ids"][j], "dist": round(float(np.linalg.norm(_sem["centre"][j] - cam)), 2)}
    boxes = []
    for i in range(len(det.xyxy)):
        if det.class_id[i] != agent.goal_id or det.mask is None:
            continue
        m = np.asarray(det.mask[i], bool) & (depth > 0)
        rec = {"conf": round(float(det.confidence[i]), 4), "xyxy": [round(float(x), 1) for x in det.xyxy[i]],
               "n": int(m.sum()), "rival": W.rival(i, det.xyxy, det.confidence, det.class_id)}
        if rec["n"] >= 10:                      # as Co-NavGPT2: fewer points make no candidate
            z, u, v = depth[m], u0[m], v0[m]
            pts = np.stack([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z], axis=1)
            shared = pts @ T[:3, :3].T + T[:3, 3]
            world = _world(agent, shared)
            c = np.median(world, axis=0)
            inst, cat, _ = _instance(world)
            rec.update(c=[round(float(x), 2) for x in c], dist=round(float(np.linalg.norm(c - cam)), 2),
                       on_target=round(_on_target(agent, shared), 2), instance=inst, cat=cat,
                       is_goal=inst is not None and inst in _sem.get("goal_ids", []))
        boxes.append(rec)
    os.makedirs(WEAK_DIR, exist_ok=True)
    ep = _gt["episode"]
    with open(os.path.join(WEAK_DIR, "frames.jsonl"), "a") as f:
        f.write(json.dumps({"key": f"{ep['scene']}/{ep['episode_id']}", "goal": ep["goal"], "robot": agent.agent_id,
                            "step": int(agent.l_step), "pos": [round(float(x), 2) for x in cam], "sem": bool(_sem.get("ok")),
                            "goal_px": px, "goal_obj": goal, "boxes": boxes}) + "\n")


def actions_taken(agents, actions):
    """Signal pilot: the step each robot first sets found_goal, and every STOP with the instance it was on (the
    object points near the robot's nearest goal point, as Co-NavGPT2 navigates to). Reads only."""
    if not DET_DIR:
        return
    for i, a in enumerate(agents):
        s = _gt["agents"].setdefault(a.agent_id, _agent_stats())
        if a.found_goal and s["found_goal_step"] is None:
            s["found_goal_step"] = int(a.l_step)
        if actions[i] == 0 and s["stop"] is None:
            stop = {"step": int(a.l_step), "robot_pos": [round(float(v), 3) for v in _world(a, a.camera_position)[0]]}
            try:
                pts = np.asarray(a.object_pcd.points)
                near = getattr(a, "nearest_point", None)
                if len(pts) and near is not None:
                    pts = pts[np.linalg.norm(pts - np.asarray(near), axis=1) <= 0.5]
                    world = _world(a, pts)
                    inst, cat, share = _instance(world)
                    stop.update(target=[round(float(v), 3) for v in _world(a, near)[0]], instance=inst,
                                instance_cat=cat, instance_share=share,
                                is_goal_instance=(inst in _sem.get("goal_ids", [])) if inst is not None else None,
                                on_target=round(_on_target(a, pts), 3) if len(pts) else None)
            except Exception as e:
                stop["error"] = f"{type(e).__name__}: {e}"[:200]
            s["stop"] = stop


def _agent_stats():
    return {"det_true": 0, "det_false": 0, "first_det_step": None, "first_det_true": None, "first_false_step": None,
            "views": set(), "found_goal_step": None, "stop": None}


def keep_detection(agent, camera_object_pcd, conf=None, xyxy=None, image=None, depth=None, mask=None):
    """Called for every target-class detection before Co-NavGPT2 adds it to agent.object_pcd; returns whether to add."""
    frac = _on_target(agent, np.asarray(camera_object_pcd.points))
    on = frac >= 0.5
    s = _gt["agents"].setdefault(agent.agent_id, _agent_stats())
    s["det_true" if on else "det_false"] += 1
    if DET_DIR and conf is not None and image is not None:
        try:                       # the pilot's logging must never stop the run
            _log_detection(agent, frac, conf, xyxy, image, depth, mask, np.asarray(camera_object_pcd.points))
        except Exception as e:
            _gt["log_errors"] = _gt.get("log_errors", 0) + 1
            if _gt["log_errors"] <= 3:
                print("DET LOG ERROR", type(e).__name__, e, flush=True)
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
        s = {k: v for k, v in _gt["agents"].get(a.agent_id, {}).items() if k != "views"}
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
    if WEAK_DIR:
        record["weak_errors"] = _gt.get("weak_errors", 0)
    if MODE == "cover" and _cover["team"] is not None:
        team = _cover["team"]
        record["cover"] = dict(team.stats, ablate=sorted(__import__("cover_nav").ABLATE), hypotheses=[
            {"id": h.id, "status": h.status, "p": round(h.p, 3), "n_det": h.n_det, "n_neg": h.n_neg, "n_vlm": h.n_vlm,
             "on_target": round(_on_target(agents[0], h.pts), 3)} for h in team.hyps])
    if DET_DIR:
        record["pilot"] = {"semantic_ok": _sem.get("ok"), "semantic_objects": _sem.get("n"),
                           "goal_offset_m": _sem.get("goal_offset_m"), "semantic_axes": _sem.get("axes"),
                           "axis_residuals": _sem.get("axis_residuals"), "goal_instances": _sem.get("goal_ids"),
                           "goal_sizes": _sem.get("goal_sizes"), "goal_centres": _sem.get("goal_centres"),
                           "semantic_error": _sem.get("error"), "views": len(_gt.get("views", [])),
                           "log_errors": _gt.get("log_errors", 0)}
    _state.update(start=now, calls=0, episodes=_state["episodes"] + 1)
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    if MAX_EPISODES and _state["episodes"] >= MAX_EPISODES:
        print(f"CONAV_MAX_EPISODES {MAX_EPISODES} reached", flush=True)
        os._exit(0)
