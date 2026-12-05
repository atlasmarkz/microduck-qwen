"""Hooks called from Co-NavGPT2's main.py (patched in by conav_patch.py at install time; their code is not stored here).

- assign(): the frontier assignment each global step. CONAV_PLANNER selects it:
    vlm           Co-NavGPT: the VLM (here the local Qwen3-VL-4B server) assigns frontiers from the candidate maps
    greedy        each robot goes to its nearest frontier (geodesic, FMM over the obstacle map), no coordination
    cost_utility  Burgard et al. (T-RO 2005): robot-frontier pairs picked greedily by utility - BETA * cost, the
                  utility of frontiers within DISCOUNT_M of an assigned frontier reduced linearly
    random        a uniformly random frontier per robot (Co-NavGPT's random-sampling baseline)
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
        return {f"robot_{i}": f"frontier_{int(RNG.integers(n))}" for i in range(num_agents)}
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
              "metrics": flat}
    _state.update(start=now, calls=0, episodes=_state["episodes"] + 1)
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    if MAX_EPISODES and _state["episodes"] >= MAX_EPISODES:
        print(f"CONAV_MAX_EPISODES {MAX_EPISODES} reached", flush=True)
        os._exit(0)
