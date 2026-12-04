"""Habitat-style scoring of recorded MicroDuck episodes (experiments/benchmark-v1/PROTOCOL.md, section 2).

Definitions follow habitat-lab's ObjectNav task (`config/habitat/task/objectnav.yaml`: success = STOP within 0.1 m of a
goal viewpoint; SPL / SoftSPL / DistanceToGoal measures) and Anderson et al. 2018 for SPL. The map used for geodesics
and viewpoints is built from the scene file's truth and is used only here, for scoring.

    python -m microduck_qwen.bench_score RUN_DIR [RUN_DIR ...] --out scores.jsonl
"""

import argparse
import heapq
import json
import math
from pathlib import Path

import numpy as np

from .compare_runs import is_invalid
from .truth_score import MOVE_LATERAL_M, MOVE_TOLERANCE_M, requirements, target_positions, world_pose

CELL_M = 0.05
BODY_RADIUS_M = 0.14          # the navigator's body radius
VIEWPOINT_RADIUS_M = 1.0      # habitat ObjectNav viewpoints: within 1.0 m of the object, object in view
FIND_SUCCESS_M = 0.1          # habitat objectnav.yaml: success_distance 0.1 (to the nearest viewpoint)
RETURN_SUCCESS_M = 0.2        # habitat SuccessMeasurementConfig default (PointNav)
STRICT_REACH_M = 0.375        # the project's earlier bound to the ball centre, reported alongside
RESAMPLE_M = 0.05             # path length: keep a point only after this much displacement (gait sway)
FALL_Z_M = 0.07               # trunk height below this = fallen (standing trunk ~0.116 m)
OBJECTNAV_MIN_DSTAR_M = 1.0   # AMENDMENT-1: habitat pointnav_generator closest_dist_limit; shorter = instance approach
DECLARE = ("return_home", "done", "stop")
TERMINALS = ("done", "stop")
SQRT2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------------------------- geometry
def _segment_distance(px, py, x1, y1, x2, y2):
    """Distance from points (arrays) to the segment (x1, y1)-(x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / length2, 0.0, 1.0) if length2 > 0 else 0.0
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _segments_intersect_distance(a, b, c, d):
    """Least distance between segments ab and cd (2-D)."""
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return 0.0
    return float(min(_segment_distance(np.array(a[0]), np.array(a[1]), *c, *d),
                     _segment_distance(np.array(b[0]), np.array(b[1]), *c, *d),
                     _segment_distance(np.array(c[0]), np.array(c[1]), *a, *b),
                     _segment_distance(np.array(d[0]), np.array(d[1]), *a, *b)))


class ScoringMap:
    """Navigable 5 cm grid, geodesic distance fields and ObjectNav viewpoints for one scene."""

    def __init__(self, scene):
        self.scene = scene
        x0, x1, y0, y1 = scene["bounds"]
        self.x0, self.y0 = x0, y0
        self.nx, self.ny = int(math.ceil((x1 - x0) / CELL_M)), int(math.ceil((y1 - y0) / CELL_M))
        xs = x0 + (np.arange(self.nx) + 0.5) * CELL_M
        ys = y0 + (np.arange(self.ny) + 0.5) * CELL_M
        self.cx, self.cy = np.meshgrid(xs, ys, indexing="ij")
        clearance = np.full(self.cx.shape, np.inf)
        for wall in scene.get("walls", []):
            d = _segment_distance(self.cx, self.cy, wall["x1"], wall["y1"], wall["x2"], wall["y2"]) - wall["thickness"] / 2
            clearance = np.minimum(clearance, d)
        for circle in self._circles():
            clearance = np.minimum(clearance, np.hypot(self.cx - circle[0], self.cy - circle[1]) - circle[2])
        self.free = clearance >= BODY_RADIUS_M
        self._fields = {}

    def _circles(self):
        out = [(o["x"], o["y"], o["radius"]) for o in self.scene.get("obstacles", [])]
        out += [(o["x"], o["y"], o["radius"]) for o in self.scene["objects"].values()]
        return out

    def cell(self, x, y):
        return (min(max(int((x - self.x0) // CELL_M), 0), self.nx - 1),
                min(max(int((y - self.y0) // CELL_M), 0), self.ny - 1))

    def snap(self, x, y):
        """Nearest navigable cell and the Euclidean offset to it (a pose may sit inside the inflation margin)."""
        i, j = self.cell(x, y)
        if self.free[i, j]:
            return (i, j), 0.0
        cells = np.argwhere(self.free)
        d = np.hypot(self.cx[cells[:, 0], cells[:, 1]] - x, self.cy[cells[:, 0], cells[:, 1]] - y)
        k = int(d.argmin())
        return (int(cells[k, 0]), int(cells[k, 1])), float(d[k])

    def field(self, key, sources):
        """Geodesic distance (m) from the set of source cells to every navigable cell (8-connected Dijkstra)."""
        if key in self._fields:
            return self._fields[key]
        dist = np.full(self.free.shape, np.inf)
        queue = []
        for s in sources:
            dist[s] = 0.0
            queue.append((0.0, s))
        heapq.heapify(queue)
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]
        while queue:
            d, (i, j) = heapq.heappop(queue)
            if d > dist[i, j]:
                continue
            for di, dj, w in steps:
                a, b = i + di, j + dj
                if not (0 <= a < self.nx and 0 <= b < self.ny) or not self.free[a, b]:
                    continue
                if di and dj and not (self.free[i + di, j] and self.free[i, j + dj]):
                    continue  # no corner cutting
                nd = d + w * CELL_M
                if nd < dist[a, b]:
                    dist[a, b] = nd
                    heapq.heappush(queue, (nd, (a, b)))
        self._fields[key] = dist
        return dist

    def visible(self, px, py, tx, ty):
        """Straight line from (px, py) to the target crosses no wall or pillar (both are taller than the camera)."""
        for wall in self.scene.get("walls", []):
            if _segments_intersect_distance((px, py), (tx, ty), (wall["x1"], wall["y1"]), (wall["x2"], wall["y2"])) \
                    < wall["thickness"] / 2:
                return False
        for o in self.scene.get("obstacles", []):
            if float(_segment_distance(np.array(o["x"]), np.array(o["y"]), px, py, tx, ty)) < o["radius"]:
                return False
        return True

    def viewpoints(self, targets):
        """Navigable cells within 1.0 m of any target with a clear line of sight to it."""
        cells = set()
        for tx, ty in targets:
            near = np.argwhere(self.free & (np.hypot(self.cx - tx, self.cy - ty) <= VIEWPOINT_RADIUS_M))
            for i, j in near:
                if self.visible(self.cx[i, j], self.cy[i, j], tx, ty):
                    cells.add((int(i), int(j)))
        return sorted(cells)

    def distance(self, field, x, y):
        cell, offset = self.snap(x, y)
        return float(field[cell]) + offset


# ----------------------------------------------------------------------------------------------- episodes
def load_states(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append((row["t"], row["xyz"][0], row["xyz"][1], row["xyz"][2]))
    return rows


def path_length(rows):
    if not rows:
        return 0.0
    total, (_, lx, ly, _) = 0.0, rows[0]
    for _, x, y, _ in rows[1:]:
        step = math.hypot(x - lx, y - ly)
        if step >= RESAMPLE_M:
            total += step
            lx, ly = x, y
    return total


def score_episode(episode, scene, home, smap, states, first_truth=None):
    """Protocol v1 measures for one episode; `states` are (t, x, y, z) rows of the 10 Hz pose log."""
    steps = [s for s in episode.get("steps", []) if s.get("memory")]
    need = requirements(episode["teacher_specs"])
    out = {"kind": "move" if need["move"] else ("find_return" if need["home"] else "find"),
           "contacts": int(episode.get("scene_contact_steps_delta", 0) or 0)}
    error = str(episode.get("error") or "")
    if not steps or "cannot restore task start" in error:
        return {**out, "valid": False, "reason": error or "no steps"}
    actions = [((s.get("prediction") or {}).get("action") or {}).get("action") for s in steps]
    t0 = steps[0].get("sim_time")
    rows = [r for r in states if t0 is None or r[0] >= t0 - 1e-6]
    fallen = "fallen" in error or any(z < FALL_Z_M for _, _, _, z in rows)
    terminal = actions[-1] if actions[-1] in TERMINALS else None
    final = world_pose(steps[-1]["memory"], home)
    if rows:
        final = (rows[-1][1], rows[-1][2], final[2])
    start = (rows[0][1], rows[0][2]) if rows else world_pose(steps[0]["memory"], home)[:2]
    out.update(valid=True, fallen=bool(fallen), terminal=terminal, decisions=len(steps),
               path_m=round(path_length(rows), 3),
               vlm_calls=sum(1 for s in steps if (s.get("prediction") or {}).get("raw") is not None),
               vlm_latency_s=round(float(np.mean([s["prediction"]["latency_s"] for s in steps
                                                  if (s.get("prediction") or {}).get("latency_s") is not None] or [0.0])), 3),
               sim_s=round((rows[-1][0] - rows[0][0]) if len(rows) > 1 else 0.0, 2))

    if need["move"]:
        s0 = world_pose(steps[0]["memory"], home)
        sign = 1 if need["move"]["direction"] == "forward" else -1
        dx, dy = final[0] - s0[0], final[1] - s0[1]
        along = sign * (dx * math.cos(s0[2]) + dy * math.sin(s0[2]))
        lateral = abs(-dx * math.sin(s0[2]) + dy * math.cos(s0[2]))
        ok = terminal is not None and not fallen and abs(along - need["move"]["distance_m"]) <= MOVE_TOLERANCE_M \
            and lateral < MOVE_LATERAL_M
        return {**out, "group": "move", "success": bool(ok),
                "collision_free_success": bool(ok and out["contacts"] == 0), "move_along_m": round(along, 3),
                "move_lateral_m": round(lateral, 3)}

    targets = target_positions(need, scene, first_truth)
    if not targets:
        return {**out, "valid": False, "reason": "target not identifiable from truth"}
    views = smap.viewpoints(targets)
    if not views:
        return {**out, "valid": False, "reason": "no viewpoint for the target"}
    goal_field = smap.field(("views",) + tuple(views), views)
    d_star = smap.distance(goal_field, *start)

    # Declared arrival (habitat STOP): the first return_home / done / stop decision; the pose is the resting pose
    # before that decision. For a task without a return, only a terminal decision declares arrival.
    declare = DECLARE if need["home"] else TERMINALS
    arrival_index = next((k for k, a in enumerate(actions) if a in declare), None)
    if arrival_index is None:
        arrival_pose, arrival_t = final, None
    else:
        arrival_t = steps[arrival_index].get("sim_time")
        arrival_pose = world_pose(steps[arrival_index]["memory"], home)
        before = [r for r in rows if arrival_t is not None and r[0] <= arrival_t + 1e-6]
        if before:
            arrival_pose = (before[-1][1], before[-1][2], arrival_pose[2])
    dtg = smap.distance(goal_field, arrival_pose[0], arrival_pose[1])
    found = arrival_index is not None and dtg <= FIND_SUCCESS_M
    strict = arrival_index is not None and any(math.dist(arrival_pose[:2], t) <= STRICT_REACH_M for t in targets)
    l_find = path_length([r for r in rows if arrival_t is None or r[0] <= arrival_t + 1e-6])

    if need["home"]:
        home_cell, _ = smap.snap(*start)
        home_field = smap.field(("home", home_cell), [home_cell])
        return_error = smap.distance(home_field, final[0], final[1])
        returned = terminal == "done" and return_error <= RETURN_SUCCESS_M
        ended = returned
        l_star = 2 * d_star
    else:
        return_error, returned = None, None
        ended = terminal is not None
        l_star = d_star
    strict_success = strict and ended and not fallen
    # Amendment 1: habitat's episode filter (closest_dist_limit = 1 m) decides which episodes are ObjectNav episodes.
    objectnav = d_star >= OBJECTNAV_MIN_DSTAR_M
    if objectnav:
        success = found and ended and not fallen
        length = out["path_m"]
        spl = l_star / max(length, l_star) if success else 0.0
        soft = max(0.0, 1.0 - dtg / d_star) * d_star / max(l_find, d_star)
        nav = {"spl": round(spl, 4), "soft_spl": round(soft, 4), "dtg_m": round(dtg, 3)}
    else:
        success = strict_success
        nav = {"spl": None, "soft_spl": None, "dtg_m": None}
    return {**out, "group": "objectnav" if objectnav else "instance_approach", **nav,
            "success": bool(success), "find_success": bool(found), "return_success": returned,
            "strict_success": bool(strict_success), "collision_free_success": bool(success and out["contacts"] == 0),
            "viewpoint_dtg_m": round(dtg, 3), "d_star_m": round(d_star, 3), "l_star_m": round(l_star, 3),
            "l_find_m": round(l_find, 3), "return_error_m": None if return_error is None else round(return_error, 3),
            "viewpoints": len(views), "targets": [[round(x, 3), round(y, 3)] for x, y in targets]}


def score_run(run_dir):
    """One record per valid task of a run directory (same task validity rule as truth_score)."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    cache, out = {}, []
    for result in report["results"]:
        if is_invalid(result):
            continue
        seed_dir = run_dir / f"seed-{result['seed']}"
        if not seed_dir.is_dir():
            seed_dir = run_dir  # a single-seed run keeps the flat layout
        if seed_dir not in cache:
            simulator = json.loads((seed_dir / "simulator-0.json").read_text(encoding="utf-8"))
            scene = json.loads((seed_dir / "simulator-0.scene.json").read_text(encoding="utf-8"))
            cache[seed_dir] = (scene, simulator["home_pose"], ScoringMap(scene))
        scene, home, smap = cache[seed_dir]
        task_dir = seed_dir / Path(result["episode"]).parent.name
        episode = json.loads((task_dir / "episode.json").read_text(encoding="utf-8"))
        truth_path = task_dir / "step-000-truth.json"
        first_truth = json.loads(truth_path.read_text(encoding="utf-8"))["ground_truth"] if truth_path.exists() else None
        states = load_states(seed_dir / f"{task_dir.name}-states.jsonl")
        record = score_episode(episode, scene, home, smap, states, first_truth)
        record.update(run=run_dir.name, seed=result["seed"], task=task_dir.name,
                      old_truth=(episode.get("truth") or {}).get("verdict"))
        out.append(record)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w", encoding="utf-8") as handle:
        for run in args.runs:
            for record in score_run(run):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
