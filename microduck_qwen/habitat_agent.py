"""Single-robot HM3D ObjectNav agent: the MicroDuck skill harness on Habitat (benchmark v1, Habitat stage).

The frozen Qwen3-VL-4B planner chooses one bounded skill per decision from the current RGB image, the goal category and
the outcome of the skills it already ran; deterministic skills execute it with Habitat's discrete actions:

  look_around   turn 360 deg in place (12 x 30 deg) while the detector scans
  explore       walk to the nearest reachable frontier of the depth map, replanning every step, until the detector sees
                the goal category (then turn to face it) or no reachable frontier is left
  approach      walk to the nearest reachable free cell within APPROACH_M of the detected goal, then face it
  stop          Habitat STOP (the episode's declaration)

Perception: torchvision Mask R-CNN (COCO) for the six ObjectNav categories (all COCO classes), score >= DETECT_SCORE,
chosen a priori; a 5 cm top-down occupancy map from depth + GPS + compass. Termination rules (TR), as in MuJoCo: after
a verified approach only `stop` is legal; after an explore that found the goal, explore/look_around are illegal. An
illegal or unparseable decision is replaced by the legal action type the model itself scores highest (log-probability
of its JSON prefix), then regenerated with that prefix. No hyperparameter is tuned on val.

    python -m microduck_qwen.habitat_agent --out runs/habitat/objectnav-v2-val --start 0 --count 1000

The simulator (habitat-sim/habitat-lab, Python 3.9) runs as experiments/habitat/hab_server.py; this process starts it.
"""

import argparse
import json
import math
from multiprocessing.connection import Client
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import ROOT

CELL = 0.05
MAP_M = 50.0
DETECT_SCORE = 0.6
APPROACH_M = 1.0                    # ObjectNav viewpoints: navigable points within 1 m of the object
INFLATE_M = 0.25                    # agent radius 0.18 m + margin
FLOOR_Z, CEILING_Z = 0.15, 1.6      # points between these heights above the floor are obstacles
MAX_RANGE_M = 4.5
MAX_DECISIONS = 30                  # the 500-step episode limit is the binding budget
TURN_TOLERANCE_DEG = 20.0
FRONTIER_MIN_M = 1.0
COMPASS_SIGN = 1.0                  # +1 if turn_left increases the compass (verified in the first debug run)
GOAL_TO_COCO = {"chair": "chair", "sofa": "couch", "plant": "potted plant", "bed": "bed", "toilet": "toilet",
                "tv_monitor": "tv"}
GOAL_WORDS = {"tv_monitor": "TV monitor"}
UNKNOWN, FREE, OCCUPIED = 0, 1, 2
HAB_PY = os.environ.get("HABITAT_PY", "/content/mamba/envs/hab/bin/python")
SERVER = ROOT / "experiments/habitat/hab_server.py"


# ---- simulator client ----------------------------------------------------------------------------------------------
class Sim:
    def __init__(self, port=7950, split="val", start_server=True, scenes=""):
        self.process = None
        if start_server:
            log = open(Path(tempfile.gettempdir()) / f"hab-server-{port}.log", "w")
            self.process = subprocess.Popen([HAB_PY, "-u", str(SERVER), "--split", split, "--port", str(port),
                                             "--scenes", scenes],
                                            stdout=log, stderr=subprocess.STDOUT, cwd="/content")
        for _ in range(240):
            try:
                self.conn = Client(("127.0.0.1", port), authkey=b"microduck-habitat")
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("habitat server did not start")
        self.info = self.call(op="info")

    def call(self, **request):
        self.conn.send(request)
        return self.conn.recv()

    def close(self):
        try:
            self.call(op="close")
        except Exception:
            pass
        if self.process:
            self.process.wait(timeout=30)


def decode(obs):
    obs["rgb"] = np.frombuffer(obs["rgb"], np.uint8).reshape(obs["rgb_shape"])
    obs["depth"] = np.frombuffer(obs["depth"], np.float32).reshape(obs["depth_shape"])
    return obs


# ---- pose and map --------------------------------------------------------------------------------------------------
def pose(obs):
    """(x forward-at-start, y left-at-start, yaw counter-clockwise) in metres / radians, start = origin."""
    forward, right = obs["gps"]
    return forward, -right, COMPASS_SIGN * obs["compass"]


class Map:
    def __init__(self, info):
        self.n = int(MAP_M / CELL)
        self.grid = np.zeros((self.n, self.n), np.uint8)
        self.visited = np.zeros((self.n, self.n), bool)
        w, h, hfov = info["width"], info["height"], math.radians(info["hfov"])
        self.fx = (w / 2) / math.tan(hfov / 2)
        self.cx, self.cy = (w - 1) / 2, (h - 1) / 2
        self.cam_h = info["camera_height"]
        self.min_depth = info["min_depth"]
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self.u, self.v = u, v

    def index(self, x, y):
        return int(round(x / CELL)) + self.n // 2, int(round(y / CELL)) + self.n // 2

    def center(self, i, j):
        return (i - self.n // 2) * CELL, (j - self.n // 2) * CELL

    def points(self, depth, x, y, yaw, stride=4):
        """Depth pixels -> world points (x, y, z above floor), every `stride` pixels."""
        d = depth[::stride, ::stride]
        u, v = self.u[::stride, ::stride], self.v[::stride, ::stride]
        valid = (d > self.min_depth + 1e-3) & (d < MAX_RANGE_M)
        d, u, v = d[valid], u[valid], v[valid]
        right = (u - self.cx) * d / self.fx
        down = (v - self.cy) * d / self.fx
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * d + s * right          # forward d, left = -right
        wy = y + s * d - c * right
        wz = self.cam_h - down
        return wx, wy, wz, u, v

    def carve(self, x, y, ex, ey):
        length = math.hypot(ex - x, ey - y)
        steps = max(int(length / (CELL / 2)), 1)
        ts = np.linspace(0, 1, steps, endpoint=False)
        ci = np.round((x + ts * (ex - x)) / CELL).astype(int) + self.n // 2
        cj = np.round((y + ts * (ey - y)) / CELL).astype(int) + self.n // 2
        keep = (ci >= 0) & (ci < self.n) & (cj >= 0) & (cj < self.n)
        ci, cj = ci[keep], cj[keep]
        self.grid[ci, cj] = np.where(self.grid[ci, cj] == OCCUPIED, OCCUPIED, FREE)

    def update(self, depth, x, y, yaw):
        # Columns that see nothing within range (all depth at or beyond MAX_RANGE_M, e.g. through a doorway) are open
        # space up to the range limit.
        sub = depth[::4, ::4]
        for col in np.flatnonzero((sub >= MAX_RANGE_M).all(axis=0)):
            angle = yaw - math.atan((col * 4 - self.cx) / self.fx)
            self.carve(x, y, x + MAX_RANGE_M * math.cos(angle), y + MAX_RANGE_M * math.sin(angle))
        wx, wy, wz, u, _ = self.points(depth, x, y, yaw)
        i0, j0 = self.index(x, y)
        self.visited[i0, j0] = True
        r = int(0.2 / CELL)
        self.grid[i0 - r:i0 + r + 1, j0 - r:j0 + r + 1] = np.where(
            self.grid[i0 - r:i0 + r + 1, j0 - r:j0 + r + 1] == OCCUPIED, OCCUPIED, FREE)
        obstacle = (wz > FLOOR_Z) & (wz < CEILING_Z)
        # Free space: along each image column, from the robot to the nearest obstacle (or the farthest floor point).
        for col in np.unique(u):
            sel = u == col
            ox, oy, ob = wx[sel], wy[sel], obstacle[sel]
            dist = np.hypot(ox - x, oy - y)
            if ob.any():
                k = np.argmin(np.where(ob, dist, np.inf))
                end, hit = (ox[k], oy[k]), True
            else:
                k = np.argmax(dist)
                end, hit = (ox[k], oy[k]), False
            self.carve(x, y, end[0], end[1])
            if hit:
                hi, hj = self.index(*end)
                if 0 <= hi < self.n and 0 <= hj < self.n:
                    self.grid[hi, hj] = OCCUPIED
        oi = np.round(wx[obstacle] / CELL).astype(int) + self.n // 2
        oj = np.round(wy[obstacle] / CELL).astype(int) + self.n // 2
        keep = (oi >= 0) & (oi < self.n) & (oj >= 0) & (oj < self.n)
        self.grid[oi[keep], oj[keep]] = OCCUPIED

    def mark_blocked_ahead(self, x, y, yaw, distance=0.3):
        i, j = self.index(x + distance * math.cos(yaw), y + distance * math.sin(yaw))
        self.grid[i - 1:i + 2, j - 1:j + 2] = OCCUPIED

    def window(self, x, y, margin_m=1.5):
        """Index box around the known part of the map and the robot (planning never needs the rest)."""
        known = np.argwhere(self.grid != UNKNOWN)
        i0, j0 = self.index(x, y)
        lo = np.minimum(known.min(0), (i0, j0)) if len(known) else np.array((i0, j0))
        hi = np.maximum(known.max(0), (i0, j0)) if len(known) else np.array((i0, j0))
        m = int(margin_m / CELL)
        return (slice(max(lo[0] - m, 0), min(hi[0] + m + 1, self.n)), slice(max(lo[1] - m, 0), min(hi[1] + m + 1, self.n)))

    def costs(self, x, y):
        """Geodesic cost field (metres) over non-obstacle space with obstacles inflated, the robot cell always free;
        computed in the known window and returned full-size (inf outside), with a traceback in full-map indices."""
        from scipy import ndimage
        from skimage.graph import MCP_Geometric

        win = self.last_window = self.window(x, y)
        grid = self.grid[win]
        r = int(round(INFLATE_M / CELL))
        disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
        blocked = ndimage.binary_dilation(grid == OCCUPIED, structure=disk)
        # As SemExp's local planner: unknown space is traversable, only observed obstacles (inflated) block. Free space
        # from depth is only seen along camera rays, so requiring known-free cells cuts the robot off from open space.
        passable_w = ~blocked
        i0, j0 = self.index(x, y)
        a, b = i0 - win[0].start, j0 - win[1].start
        passable_w[max(a - 2, 0):a + 3, max(b - 2, 0):b + 3] = True
        mcp = MCP_Geometric(np.where(passable_w, 1.0, np.inf))
        field_w, _ = mcp.find_costs([(a, b)])
        field = np.full((self.n, self.n), np.inf)
        field[win] = field_w * CELL
        passable = np.zeros((self.n, self.n), bool)
        passable[win] = passable_w
        off = (win[0].start, win[1].start)

        class Trace:
            def traceback(self, cell):
                return [(p + off[0], q + off[1]) for p, q in mcp.traceback((cell[0] - off[0], cell[1] - off[1]))]

        return field, Trace(), passable

    def frontiers(self, passable):
        """Free cells next to unknown space, in clusters of >= 8 cells, reachable through a passable neighbour (computed
        in the window of the last costs() call)."""
        from scipy import ndimage

        win = self.last_window
        grid = self.grid[win]
        near_unknown = ndimage.binary_dilation(grid == UNKNOWN, iterations=1)
        frontier = (grid == FREE) & near_unknown
        labels, n = ndimage.label(frontier, structure=np.ones((3, 3)))
        sizes = ndimage.sum(frontier, labels, range(1, n + 1))
        keep = np.isin(labels, [k + 1 for k, s in enumerate(sizes) if s >= 8])
        out = np.zeros((self.n, self.n), bool)
        # The robot cannot stand on a frontier cell next to a wall; it goes to a passable cell next to the frontier.
        out[win] = passable[win] & ndimage.binary_dilation(keep, iterations=3)
        return out


# ---- detector ------------------------------------------------------------------------------------------------------
class Detector:
    def __init__(self):
        import torch
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

        weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.model = maskrcnn_resnet50_fpn_v2(weights=weights).eval().cuda()
        self.names = weights.meta["categories"]
        self.torch = torch
        self.calls = 0

    def __call__(self, rgb, goal):
        """Masks (bool H x W) and scores of detections of the goal category with score >= DETECT_SCORE."""
        torch = self.torch
        self.calls += 1
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            x = torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1).float() / 255
            out = self.model([x])[0]
        want = GOAL_TO_COCO[goal]
        found = []
        for label, score, mask in zip(out["labels"].tolist(), out["scores"].tolist(), out["masks"]):
            if self.names[label] == want and score >= DETECT_SCORE:
                found.append(((mask[0] > 0.5).cpu().numpy(), score))
        return found


# ---- skills --------------------------------------------------------------------------------------------------------
class Episode:
    def __init__(self, sim, detector, index, out_dir):
        self.sim, self.detector = sim, detector
        self.obs = decode(sim.call(op="reset", index=index))
        self.goal = self.obs["goal"]
        self.map = Map(sim.info["config"])
        self.target = None              # (x, y) of the best detection so far
        self.target_score = 0.0
        self.reached = np.zeros((self.map.n, self.map.n), bool)   # frontier spots already reached
        self.actions = []
        self.out_dir = out_dir
        self.observe()

    @property
    def done(self):
        return self.obs["done"]

    def observe(self):
        """Update the map and the goal estimate from the current frame; remember whether the goal is in view now."""
        x, y, yaw = pose(self.obs)
        self.map.update(self.obs["depth"], x, y, yaw)
        self.seen_now = False
        for mask, score in self.detector(self.obs["rgb"], self.goal):
            d = self.obs["depth"]
            sel = mask & (d > self.map.min_depth + 1e-3) & (d < MAX_RANGE_M)
            if sel.sum() < 30:
                continue
            u, dd = self.map.u[sel], d[sel]
            right = (u - self.map.cx) * dd / self.map.fx
            c, s = math.cos(yaw), math.sin(yaw)
            px, py = float(np.median(x + c * dd + s * right)), float(np.median(y + s * dd - c * right))
            self.seen_now = True
            if self.target is None or score >= self.target_score:
                self.target, self.target_score = (px, py), float(score)

    def act(self, action):
        if self.done:
            return False
        before = pose(self.obs)
        self.obs = decode(self.sim.call(op="step", action=action))
        self.actions.append(action)
        if action == "move_forward":
            after = pose(self.obs)
            if math.hypot(after[0] - before[0], after[1] - before[1]) < 0.05:
                self.map.mark_blocked_ahead(*before)
        if not self.done:
            self.observe()
        return True

    def turn_towards(self, tx, ty):
        for _ in range(12):
            x, y, yaw = pose(self.obs)
            err = math.degrees((math.atan2(ty - y, tx - x) - yaw + math.pi) % (2 * math.pi) - math.pi)
            if abs(err) <= 15 or self.done:
                return
            self.act("turn_left" if err > 0 else "turn_right")

    def follow(self, goal_cells, stop_when_seen=False, max_steps=500):
        """Walk along the geodesic path to the cheapest of `goal_cells` (bool mask), replanning each step."""
        for _ in range(max_steps):
            if self.done:
                return "steps exhausted"
            if stop_when_seen and self.seen_now:
                return "found"
            x, y, yaw = pose(self.obs)
            field, mcp, passable = self.map.costs(x, y)
            targets = goal_cells(passable, field) if callable(goal_cells) else goal_cells
            if not targets.any():
                return "no target cells"
            reach = np.where(targets, field, np.inf)
            if not np.isfinite(reach).any():
                return "unreachable"
            gi, gj = np.unravel_index(np.argmin(reach), reach.shape)
            if reach[gi, gj] < 0.15:
                return "arrived"
            path = mcp.traceback((gi, gj))
            # Waypoint: the first path cell at least 0.5 m away (or the goal).
            way = path[-1]
            for cell in path:
                cx, cy = self.map.center(*cell)
                if math.hypot(cx - x, cy - y) >= 0.5:
                    way = cell
                    break
            wx, wy = self.map.center(*way)
            err = math.degrees((math.atan2(wy - y, wx - x) - yaw + math.pi) % (2 * math.pi) - math.pi)
            if abs(err) > TURN_TOLERANCE_DEG:
                self.act("turn_left" if err > 0 else "turn_right")
            else:
                self.act("move_forward")
        return "step budget"

    # skills: each returns a short result string recorded in the planner memory
    def look_around(self):
        found = False
        for _ in range(12):
            if self.done:
                break
            self.act("turn_left")
            found = found or self.seen_now
        return "detected the goal" if found or self.seen_now else "goal not detected"

    def explore(self):
        """Frontier exploration until the goal is in view. Frontiers within FRONTIER_MIN_M of the robot are ignored (the
        edge of its own footprint is not an unexplored room); with none left, turn 90 degrees to look before retrying."""
        if self.seen_now:
            return "found"
        n = self.map.n
        ii, jj = np.mgrid[0:n, 0:n]
        result, misses = "no frontier", 0
        while misses < 4 and not self.done and not self.seen_now:
            x, y, _ = pose(self.obs)
            i0, j0 = self.map.index(x, y)
            far = np.hypot(ii - i0, jj - j0) * CELL >= FRONTIER_MIN_M
            result = self.follow(lambda passable, field: self.map.frontiers(passable) & far & ~self.reached,
                                 stop_when_seen=True)
            if result in ("found", "steps exhausted", "step budget"):
                break
            if result == "arrived":          # reached a frontier: the map grew; never pick this spot again
                x, y, _ = pose(self.obs)
                i0, j0 = self.map.index(x, y)
                self.reached |= np.hypot(ii - i0, jj - j0) * CELL <= FRONTIER_MIN_M
                continue
            misses += 1                       # no reachable frontier: look around a quarter turn, then retry
            for _ in range(3):
                if self.done or self.seen_now:
                    break
                self.act("turn_left")
        if self.seen_now and self.target:
            self.turn_towards(*self.target)
            return "found"
        return result

    def approach(self):
        """Walk to the reachable cell closest to the goal estimate, then face it; arrival when that cell is within
        APPROACH_M (the ObjectNav viewpoint radius: navigable points within 1 m of the object). While the closest
        reachable cell is farther, walk there, look at the goal and repeat as the map grows."""
        if self.target is None:
            return "no detected target"
        n = self.map.n
        ii, jj = np.mgrid[0:n, 0:n]
        best = math.inf
        for _ in range(8):
            if self.done:
                return "steps exhausted"
            tx, ty = self.target                 # refined by every new detection on the way
            dist = np.hypot((ii - n // 2) * CELL - tx, (jj - n // 2) * CELL - ty)
            x, y, _ = pose(self.obs)
            field, _, passable = self.map.costs(x, y)
            reachable = passable & np.isfinite(field)
            if not reachable.any():
                return "unreachable"
            closest = float(dist[reachable].min())
            result = self.follow(lambda passable, field: passable & np.isfinite(field) & (dist <= closest + 0.05))
            if result != "arrived":
                return result
            self.turn_towards(tx, ty)
            if closest <= APPROACH_M:
                return "arrived"
            if closest > best - 0.1:             # no progress towards the goal
                return "unreachable"
            best = closest
        return "unreachable"


# ---- planner -------------------------------------------------------------------------------------------------------
SKILLS = ("look_around", "explore", "approach", "stop")
FAILURES = ("unreachable", "no frontier", "no target cells", "no detected target", "goal not detected")


def prompt(goal, memory):
    word = GOAL_WORDS.get(goal, goal)
    feedback = ""
    last = memory[-1] if memory else None
    if last and last["action"] == "approach" and last["result"] == "arrived":
        feedback = f"\nExecutor feedback: the approach succeeded; the robot is next to the {word} and facing it. Output stop."
    elif last and last["action"] in ("explore", "look_around") and last["result"] in ("found", "detected the goal"):
        feedback = (f"\nExecutor feedback: the detector sees the {word}; it is in front of the robot. "
                    "Approach it now; do not explore again.")
    return ("Habitat house simulation. You control a robot looking for an object. Based on the image, the goal and the "
            "skills already run, output the next single JSON action, no explanation. Skills: "
            '{"action":"look_around"} (turn 360 degrees in place while the object detector scans); '
            '{"action":"explore"} (walk to unexplored areas until the detector sees the goal, then face it); '
            '{"action":"approach"} (walk to the detected goal object and stop next to it, facing it); '
            '{"action":"stop"} (declare that the robot is next to the goal; ends the episode, so only after a '
            "successful approach). Do not repeat a skill that already succeeded."
            f"\nMemory={json.dumps(memory, separators=(',', ':'))}\nGoal: find a {word}." + feedback)


def violation(action, memory, tr=True):
    """Termination rules (TR): after a verified approach only stop; after explore/look_around found the goal, no further
    search; no immediate repeat of a skill that just failed."""
    if not tr or not memory:
        return None
    last = memory[-1]
    if last["action"] == "approach" and last["result"] == "arrived" and action != "stop":
        return "only stop after a verified approach"
    if last["action"] in ("explore", "look_around") and last["result"] in ("found", "detected the goal") \
            and action in ("explore", "look_around"):
        return "search again for a goal already found"
    return None


def parse(raw):
    import re

    for match in reversed(re.findall(r"\{[^{}]*\}", raw or "")):
        try:
            action = json.loads(match).get("action")
        except ValueError:
            continue
        if action in SKILLS:
            return action
    return None


class Planner:
    def __init__(self, tr=True):
        from .vision_torch import load_model

        self.model, self.processor = load_model()
        self.tr = tr

    def decide(self, image_path, goal, memory):
        from .vision_torch import generate_text, generate_with_prefix, prefix_logprobs

        text = prompt(goal, memory)
        raw, latency = generate_text(self.model, self.processor, image_path, text, max_new_tokens=40)
        action = parse(raw)
        reason = "unparseable" if action is None else violation(action, memory, self.tr)
        record = {"raw": raw, "latency_s": round(latency, 3), "action": action}
        if reason:
            legal = [a for a in SKILLS if violation(a, memory, self.tr) is None]
            prefixes = {'{"action":"' + a: a for a in legal}
            scores = prefix_logprobs(self.model, self.processor, image_path, text, list(prefixes))
            best = max(scores, key=scores.get)
            forced = generate_with_prefix(self.model, self.processor, image_path, text, best, max_new_tokens=20)
            record.update(replaced=reason, action=prefixes[best], forced=forced)
        return record


# ---- runner --------------------------------------------------------------------------------------------------------
def run_episode(sim, detector, planner, index, out_dir):
    from PIL import Image

    started = time.perf_counter()
    ep = Episode(sim, detector, index, out_dir)
    memory, decisions = [], []
    frame_dir = out_dir / "frames" / f"{index:04d}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    stopped = False
    for k in range(MAX_DECISIONS):
        if ep.done:
            break
        image = frame_dir / f"decision-{k:02d}.jpg"
        Image.fromarray(ep.obs["rgb"]).save(image, quality=90)
        record = planner.decide(str(image), ep.goal, memory)
        action = record["action"]
        t0 = time.perf_counter()
        if action == "stop":
            ep.act("stop")
            stopped = True
            result = "stopped"
        else:
            result = getattr(ep, action)()
        record.update(result=result, steps_after=ep.obs["steps"], skill_s=round(time.perf_counter() - t0, 2))
        decisions.append(record)
        memory.append({"action": action, "result": result})
        if stopped:
            break
    metrics = sim.call(op="metrics")
    return {"index": index, "episode_id": ep.obs["episode_id"], "scene": ep.obs["scene_id"], "goal": ep.goal,
            "metrics": metrics, "stopped": stopped, "steps": len(ep.actions), "decisions": decisions,
            "target": ep.target, "target_score": ep.target_score, "final_pose": list(pose(ep.obs)),
            "detector_calls": detector.calls, "wall_s": round(time.perf_counter() - started, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--port", type=int, default=7950)
    parser.add_argument("--scenes", default="", help="comma-separated scene names (e.g. the train dev scenes)")
    parser.add_argument("--stride", type=int, default=1,
                        help="run every n-th episode; 0 = spread --count episodes evenly over the whole split")
    parser.add_argument("--no-tr", action="store_true", help="disable the termination rules")
    parser.add_argument("--calibrate", action="store_true", help="print GPS/compass after move_forward and turn_left")
    args = parser.parse_args()
    if args.calibrate:
        sim = Sim(args.port, args.split)
        obs = decode(sim.call(op="reset", index=args.start))
        print("CAL start", obs["gps"], obs["compass"])
        for action in ("move_forward", "turn_left", "turn_left", "move_forward"):
            obs = decode(sim.call(op="step", action=action))
            print("CAL", action, [round(v, 3) for v in obs["gps"]], round(obs["compass"], 3))
        sim.close()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "episodes.jsonl"
    done = {json.loads(line)["index"] for line in results.open(encoding="utf-8")} if results.exists() else set()
    sim = Sim(args.port, args.split, scenes=args.scenes)
    (args.out / "config.json").write_text(json.dumps({**sim.info, "detect_score": DETECT_SCORE, "approach_m": APPROACH_M,
                                                       "max_decisions": MAX_DECISIONS, "tr": not args.no_tr,
                                                       "compass_sign": COMPASS_SIGN}, indent=2), encoding="utf-8")
    detector, planner = Detector(), Planner(tr=not args.no_tr)
    try:
        stride = args.stride or max(1, (sim.info["episodes"] - args.start) // args.count)
        for index in range(args.start, min(args.start + args.count * stride, sim.info["episodes"]), stride):
            if index in done:
                continue
            record = run_episode(sim, detector, planner, index, args.out)
            with results.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            m = record["metrics"]
            print(f"EPISODE {index} {record['goal']} success {m.get('success')} spl {m.get('spl'):.3f} "
                  f"steps {record['steps']} wall {record['wall_s']}s", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
