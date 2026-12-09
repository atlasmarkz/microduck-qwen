"""CoVer-Nav: Cooperative Verification for Multi-Robot Object Navigation (experiments/PLAN-OURS-MULTI.md, section 2).

Runs inside Co-NavGPT2's main loop (CONAV_PLANNER=cover; wired in by conav_hooks / conav_patch). It replaces the
frontier assignment and Co-NavGPT2's "any detection is the goal" rule with one team belief over where the target is:

- Target hypotheses. Every target-class detection is associated with (or creates) a hypothesis h on the shared map
  (Co-NavGPT2's Open3D frame, common to all robots) with log-odds l(h). Evidence, each a log-likelihood ratio:
  detector confidence, VLM verification of the crop (yes/no probability from the Qwen server's /v1/score, i.e. token
  probabilities, not parsed text), and negative evidence: h's surface is in a robot's current point cloud but no
  detection of the target class lands on it. Hypotheses below TAU_REJECT are rejected for the whole team; above
  TAU_CONFIRM they are confirmed.
- Where the target is. P(h) = sigmoid(l(h)) for open/confirmed hypotheses; the remaining mass lies beyond the
  frontiers, split by the VLM's probability over Co-NavGPT2's candidate frontier maps (/v1/score over frontier
  numbers) mixed with frontier size.
- Explore-or-verify allocation. Tasks are hypotheses (value P(h)) and frontiers (value of their mass); utility =
  value - BETA * geodesic metres; robots are matched to tasks by the Hungarian method, re-solved on events (new or
  changed hypothesis, a robot reaching its target) and every REPLAN_STEPS steps. A robot assigned an open hypothesis
  goes to a verification viewpoint (new bearing, VIEW_R from h); a robot assigned a confirmed hypothesis gets h's
  points as its goal object, so Co-NavGPT2's own approach-and-stop runs on it. Nothing else can make a robot stop.

All constants are in PARAMS; CONAV_COVER_PARAMS (JSON) overrides them with values fitted on the train-derived dev
split only. Ablation switches (PLAN-OURS-MULTI.md): CONAV_COVER_ABLATE = no_team_verify | no_negative | text_vlm |
conav_alloc (comma-separated).
"""

import base64
import json
import math
import os
import time
import urllib.request

import numpy as np

CELL_M = 0.05
PARAMS = {
    "prior_logodds": -0.5,      # l of a new hypothesis before its first detection's evidence
    "det_a": 1.0, "det_b": 0.0,  # detector LLR = det_a * logit(conf) + det_b
    "vlm_a": 1.0, "vlm_b": 0.0,  # VLM LLR = vlm_a * logit(p_yes) + vlm_b
    "neg_llr": -0.7,            # one observation of h's surface without a detection on it
    "evidence_gap_steps": 3,    # per robot and hypothesis, at most one detector / negative update per this many steps
    "tau_confirm": 2.0, "tau_reject": -2.5,
    "assoc_m": 1.0,             # detection centroid within this of a hypothesis centroid -> same hypothesis
    "visible_frac": 0.3, "visible_r": 0.10, "max_view_m": 3.5,
    "vlm_min_gap_steps": 5, "vlm_new_view_m": 1.0, "vlm_new_view_deg": 45.0,
    "view_r": 1.4,              # verification viewpoint distance from the hypothesis centroid
    "beta": 0.05,               # utility per metre of geodesic travel
    "size_weight": 0.5,         # frontier mass: (1 - w) * VLM probability + w * size share
    "max_frontiers": 10, "replan_steps": 25, "reach_m": 0.5,
}
if os.environ.get("CONAV_COVER_PARAMS"):
    PARAMS.update(json.load(open(os.environ["CONAV_COVER_PARAMS"])))
ABLATE = set(filter(None, os.environ.get("CONAV_COVER_ABLATE", "").split(",")))
SERVER = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
GOAL_WORDS = {"tv_monitor": "TV", "plant": "potted plant", "sofa": "sofa", "chair": "chair", "bed": "bed",
              "toilet": "toilet"}


def logit(p, eps=1e-4):
    p = min(max(float(p), eps), 1 - eps)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def score(messages, choices):
    """Probabilities over `choices` from the Qwen server's /v1/score (None if the server is unreachable)."""
    req = urllib.request.Request(SERVER + "/score", data=json.dumps({"messages": messages, "choices": choices}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["probs"]
    except Exception as e:  # noqa: BLE001  (logged; the caller falls back to no VLM evidence)
        print("CoVer-Nav score request failed:", e, flush=True)
        return None


def _jpeg_b64(bgr):
    import cv2

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode()


class Hypothesis:
    def __init__(self, hid, pts, step):
        self.id, self.l, self.status, self.created = hid, PARAMS["prior_logodds"], "open", step
        self.pts = pts
        self.centroid = pts.mean(axis=0)
        self.vlm_views = []          # (x, z) camera positions of VLM checks
        self.last_det, self.last_neg = {}, {}   # robot -> step
        self.n_det = self.n_neg = self.n_vlm = 0

    @property
    def p(self):
        return sigmoid(self.l)

    def add_points(self, pts, cap=3000):
        self.pts = np.concatenate([self.pts, pts])
        if len(self.pts) > cap:
            self.pts = self.pts[np.linspace(0, len(self.pts) - 1, cap).astype(int)]
        self.centroid = self.pts.mean(axis=0)


class Team:
    def __init__(self):
        self.hyps, self.next_id, self.version = [], 0, 0
        self.detected_now = {}       # robot -> (step, set of hypothesis ids detected in that frame)
        self.last_vlm = {}           # robot -> step
        self.tasks = {}              # robot -> ("explore", grid) | ("verify", hid, grid) | ("goto", hid)
        self.alloc_version, self.alloc_step = -1, -10 ** 9
        self.stats = {"hypotheses": 0, "confirmed": 0, "rejected": 0, "vlm_verify": 0, "vlm_frontier": 0,
                      "allocations": 0, "reconfirm_lost": 0, "goal_clipped": 0}

    # ------------------------------------------------------------------ evidence
    def _update(self, h, llr):
        before = h.status
        h.l += llr
        if h.l >= PARAMS["tau_confirm"]:
            h.status = "confirmed"
        elif h.l <= PARAMS["tau_reject"]:
            h.status = "rejected"
        else:
            h.status = "open"
        if h.status != before:
            self.version += 1
            if h.status in ("confirmed", "rejected"):
                self.stats[h.status] += 1
            if before == "confirmed":
                self.stats["reconfirm_lost"] += 1

    def detection(self, agent, pts, conf, xyxy, image):
        """A target-class detection (points in the shared Open3D frame)."""
        if len(pts) < 10:
            return
        step, rid = int(agent.l_step), agent.agent_id
        c = pts.mean(axis=0)
        live = [h for h in self.hyps if h.status != "rejected"]
        near = min(live, key=lambda h: np.linalg.norm(h.centroid - c), default=None)
        if near is not None and np.linalg.norm(near.centroid - c) <= PARAMS["assoc_m"]:
            h = near
            h.add_points(pts)
        else:
            if any(h.status == "rejected" and np.linalg.norm(h.centroid - c) <= PARAMS["assoc_m"] for h in self.hyps):
                return               # a place the team has already seen through: rejection is shared
            h = Hypothesis(self.next_id, pts, step)
            self.next_id += 1
            self.hyps.append(h)
            self.version += 1
            self.stats["hypotheses"] += 1
        s, ids = self.detected_now.get(rid, (None, set()))
        self.detected_now[rid] = (step, (ids if s == step else set()) | {h.id})
        if step - h.last_det.get(rid, -10 ** 9) >= PARAMS["evidence_gap_steps"]:
            h.last_det[rid] = step
            h.n_det += 1
            self._update(h, PARAMS["det_a"] * logit(conf) + PARAMS["det_b"])
        self._maybe_vlm(agent, h, xyxy, image)

    def _maybe_vlm(self, agent, h, xyxy, image):
        if h.status != "open" or image is None or "text_vlm" in ABLATE and h.n_vlm:
            return
        step, rid = int(agent.l_step), agent.agent_id
        if step - self.last_vlm.get(rid, -10 ** 9) < PARAMS["vlm_min_gap_steps"]:
            return
        cam = np.asarray(agent.camera_position, float)
        for (x, z) in h.vlm_views:   # only new views add information
            d_old = np.array([x, z]) - h.centroid[[0, 2]]
            d_new = cam[[0, 2]] - h.centroid[[0, 2]]
            ang = abs(math.degrees(math.atan2(d_old[0] * d_new[1] - d_old[1] * d_new[0], float(d_old @ d_new))))
            if np.hypot(*(cam[[0, 2]] - np.array([x, z]))) < PARAMS["vlm_new_view_m"] and ang < PARAMS["vlm_new_view_deg"]:
                return
        hgt, wid = image.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in xyxy]
        mx, my = (x1 - x0) // 5, (y1 - y0) // 5
        crop = image[max(y0 - my, 0):min(y1 + my, hgt), max(x0 - mx, 0):min(x1 + mx, wid)]
        if crop.size == 0:
            return
        goal = GOAL_WORDS.get(agent.goal_name, agent.goal_name)
        msg = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(crop)}},
            {"type": "text", "text": f"Is there a {goal} in this image? Answer Yes or No."}]}]
        probs = score(msg, ["Yes", "No"])
        self.last_vlm[rid] = step
        if probs is None:
            return
        h.vlm_views.append((float(cam[0]), float(cam[2])))
        h.n_vlm += 1
        self.stats["vlm_verify"] += 1
        p_yes = probs[0]
        if "text_vlm" in ABLATE:     # ablation A3: a hard yes/no answer instead of the probability
            p_yes = 0.9 if p_yes >= 0.5 else 0.1
        self._update(h, PARAMS["vlm_a"] * logit(p_yes) + PARAMS["vlm_b"])

    def frame(self, agent, frame_pts):
        """Negative evidence from one robot's current point cloud (shared frame): a hypothesis whose surface is in
        view, within range, with no target detection on it in this frame."""
        if "no_negative" in ABLATE or not len(frame_pts):
            return
        from scipy.spatial import cKDTree

        step, rid = int(agent.l_step), agent.agent_id
        cam = np.asarray(agent.camera_position, float)
        s, ids = self.detected_now.get(rid, (None, set()))
        detected = ids if s == step else set()
        tree = None
        for h in self.hyps:
            if h.status == "rejected" or h.id in detected:
                continue
            if not 0.5 <= np.linalg.norm(h.centroid - cam) <= PARAMS["max_view_m"]:
                continue
            if step - h.last_neg.get(rid, -10 ** 9) < PARAMS["evidence_gap_steps"]:
                continue
            if tree is None:
                tree = cKDTree(frame_pts)
            sample = h.pts[np.linspace(0, len(h.pts) - 1, min(100, len(h.pts))).astype(int)]
            dist, _ = tree.query(sample, distance_upper_bound=PARAMS["visible_r"])
            if np.mean(np.isfinite(dist)) >= PARAMS["visible_frac"]:
                h.last_neg[rid] = step
                h.n_neg += 1
                self._update(h, PARAMS["neg_llr"])

    # ------------------------------------------------------------------ allocation
    def _frontier_mass(self, agents, sizes, edge_map, top_view_map, pose_pred, n):
        size_share = np.asarray(sizes[:n], float) / max(float(np.sum(sizes[:n])), 1e-9)
        if "conav_alloc" in ABLATE or n == 1:
            return size_share
        from utils import chat_utils          # Co-NavGPT2's candidate maps (one image per frontier, frontier in red)

        maps = chat_utils.get_all_candidate_maps(edge_map, top_view_map, pose_pred)[:n]
        goal = GOAL_WORDS.get(agents[0].goal_name, agents[0].goal_name)
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                       base64.b64encode(m.getvalue()).decode()}} for m in maps]
        content.append({"type": "text", "text": (
            f"Images 0 to {n - 1} show the same top-down map of a house being explored; in each, one frontier "
            f"(boundary of the explored area) is highlighted in red and the robots are numbered. Which frontier is "
            f"most likely to lead to a {goal}? Answer with the image number only.")})
        probs = score([{"role": "user", "content": content}], [str(i) for i in range(n)])
        self.stats["vlm_frontier"] += 1
        if probs is None:
            return size_share
        w = PARAMS["size_weight"]
        return (1 - w) * np.asarray(probs) + w * size_share

    def _viewpoint(self, h, obstacle_map, explored_map, origin):
        """A free, explored cell VIEW_R from h whose bearing is farthest from earlier VLM views."""
        best, best_score = None, -1.0
        for k in range(16):
            a = 2 * math.pi * k / 16
            x, z = h.centroid[0] + PARAMS["view_r"] * math.cos(a), h.centroid[2] + PARAMS["view_r"] * math.sin(a)
            r, c = int(x / CELL_M + origin[0]), int(z / CELL_M + origin[1])
            if not (0 <= r < obstacle_map.shape[0] and 0 <= c < obstacle_map.shape[1]):
                continue
            if obstacle_map[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4].any() or not explored_map[r, c]:
                continue
            sep = min((abs(math.atan2(math.sin(a - math.atan2(vz - h.centroid[2], vx - h.centroid[0])),
                                      math.cos(a - math.atan2(vz - h.centroid[2], vx - h.centroid[0]))))
                       for vx, vz in h.vlm_views), default=math.pi)
            if sep > best_score:
                best, best_score = [r, c], sep
        if best is None:              # no clear cell yet: head for the hypothesis itself
            best = [int(h.centroid[0] / CELL_M + origin[0]), int(h.centroid[2] / CELL_M + origin[1])]
        return best

    def allocate(self, agents, obstacle_map, explored_map, top_view_map, map_process, pose_pred):
        from scipy.optimize import linear_sum_assignment
        import conav_hooks

        self.stats["allocations"] += 1
        origin = agents[0].origins_grid
        live = [h for h in self.hyps if h.status != "rejected"]
        tasks, values = [], []
        for h in live:
            tasks.append(("goto" if h.status == "confirmed" else "verify", h.id))
            values.append(1.0 if h.status == "confirmed" else h.p)
        sizes, edge_map, points = map_process.Frontier_Det(threshold_point=8)
        order = np.argsort(-np.asarray(sizes))[:PARAMS["max_frontiers"]] if len(sizes) else []
        n = len(order)
        if n:
            mass = self._frontier_mass(agents, [sizes[i] for i in order], _relabel(edge_map, order),
                                       top_view_map, pose_pred, n)
            rest = max(0.0, 1.0 - max([h.p for h in live], default=0.0))
            for j, i in enumerate(order):
                tasks.append(("explore", list(points[i])))
                values.append(rest * float(mass[j]))
        if not tasks:
            return {}
        k = len(agents)
        util = np.zeros((k, len(tasks)))
        for r, a in enumerate(agents):
            field = conav_hooks._geodesic(obstacle_map, a.current_grid_pose)
            for t, task in enumerate(tasks):
                cell = task[1] if task[0] == "explore" else _cell(self._hyp(task[1]).centroid, origin)
                util[r, t] = values[t] - PARAMS["beta"] * conav_hooks._frontier_cost(field, cell, a.current_grid_pose)
        if "no_team_verify" in ABLATE:     # ablation A1: a robot may verify only hypotheses it created itself
            for t, task in enumerate(tasks):
                if task[0] == "verify":
                    owner = min(self._hyp(task[1]).last_det, key=self._hyp(task[1]).last_det.get, default=None)
                    for r, a in enumerate(agents):
                        if a.agent_id != owner:
                            util[r, t] = -1e6
        if len(tasks) < k:               # fewer tasks than robots: duplicate the best tasks
            extra = np.argsort(-np.max(util, axis=0))[:k - len(tasks)]
            tasks += [tasks[t] for t in extra]
            util = np.concatenate([util, util[:, extra]], axis=1)
        rows, cols = linear_sum_assignment(-util)
        out = {}
        for r, t in zip(rows, cols):
            task = tasks[t]
            if task[0] == "verify":
                out[agents[r].agent_id] = ("verify", task[1],
                                           self._viewpoint(self._hyp(task[1]), obstacle_map, explored_map, origin))
            else:
                out[agents[r].agent_id] = task
        return out

    def _hyp(self, hid):
        return next(h for h in self.hyps if h.id == hid)

    def step(self, agents, obstacle_map, explored_map, top_view_map, map_process, pose_pred):
        """Called every step from main.py; returns each robot's goal cell and sets agent.object_pcd."""
        import open3d as o3d

        step = int(agents[0].l_step)
        reached = any(_reached(a, self.tasks.get(a.agent_id), self) for a in agents)
        stale = any(t[0] != "explore" and self._hyp(t[1]).status == "rejected" for t in self.tasks.values())
        if (self.version != self.alloc_version or reached or stale or not self.tasks
                or step - self.alloc_step >= PARAMS["replan_steps"]):
            new = self.allocate(agents, obstacle_map, explored_map, top_view_map, map_process, pose_pred)
            if new:
                self.tasks = new
            self.alloc_version, self.alloc_step = self.version, step
        goals = []
        for a in agents:
            task = self.tasks.get(a.agent_id)
            a.object_pcd = o3d.geometry.PointCloud()
            if task is None:
                rnd = np.random.default_rng(step + a.agent_id).random(2) * (obstacle_map.shape[0] - 1)
                goals.append([int(rnd[0]), int(rnd[1])])
            elif task[0] == "explore":
                goals.append([int(task[1][0]), int(task[1][1])])
            elif task[0] == "verify":
                goals.append(task[2])
            else:                                   # confirmed: Co-NavGPT2's approach and stop on h's points
                h = self._hyp(task[1])
                if h.status == "confirmed" and len(h.pts):
                    a.object_pcd.points = o3d.utility.Vector3dVector(h.pts)
                    # Co-NavGPT2's pcd_denoise_dbscan indexes the colours with the points' mask, so a cloud without
                    # one colour per point crashes it (Kaggle cover-smoke1, 2026-12-08); colours feed no decision
                    a.object_pcd.colors = o3d.utility.Vector3dVector(np.zeros((len(h.pts), 3)))
                goals.append(_cell(h.centroid, a.origins_grid))
        # A hypothesis centroid can lie off the map (depth points past the mapped area); Co-NavGPT2 indexes its goal map
        # with the goal, so it crashed (Kaggle cover-val100, 2026-12-09: index 509 on a 480-cell axis, that process
        # stopped after 21 of its 50 episodes). The goal is moved to the nearest map cell and the move is counted.
        hi = (obstacle_map.shape[0] - 1, obstacle_map.shape[1] - 1)
        for g in goals:
            clipped = [min(max(g[0], 0), hi[0]), min(max(g[1], 0), hi[1])]
            if clipped != list(g):
                self.stats["goal_clipped"] += 1
                g[:] = clipped
        return goals


def _cell(p, origin):
    return [int(p[0] / CELL_M + origin[0]), int(p[2] / CELL_M + origin[1])]


def _reached(agent, task, team):
    if task is None or task[0] == "goto":
        return False
    cell = task[1] if task[0] == "explore" else task[2]
    return math.hypot(agent.current_grid_pose[0] - cell[0], agent.current_grid_pose[1] - cell[1]) * CELL_M \
        < PARAMS["reach_m"]


def _relabel(edge_map, order):
    """Co-NavGPT2's edge map labels frontier i as i + 1; keep only `order`, relabelled 1..n in that order."""
    out = np.zeros_like(edge_map)
    for j, i in enumerate(order):
        out[edge_map == i + 1] = j + 1
    return out
