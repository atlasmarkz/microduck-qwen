"""Coordination layer of the multi-MicroDuck benchmark (MULTIAGENT-DESIGN.md section 3).

Every duck runs the single-agent harness; an arm changes only (a) which occupancy map a duck's explore skill builds
on (its own, fresh per explore call as in the single-agent harness, or one map shared by the team) and (b) which
frontier cells the duck may choose as its next exploration goal. Everything else — walker, perception, navigator,
clearance guard, approach, declaration — is the single-agent code.

Communicating arms also share each duck's current position: teammates steer route planning (mapping.PEER_BLOCK_M);
the navigator's safety guard keeps checking static obstacles only, and physical contacts are counted, not prevented.
The independent arm shares nothing and sees teammates only through its own depth camera.

The explore skill calls the hooks below through `executor.team` / `executor.duck`; when they are absent (every
single-agent run) explore behaves exactly as before.
"""

import math
import threading

from .mapping import OccupancyMap


class Coordinator:
    """Base arm: holds the team's shared state; subclasses choose map sharing and frontier allocation."""

    name = "base"
    shares_map = False
    shares_positions = False

    def __init__(self, ducks, seed=0, vlm=None, workdir=None):
        self.ducks, self.seed, self.vlm, self.workdir = ducks, seed, vlm, workdir
        self.lock = threading.RLock()
        self.shared_map = OccupancyMap() if self.shares_map else None
        self.positions = {}
        self.claims = {}
        self.messages = 0
        self.vlm_calls = 0
        self.log = []

    # ---- the team's VLM: the ducks' own frozen Qwen, one call at a time ---------------------------------------
    def vlm_generate(self, images, prompt, max_new_tokens=200):
        from .vision_torch import generate_text

        with self.vlm.lock:
            raw, _ = generate_text(self.vlm.planner.model, self.vlm.planner.processor, images, prompt, max_new_tokens)
        with self.lock:
            self.vlm_calls += 1
        return raw

    def vlm_logodds(self, image, prompt):
        """log P('Yes') - log P('No') for the first answer token: a graded score that keeps ranking views even when
        the model is confident the answer is No (the probability itself saturates at 0 for most views)."""
        from .vision_torch import prefix_logprobs

        with self.vlm.lock:
            scores = prefix_logprobs(self.vlm.planner.model, self.vlm.planner.processor, image, prompt, ["Yes", "No"])
        with self.lock:
            self.vlm_calls += 1
        return scores["Yes"] - scores["No"]

    def observe(self, duck, frame, colour):
        """Every look of every duck (explore skill). Base arms ignore it."""

    # ---- map ---------------------------------------------------------------------------------------------------
    def mapper_for(self, duck):
        """The map a duck's explore call builds on: the team's shared map, or a fresh map (single-agent behaviour)."""
        return self.shared_map if self.shares_map else OccupancyMap()

    # ---- what a duck tells the team ----------------------------------------------------------------------------
    def publish(self, duck, position):
        with self.lock:
            self.positions[duck] = (float(position[0]), float(position[1]))
            if self.shares_positions:
                self.messages += 1

    def claim(self, duck, goal):
        with self.lock:
            self.claims[duck] = (float(goal[0]), float(goal[1]))
            self.log.append({"duck": duck, "claim": [round(goal[0], 2), round(goal[1], 2)]})

    def sighted(self, duck, colour, seen=None):
        """A fully visible ball of the target colour in this duck's view (`seen`: its candidates, with world
        positions). Base arms only log it."""
        with self.lock:
            self.log.append({"duck": duck, "sighted": colour})

    def suspected(self, duck, xy):
        """A target-coloured ball seen only partly by this duck (its explore skill will look again itself)."""

    def duck_ended(self, duck, report):
        """This duck's episode is over (team_run): a declaration, a failed skill, its step limit, or a teammate's
        declaration. Base arms ignore it."""

    def verify_target(self, duck, position):
        """A point the team asks this duck to walk to and look at (the explore skill treats it as a suspect), or None.
        Base arms never ask."""
        return None

    def may_approach(self, duck, seen):
        """Whether this duck may stop exploring and approach the ball it has just seen. Base arms: always."""
        return True

    def keep_searching(self, duck, mapper):
        """Whether a duck with no reachable frontier keeps searching instead of ending its episode. Base arms: never."""
        return False

    # ---- what the team tells a duck ----------------------------------------------------------------------------
    def peer_points(self, duck):
        if not self.shares_positions:
            return []
        with self.lock:
            return [p for d, p in self.positions.items() if d != duck]

    def robot_points(self, duck, own_xy):
        """Every robot centre this duck knows: its own (camera position, within 0.1 m of the trunk) and the shared
        positions of its teammates. Publishes its own position as a side effect."""
        self.publish(duck, own_xy)
        with self.lock:
            return list(self.positions.values())

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        """{cell: (x, y)} the duck may choose among, or None for the single-agent rule (nearest reachable frontier)."""
        return None

    def summary(self):
        with self.lock:
            return {"arm": self.name, "messages": self.messages, "vlm_calls": self.vlm_calls, "claims": len(self.log),
                    "log": self.log[-200:]}


class Independent(Coordinator):
    """Lower bound: no communication, each duck on its own fresh map (the single-agent harness, side by side)."""

    name = "independent"


class Greedy(Coordinator):
    """Visser et al. 2013, as used by Co-NavGPT and MCoCoNav: one shared map, each duck takes its nearest frontier."""

    name = "greedy"
    shares_map = True
    shares_positions = True


class CostUtility(Coordinator):
    """Juliá et al. 2012 (baseline of Co-NavGPT and MCoCoNav), with Burgard-style utility discounting: one shared map;
    a duck takes the frontier cluster maximising U - BETA * C, where U is the cluster size (expected information) reduced
    near teammates' current goals and C the geodesic path cost from the duck."""

    name = "cost_utility"
    shares_map = True
    shares_positions = True
    BETA = 0.5            # metres of frontier per metre of travel
    DISCOUNT_RADIUS_M = 1.5

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        best = None
        with self.lock:
            others = [g for d, g in self.claims.items() if d != duck]
        for centroid, size, cells in reachable_clusters(mapper, field, avoid):
            cost = min(field[c] for c in cells)
            discount = max((max(0.0, 1.0 - distance(centroid, g) / self.DISCOUNT_RADIUS_M) for g in others), default=0.0)
            score = size * (1.0 - discount) - self.BETA * cost
            if best is None or score > best[0]:
                best = (score, cells)
        return best[1] if best else {}


class RandomSample(Coordinator):
    """'Random Sample on Map' (baseline of Co-NavGPT and MCoCoNav): one shared map; each duck goes to a uniformly
    random reachable frontier cluster."""

    name = "random"
    shares_map = True
    shares_positions = True

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        import random
        self.rng = random.Random(seed)

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        clusters = reachable_clusters(mapper, field, avoid)
        if not clusters:
            return {}
        with self.lock:
            return self.rng.choice(clusters)[2]


class DM3Nav(Coordinator):
    """Kashiri et al. 2026 (baseline of HM3D-M3), decentralised: each duck keeps its own map across explore calls and
    broadcasts its position and intended goal; frontier choice is distance-weighted, penalising frontiers near a
    teammate's intended goal. No central planner and no shared map."""

    name = "dm3nav"
    shares_map = False
    shares_positions = True
    INTENT_WEIGHT = 1.0
    INTENT_CAP_M = 3.0

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        self.maps = {}

    def mapper_for(self, duck):
        with self.lock:
            return self.maps.setdefault(duck, OccupancyMap())

    def claim(self, duck, goal):
        super().claim(duck, goal)
        with self.lock:
            self.messages += 1  # intent broadcast

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        with self.lock:
            intents = [g for d, g in self.claims.items() if d != duck]
        best = None
        for centroid, size, cells in reachable_clusters(mapper, field, avoid):
            cost = min(field[c] for c in cells)
            away = min((distance(centroid, g) for g in intents), default=self.INTENT_CAP_M)
            score = cost - self.INTENT_WEIGHT * min(away, self.INTENT_CAP_M)
            if best is None or score < best[0]:
                best = (score, cells)
        return best[1] if best else {}


MAX_FRONTIERS_IN_PROMPT = 8


class _MapPromptArm(Coordinator):
    """Shared machinery of the arms that show Qwen the team's map: numbered frontiers, robot markers."""

    shares_map = True
    shares_positions = True

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        self.frames = {}
        self.renders = 0

    def observe(self, duck, frame, colour):
        with self.lock:
            self.frames[duck] = frame

    def numbered_frontiers(self, mapper):
        """The largest frontier clusters, numbered 1..n in the image and the prompt."""
        clusters = sorted(frontier_clusters(mapper), key=lambda c: -c[1])[:MAX_FRONTIERS_IN_PROMPT]
        return {k + 1: c for k, c in enumerate(clusters)}

    def render(self, mapper, numbered, tag):
        with self.lock:
            positions = dict(self.positions)
            self.renders += 1
            path = self.workdir / f"{self.name}-map-{self.renders:04d}-{tag}.png"
        render_map(mapper, numbered, positions, path)
        return path

    def camera_image(self, duck, tag):
        with self.lock:
            frame = self.frames.get(duck)
            self.renders += 1
            path = self.workdir / f"{self.name}-view-{self.renders:04d}-{tag}.png"
        if frame is None:
            return None
        from PIL import Image
        Image.fromarray(frame.rgb).save(path)
        return path

    def pick(self, numbered, chosen, field, avoid):
        """Reachable cells of the chosen numbered frontier, or None when it is not reachable for this duck."""
        if chosen not in numbered:
            return None
        cells = {c: xy for c, xy in numbered[chosen][2].items()
                 if math.isfinite(field[c]) and field[c] >= 0.4 and not any(distance(xy, a) < 0.6 for a in avoid)}
        return cells or None


class CoNavGPT(_MapPromptArm):
    """Yu et al. 2026 (baseline of MCoCoNav, DM3-Nav, HM3D-M3): a central VLM sees the merged map with the robots and
    numbered frontiers and assigns one frontier to every robot; each robot navigates to its assignment."""

    name = "conavgpt"

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        numbered = self.numbered_frontiers(mapper)
        if not numbered:
            return {}
        image = self.render(mapper, numbered, f"d{duck}")
        robots = ", ".join(f"R{d}" for d in sorted(self.positions))
        colour = getattr(self, "colour", "target")
        prompt = (f"This is a top-down map of an indoor area being explored by {self.ducks} robots ({robots}) that "
                  f"search together for a {colour} ball. White is free floor, black is an obstacle or wall, grey is "
                  f"unexplored. Red circles with numbers are frontiers (edges of the explored area). Blue dots are "
                  f"the robots, labelled R0, R1, ... Assign one frontier number to every robot so that the team finds "
                  f"the {colour} ball as fast as possible; different robots should explore different areas. "
                  f'Answer with JSON only, for example {{"R0": 2, "R1": 5}}.')
        raw = self.vlm_generate([image], prompt, max_new_tokens=60)
        assignment = parse_json_object(raw)
        chosen = assignment.get(f"R{duck}") if isinstance(assignment, dict) else None
        cells = self.pick(numbered, int(chosen) if str(chosen).isdigit() else None, field, avoid)
        with self.lock:
            self.messages += self.ducks  # the assignment is broadcast to the team
            self.log.append({"duck": duck, "assign": assignment if isinstance(assignment, dict) else raw[:80],
                             "fallback": cells is None})
        if cells is None:  # unparsable or unreachable assignment: the single-agent rule
            return None
        return cells


class MCoCoNav(_MapPromptArm):
    """Shen et al. 2025 (baseline of DM3-Nav): every robot's VLM scores the numbered frontiers from the shared map
    and its own current view with a short chain of thought; scores are fused across robots (latest score per
    frontier, max over robots) and a robot takes the best-scored frontier no teammate has claimed."""

    name = "mcoconav"
    CLAIM_RADIUS_M = 1.0
    COST_WEIGHT = 0.1

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        self.scores = {}   # frontier key (0.5 m rounded centroid) -> {duck: score}

    @staticmethod
    def key(centroid):
        return (round(centroid[0] * 2) / 2, round(centroid[1] * 2) / 2)

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        numbered = self.numbered_frontiers(mapper)
        if not numbered:
            return {}
        images = [self.render(mapper, numbered, f"d{duck}")]
        view = self.camera_image(duck, f"d{duck}")
        if view is not None:
            images.append(view)
        colour = getattr(self, "colour", "target")
        prompt = (f"You are robot R{duck} in a team searching for a {colour} ball. The first image is the team's "
                  f"top-down map: white free floor, black obstacles, grey unexplored, red numbered circles are "
                  f"frontiers, blue dots are robots. " + ("The second image is your current camera view. " if view else "")
                  + f"In one or two sentences, reason about which frontiers most likely lead to the {colour} ball or to "
                  f"unexplored rooms. Then give every frontier a score from 0 to 10 as JSON on the last line, for "
                  f'example {{"1": 7, "2": 3}}.')
        raw = self.vlm_generate(images, prompt, max_new_tokens=160)
        scored = parse_json_object(raw)
        with self.lock:
            if isinstance(scored, dict):
                for number, (centroid, _, _) in numbered.items():
                    value = scored.get(str(number), scored.get(number))
                    if isinstance(value, (int, float)):
                        self.scores.setdefault(self.key(centroid), {})[duck] = float(value)
                self.messages += 1  # this robot's scores are shared
            claims = [g for d, g in self.claims.items() if d != duck]
            fused = {k: max(v.values()) for k, v in self.scores.items()}
            self.log.append({"duck": duck, "scores": scored if isinstance(scored, dict) else raw[-80:]})
        best = None
        for centroid, size, cells in reachable_clusters(mapper, field, avoid):
            if any(distance(centroid, g) < self.CLAIM_RADIUS_M for g in claims):
                continue
            cost = min(field[c] for c in cells)
            value = fused.get(self.key(centroid), 0.0) - self.COST_WEIGHT * cost
            if best is None or value > best[0]:
                best = (value, cells)
        return best[1] if best else None


class VLFM(Coordinator):
    """Yokoyama et al. 2024 (baseline of HM3D-M3, run as independent agents on a shared map): every view is scored by
    the VLM (log-odds that the target is in or beyond the view; Qwen in place of BLIP-2's image-text matching),
    projected into a value map over the camera's field of view with VLFM's confidence weighting (cos^2 of the angle
    from the optical axis); each robot independently takes the highest-valued reachable frontier."""

    name = "vlfm"
    shares_map = True
    shares_positions = True
    RANGE_M = 4.0
    TIE_COST = 0.05   # log-odds per metre: prefers the nearer of two (almost) equally valued frontiers

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        import numpy as np
        size = self.shared_map.grid.shape
        self.value = np.zeros(size, dtype=float)
        self.confidence = np.zeros(size, dtype=float)
        self.views = 0

    def observe(self, duck, frame, colour):
        import numpy as np
        from PIL import Image

        with self.lock:
            self.views += 1
            path = self.workdir / f"vlfm-view-{self.views:05d}-d{duck}.png"
        Image.fromarray(frame.rgb).save(path)
        score = self.vlm_logodds([path], f"Is it likely that a {colour} ball is in this view or further along this "
                                         f"direction? Answer Yes or No.")
        meta = frame.metadata
        cam = np.asarray(meta["camera_position"])[:2]
        rot = np.asarray(meta["camera_rotation"]).reshape(3, 3)
        forward = -rot[:, 2]
        heading = math.atan2(forward[1], forward[0])
        half_fov = math.atan(meta.get("width", frame.rgb.shape[1]) / 2 / meta["fx"])
        m = self.shared_map
        with self.lock:
            ix, iy = (int(v) for v in m.index(cam[0], cam[1]))
            reach = int(self.RANGE_M / m.cell)
            xs = slice(max(ix - reach, 0), ix + reach + 1)
            ys = slice(max(iy - reach, 0), iy + reach + 1)
            gx, gy = np.mgrid[xs, ys]
            dx, dy = (gx - ix) * m.cell, (gy - iy) * m.cell
            rng = np.hypot(dx, dy)
            off = np.abs((np.arctan2(dy, dx) - heading + math.pi) % (2 * math.pi) - math.pi)
            inside = (rng <= self.RANGE_M) & (off <= half_fov)
            conf = np.where(inside, np.cos(off / half_fov * math.pi / 2) ** 2, 0.0)
            old_v, old_c = self.value[xs, ys], self.confidence[xs, ys]
            total = old_c + conf
            new_v = np.where(total > 0, (old_c * old_v + conf * score) / np.maximum(total, 1e-9), old_v)
            new_c = np.where(total > 0, (old_c ** 2 + conf ** 2) / np.maximum(total, 1e-9), old_c)
            self.value[xs, ys], self.confidence[xs, ys] = new_v, new_c
            self.log.append({"duck": duck, "view_score": round(score, 3)})

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        best = None
        with self.lock:
            seen = self.confidence > 0
            neutral = float(self.value[seen].mean()) if seen.any() else 0.0
            for centroid, size, cells in reachable_clusters(mapper, field, avoid):
                observed = [self.value[c] for c in cells if self.confidence[c] > 0]
                value = max(observed) if observed else neutral  # outside every view so far: the mean observed value
                cost = min(field[c] for c in cells)
                score = value - self.TIE_COST * cost
                if best is None or score > best[0]:
                    best = (score, cells)
        return best[1] if best else {}


SEMEXP_POLICY = {(2, 2): "experiments/benchmark-v1/semexp-v2/policy.pt",   # trained on 2x2 training layouts
                 (3, 3): "experiments/benchmark-v1/semexp-v3/policy.pt"}   # trained on 3x3 training layouts


class MultiSemExp(Coordinator):
    """Chaplot et al. 2020, multi-robot as in Co-NavGPT's baseline: every duck runs SemExp's learned global policy
    (semexp.py, trained on 2-D renditions of the training seeds, frozen) on the team's shared map with its own position
    and trajectory channels; the long-term goal it outputs is reached through the reachable frontier nearest to it
    (SemExp's local planner heads for the goal with unknown space treated as free; this harness explores through
    reachable frontiers). Goals are sampled from the policy, as SemExp does at test time (a greedy argmax loops on the
    same goal), from a generator seeded with the episode seed, under the coordinator lock."""

    name = "multi_semexp"
    shares_map = True
    shares_positions = True
    _net = None

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        import numpy as np
        import torch
        from .semexp import N_CELLS
        self.trajectories = {d: np.zeros((N_CELLS, N_CELLS), dtype=bool) for d in range(ducks)}
        self.generator = torch.Generator().manual_seed(int(seed))

    @classmethod
    def net(cls):
        if cls._net is None:
            from . import ROOT
            from .semexp import WORLD, load_policy
            cls._net = load_policy(ROOT / SEMEXP_POLICY[WORLD])
        return cls._net

    def publish(self, duck, position):
        super().publish(duck, position)
        from .semexp import CELL, HALF_WINDOW_M, N_CELLS
        i = int((position[0] + HALF_WINDOW_M) / CELL)
        j = int((position[1] + HALF_WINDOW_M) / CELL)
        if 0 <= i < N_CELLS and 0 <= j < N_CELLS:
            with self.lock:
                self.trajectories[duck][i, j] = True

    def observation(self, duck, position, mapper):
        import numpy as np
        from .semexp import OBS, OBS_CELL, CELL, HALF_WINDOW_M, N_CELLS, OCCUPIED, UNKNOWN

        lo = mapper.index(-HALF_WINDOW_M + CELL / 2, -HALF_WINDOW_M + CELL / 2)
        window = mapper.grid[int(lo[0]):int(lo[0]) + N_CELLS, int(lo[1]):int(lo[1]) + N_CELLS]
        here = np.zeros((N_CELLS, N_CELLS), dtype=bool)
        i, j = int((position[0] + HALF_WINDOW_M) / CELL), int((position[1] + HALF_WINDOW_M) / CELL)
        here[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3] = True
        k = round(OBS_CELL / CELL)

        def pool(a):
            return a.reshape(OBS, k, OBS, k).max(axis=(1, 3)).astype(np.float32)

        with self.lock:
            trajectory = self.trajectories[duck].copy()
        return np.stack([pool(window == OCCUPIED), pool(window != UNKNOWN), pool(here), pool(trajectory)])

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        from .semexp import goal_xy

        field = geodesic_field(mapper, position, inflate_m)
        import torch
        obs = torch.as_tensor(self.observation(duck, position, mapper)[None])
        with torch.no_grad():
            logits = self.net()(obs)[0, :-1]
        with self.lock:
            action = int(torch.multinomial(torch.softmax(logits, 0), 1, generator=self.generator))
        goal = goal_xy(action)
        clusters = reachable_clusters(mapper, field, avoid)
        with self.lock:
            self.log.append({"duck": duck, "long_term_goal": [round(goal[0], 2), round(goal[1], 2)]})
        if not clusters:
            return {}
        return min(clusters, key=lambda c: distance(c[0], goal))[2]


class CoVerNav(CostUtility):
    """CoVer-Nav (ours; experiments/PLAN-OURS-MULTI.md), MuJoCo version (experiments/benchmark-v1/multi/
    FAILURE-ANALYSIS-3x3.md section 4). On top of a shared map:

    1. Team hypothesis board: every target sighting (fully visible: `sighted`; partly visible: `suspected`) is a team
       hypothesis at the ball's estimated position, owned by the duck that saw it while that duck is still working.
    2. Cooperative recovery: when the owner's episode ends without a declaration (its approach stopped on a guard, or
       its step limit), the hypothesis is reopened and handed, as a verification task, to the active teammate nearest
       to it; that duck's explore skill walks there and looks (the single-agent suspect check), so the sighting is not
       lost with the duck that made it.
    3. Calibrated verification of partial sightings only: before a partly seen ball is handed to a teammate, the
       Qwen yes/no first-token log-odds on the view that produced it must not be confidently No (no calls on clear
       sightings).
    4. Explore allocation: Cost-Utility's information-minus-travel score with goal discounting, plus a spacing term
       that keeps a duck's next frontier away from its teammates' current positions (fewer duck-duck contacts).
    5. One approacher per hypothesis: a duck that sights a ball a teammate already owns or verifies does not approach
       it, and that ball counts as the teammate's space in the spacing term (may_approach).
    6. Shared negative evidence in frontier value (development round 5, FAILURE-ANALYSIS-3x3.md section 7): a
       frontier is worth the unseen floor it can still reveal (unknown cells within GAIN_R_M in line of sight of points
       along it),
       minus what a teammate's current goal will reveal anyway, instead of its length (MICRODUCK_COVER_GAIN=0: off).
    7. No early stop: a duck with no reachable frontier keeps searching while the team map still has frontiers (a
       teammate in a doorway blocks planning; one duck used to end at ~150 s and leave the rest of the search to its
       teammate), up to PERSIST_MAX times per episode (keep_searching). Off by default since round 6
       (MICRODUCK_COVER_PERSIST=1: on).
    """

    name = "cover_nav"
    asks_verification = True
    SAME_M = 0.5            # sightings closer than this are one hypothesis
    SPACING_M = 1.2         # a frontier this close to a teammate is penalised ...
    SPACING_WEIGHT = float(__import__("os").environ.get("MICRODUCK_COVER_SPACING", "1.0"))  # ... by up to this many
    # metres of frontier (development ablation: 0 = Cost-Utility exploration + the hypothesis board and recovery)
    REJECT_LOGODDS = -4.0   # partial sighting dropped when log P(Yes) - log P(No) is below this (P(Yes) < 0.018)
    YIELD = __import__("os").environ.get("MICRODUCK_COVER_YIELD", "1") != "0"   # one approacher per hypothesis
    GAIN = __import__("os").environ.get("MICRODUCK_COVER_GAIN", "1") != "0"     # negative-evidence frontier value
    GAIN_R_M = 1.8          # half a room: the unseen floor a frontier can reveal is counted within this radius
    # no early stop (B2): off by default since development round 6 (it never freed a stuck duck in round 5);
    # MICRODUCK_COVER_PERSIST=1 switches it back on
    PERSIST = __import__("os").environ.get("MICRODUCK_COVER_PERSIST", "0") != "0"
    PERSIST_MAX = 3

    def __init__(self, ducks, seed=0, **kwargs):
        super().__init__(ducks, seed, **kwargs)
        self.board = []          # hypotheses: {id, xy, kind, owner, status, by, assigned_to, logodds}
        self.active = set(range(ducks))
        self.frames = {}
        self.stats = {"hypotheses": 0, "reopened": 0, "assigned": 0, "rejected": 0, "yielded": 0, "persisted": 0}
        self.persisted = {}

    def observe(self, duck, frame, colour):
        with self.lock:
            self.frames[duck] = frame

    def _hypothesis(self, duck, xy, kind):
        for h in self.board:
            if distance(h["xy"], xy) < self.SAME_M:
                h["by"].add(duck)
                if kind == "seen":
                    h["kind"] = "seen"
                if h["status"] == "open":            # seen again by an active duck: it is that duck's again
                    h.update(status="owned", owner=duck)
                return h
        h = {"id": len(self.board), "xy": (float(xy[0]), float(xy[1])), "kind": kind, "owner": duck, "status": "owned",
             "by": {duck}, "assigned_to": None, "logodds": None, "frame": self.frames.get(duck)}
        self.board.append(h)
        self.stats["hypotheses"] += 1
        self.log.append({"duck": duck, "hypothesis": h["id"], "kind": kind, "xy": [round(xy[0], 2), round(xy[1], 2)]})
        return h

    def sighted(self, duck, colour, seen=None):
        super().sighted(duck, colour, seen)
        with self.lock:
            for c in seen or []:
                self._hypothesis(duck, c["world_position"][:2], "seen")
                self.messages += 1

    def suspected(self, duck, xy):
        with self.lock:
            self._hypothesis(duck, xy, "partial")
            self.messages += 1

    def duck_ended(self, duck, report):
        with self.lock:
            self.active.discard(duck)
            for h in self.board:
                if h["status"] in ("owned", "assigned") and duck in (h["owner"], h["assigned_to"]):
                    h.update(status="open", owner=None, assigned_to=None)
                    self.stats["reopened"] += 1
                    self.log.append({"duck": duck, "reopened": h["id"], "error": str((report or {}).get("error"))[:80]})

    def _plausible(self, h):
        """Partial sightings handed to a teammate must not be confidently No for the VLM (one call per hypothesis)."""
        if h["kind"] == "seen" or h["frame"] is None or self.vlm is None:
            return True
        if h["logodds"] is None:
            from PIL import Image
            with self.lock:
                path = self.workdir / f"cover-hyp-{h['id']:03d}.png"
            Image.fromarray(h["frame"].rgb).save(path)
            h["logodds"] = self.vlm_logodds([path], f"Is there a {getattr(self, 'colour', 'target')} ball in this "
                                                    f"image? Answer Yes or No.")
        return h["logodds"] >= self.REJECT_LOGODDS

    def verify_target(self, duck, position):
        with self.lock:
            open_ = [h for h in self.board if h["status"] == "open"]
            if not open_ or duck not in self.active:
                return None
            others = {d: p for d, p in self.positions.items() if d in self.active and d != duck}
        for h in sorted(open_, key=lambda h: distance(h["xy"], position)):
            # the nearest active duck takes it (a teammate that is nearer gets it on its own next call)
            if any(distance(p, h["xy"]) < distance(position, h["xy"]) for p in others.values()):
                continue
            if not self._plausible(h):
                with self.lock:
                    h["status"] = "rejected"
                    self.stats["rejected"] += 1
                    self.log.append({"duck": duck, "rejected": h["id"], "logodds": round(h["logodds"], 2)})
                continue
            with self.lock:
                if h["status"] != "open":
                    continue
                h.update(status="assigned", assigned_to=duck)
                self.stats["assigned"] += 1
                self.messages += 1
                self.log.append({"duck": duck, "verify": h["id"], "xy": [round(h["xy"][0], 2), round(h["xy"][1], 2)]})
            return h["xy"]
        return None

    def _taken_by(self, duck, h):
        """The active teammate already on hypothesis h (its owner, or the duck verifying it), else None."""
        for other in (h["owner"], h["assigned_to"]):
            if other is not None and other != duck and other in self.active and h["status"] in ("owned", "assigned"):
                return other
        return None

    def may_approach(self, duck, seen):
        """One approacher per hypothesis (development round 4): a duck that sights a ball an active teammate already
        owns or is verifying keeps exploring instead of converging on it (round 3, 125025: both ducks approached one
        ball and fell). The hypothesis stays on the board, so if that teammate's episode ends without a declaration it
        is reopened and handed to this duck as before. MICRODUCK_COVER_YIELD=0 switches the rule off (ablation)."""
        if not self.YIELD or not seen:
            return True
        with self.lock:
            x, y = self.positions.get(duck, seen[0]["world_position"][:2])
            ball = min(seen, key=lambda c: distance(c["world_position"][:2], (x, y)))["world_position"][:2]
            for h in self.board:
                if distance(h["xy"], ball) < self.SAME_M:
                    other = self._taken_by(duck, h)
                    if other is not None:
                        self.stats["yielded"] += 1
                        self.log.append({"duck": duck, "yielded": h["id"], "to": other})
                        return False
        return True

    def keep_searching(self, duck, mapper):
        if not self.PERSIST:
            return False
        with self.lock:
            done = self.persisted.get(duck, 0)
            if done >= self.PERSIST_MAX or duck not in self.active or not frontier_clusters(mapper):
                return False
            self.persisted[duck] = done + 1
            self.stats["persisted"] += 1
            self.log.append({"duck": duck, "persist": done + 1})
        return True

    def frontier_targets(self, duck, position, mapper, avoid, inflate_m):
        field = geodesic_field(mapper, position, inflate_m)
        best = None
        with self.lock:
            others = [g for d, g in self.claims.items() if d != duck]
            goals = [g for d, g in self.claims.items() if d != duck and d in self.active]
            mates = [p for d, p in self.positions.items() if d != duck and d in self.active]
            if self.YIELD:   # a ball a teammate is approaching counts as that teammate's space too
                mates += [h["xy"] for h in self.board if self._taken_by(duck, h) is not None]
        covered = set().union(*(unseen_cells(mapper, g, self.GAIN_R_M) for g in goals)) if self.GAIN else set()
        for centroid, size, cells in reachable_clusters(mapper, field, avoid):
            cost = min(field[c] for c in cells)
            crowd = max((max(0.0, 1.0 - distance(centroid, p) / self.SPACING_M) for p in mates), default=0.0)
            if self.GAIN:
                # unseen floor this frontier can reveal (from up to 5 points along it) that no teammate's goal
                # reveals, in metres of frontier (area / radius: a fully unseen band behind a frontier of length L
                # gives L), so that BETA keeps Cost-Utility's information-per-travel trade-off
                points = sorted(cells.values())
                points = [points[k * (len(points) - 1) // 4] for k in range(5)] if len(points) > 5 else points
                unseen = set().union(*(unseen_cells(mapper, xy, self.GAIN_R_M) for xy in points))
                gain = len(unseen - covered) * mapper.cell ** 2 / self.GAIN_R_M
            else:
                discount = max((max(0.0, 1.0 - distance(centroid, g) / self.DISCOUNT_RADIUS_M) for g in others),
                               default=0.0)
                gain = size * (1.0 - discount)
            score = gain - self.BETA * cost - self.SPACING_WEIGHT * crowd
            if best is None or score > best[0]:
                best = (score, cells)
        return best[1] if best else {}

    def summary(self):
        out = super().summary()
        with self.lock:
            out["cover"] = dict(self.stats, board=[{k: (sorted(v) if isinstance(v, set) else v)
                                                    for k, v in h.items() if k != "frame"} for h in self.board])
        return out


ARMS = {arm.name: arm for arm in (Independent, Greedy, CostUtility, RandomSample, DM3Nav, CoNavGPT, MCoCoNav, VLFM,
                                  MultiSemExp, CoVerNav)}


def parse_json_object(raw):
    """The last {...} object in a model answer, or None."""
    import json
    import re

    for match in reversed(re.findall(r"\{[^{}]*\}", raw or "")):
        try:
            return json.loads(match)
        except ValueError:
            continue
    return None


def render_map(mapper, numbered, positions, path, px_per_cell=6):
    """Top-down image of the explored part of the map: free white, obstacles black, unknown grey, numbered frontiers
    (red), robots (blue, labelled R<i>)."""
    import numpy as np
    from PIL import Image, ImageDraw

    from .mapping import FREE, OCCUPIED

    known = np.argwhere(mapper.grid != 0)
    if len(known) == 0:
        known = np.array([mapper.index(0, 0)])
    x0, y0 = known.min(0) - 5
    x1, y1 = known.max(0) + 6
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    grid = mapper.grid[x0:x1, y0:y1]
    rgb = np.full(grid.shape + (3,), 150, dtype=np.uint8)
    rgb[grid == FREE] = 255
    rgb[grid == OCCUPIED] = 0
    # image rows = -y (north up), columns = x
    image = Image.fromarray(np.transpose(rgb, (1, 0, 2))[::-1]).resize(
        (grid.shape[0] * px_per_cell, grid.shape[1] * px_per_cell), Image.NEAREST)
    draw = ImageDraw.Draw(image)

    def to_px(x, y):
        ix, iy = mapper.index(x, y)
        return ((ix - x0 + 0.5) * px_per_cell, (grid.shape[1] - (iy - y0) - 0.5) * px_per_cell)

    for number, (centroid, _, _) in numbered.items():
        cx, cy = to_px(*centroid)
        draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(220, 30, 30))
        draw.text((cx - 4, cy - 6), str(number), fill=(255, 255, 255))
    for duck, (x, y) in positions.items():
        cx, cy = to_px(x, y)
        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(30, 80, 230))
        draw.text((cx + 9, cy - 6), f"R{duck}", fill=(30, 80, 230))
    image.save(path)


def geodesic_field(mapper, position, inflate_m):
    """Geodesic distance (m) from `position` to every cell the duck can reach on `mapper` at this clearance."""
    import heapq
    import numpy as np

    blocked = mapper.blocked(inflate_m)
    start = tuple(int(v) for v in mapper.index(position[0], position[1]))
    near = (slice(max(start[0] - 3, 0), start[0] + 4), slice(max(start[1] - 3, 0), start[1] + 4))
    blocked[near] &= mapper.grid[near] != 1  # leave through known-free cells, as plan_to_frontier does
    dist = np.full(blocked.shape, np.inf)
    dist[start] = 0.0
    queue = [(0.0, start)]
    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while queue:
        d, (i, j) = heapq.heappop(queue)
        if d > dist[i, j]:
            continue
        for di, dj, w in steps:
            a, b = i + di, j + dj
            if not (0 <= a < blocked.shape[0] and 0 <= b < blocked.shape[1]) or blocked[a, b]:
                continue
            if di and dj and (blocked[i + di, j] or blocked[i, j + dj]):
                continue
            nd = d + w * mapper.cell
            if nd < dist[a, b]:
                dist[a, b] = nd
                heapq.heappush(queue, (nd, (a, b)))
    return dist


def reachable_clusters(mapper, field, avoid, min_distance=0.4, avoid_radius=0.6):
    """Frontier clusters with their reachable cells only (finite geodesic distance, outside the avoid discs, and not
    closer than plan_to_frontier's own min_distance)."""
    out = []
    for centroid, size, cells in frontier_clusters(mapper):
        keep = {c: xy for c, xy in cells.items()
                if math.isfinite(field[c]) and field[c] >= min_distance
                and not any(distance(xy, a) < avoid_radius for a in avoid)}
        if keep:
            out.append((centroid, size, keep))
    return out


def unseen_cells(mapper, xy, radius_m):
    """Flat indices of UNKNOWN cells within radius_m of xy that a straight line from xy reaches without crossing a
    known obstacle: the unseen floor a look from there could reveal (walls already mapped hide what lies behind)."""
    import numpy as np

    from .mapping import OCCUPIED, UNKNOWN

    k = int(math.ceil(radius_m / mapper.cell))
    ci, cj = (int(v) for v in mapper.index(xy[0], xy[1]))
    i0, i1 = max(ci - k, 0), min(ci + k + 1, mapper.n)
    j0, j1 = max(cj - k, 0), min(cj + k + 1, mapper.n)
    if i0 >= i1 or j0 >= j1:
        return set()
    ii, jj = np.mgrid[i0:i1, j0:j1]
    keep = (mapper.grid[i0:i1, j0:j1] == UNKNOWN) & ((ii - ci) ** 2 + (jj - cj) ** 2 <= k * k)
    ii, jj = ii[keep], jj[keep]
    if not len(ii):
        return set()
    t = np.linspace(0.0, 1.0, 2 * k, endpoint=False)[:, None]   # half a cell apart along the longest line
    si = np.rint(ci + t * (ii - ci)[None, :]).astype(int)
    sj = np.rint(cj + t * (jj - cj)[None, :]).astype(int)
    visible = ~(mapper.grid[si, sj] == OCCUPIED).any(axis=0)
    return set((ii[visible] * mapper.n + jj[visible]).tolist())


def frontier_clusters(mapper):
    """Frontier clusters as (centroid_xy, size_m, {cell: xy}) on the map's own lattice."""
    out = []
    for cluster in mapper.frontier_cells():
        cells = {(int(c[0]), int(c[1])): mapper.center(int(c[0]), int(c[1])) for c in cluster}
        xs = [xy[0] for xy in cells.values()]
        ys = [xy[1] for xy in cells.values()]
        out.append(((sum(xs) / len(xs), sum(ys) / len(ys)), len(cells) * mapper.cell, cells))
    return out


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
