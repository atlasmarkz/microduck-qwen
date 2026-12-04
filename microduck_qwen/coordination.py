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

    def __init__(self, ducks, seed=0):
        self.ducks, self.seed = ducks, seed
        self.lock = threading.RLock()
        self.shared_map = OccupancyMap() if self.shares_map else None
        self.positions = {}
        self.claims = {}
        self.messages = 0
        self.log = []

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

    def sighted(self, duck, colour):
        with self.lock:
            self.log.append({"duck": duck, "sighted": colour})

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
            return {"arm": self.name, "messages": self.messages, "claims": len(self.log), "log": self.log[-200:]}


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

    def __init__(self, ducks, seed=0):
        super().__init__(ducks, seed)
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

    def __init__(self, ducks, seed=0):
        super().__init__(ducks, seed)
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


ARMS = {arm.name: arm for arm in (Independent, Greedy, CostUtility, RandomSample, DM3Nav)}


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
