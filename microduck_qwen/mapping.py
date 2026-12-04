"""Incremental 2D occupancy map built from RGB-D frames and the robot's own pose.

Perception only: free space is carved along depth rays and obstacles are marked where a
ray hits something above the floor. Pose and camera extrinsics are still the simulator's
(explicitly oracle localization); the scene's ground-truth obstacle list is never read.
Unknown space is never treated as free.
"""

import math

import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
CELL = 0.10
FLOOR_HEIGHT = 0.03   # a hit below this is floor: free space, not an obstacle
MAX_HEIGHT = 0.80     # hits above this are ignored (ceiling-like returns)
# Matches the planner used by navigation.execute on the perceived map: robot radius 0.14,
# path margin 0.12 and the 5 cm cell radius, so waypoints are never inside its blocked zone.
INFLATE_M = 0.32
# A ball is a small obstacle (radius 0.07); the navigator keeps only a 3.5 cm margin around balls but
# 20 cm around walls, so cells that belong to a perceived ball get that much less inflation.
BALL_MARK_M = 0.12
BALL_RELIEF_M = 0.05
# Cell radius 0.05 + robot radius 0.14 + this margin is the least the navigator may plan with: its guard stops
# at 1.5 cm clearance, so a path planned closer than ~5 cm trips it on ordinary tracking wobble.
MIN_PAD_M = 0.05
# Multi-duck arms that share positions: a robot centre may not plan within this of a teammate's centre (two 0.14 m
# bodies + 0.05 m). Route planning only; the navigator's safety guard keeps checking static obstacles alone.
PEER_BLOCK_M = 0.33
ROBOT_FILTER_M = 0.20  # occupied cells this close to a known robot centre are its body, not an obstacle
MIN_REACH_M = 0.05 + 0.14 + MIN_PAD_M


class OccupancyMap:
    def __init__(self, size_m=30.0, cell=CELL):
        self.cell = cell
        self.n = int(round(size_m / cell))
        self.origin = -size_m / 2
        self.grid = np.zeros((self.n, self.n), dtype=np.uint8)
        self.soft = np.zeros((self.n, self.n), dtype=bool)   # occupied cells that belong to a perceived ball
        self.balls_relieved = True   # False once a route squeezed between balls was stopped by the clearance guard

    def harden_balls(self):
        """Treat balls like walls from now on: the relief that lets a route pass close to a ball was refused by the guard."""
        self.balls_relieved = False
        self.soft[:] = False

    def index(self, x, y):
        return (np.floor((np.asarray(x) - self.origin) / self.cell).astype(int),
                np.floor((np.asarray(y) - self.origin) / self.cell).astype(int))

    def center(self, ix, iy):
        return (self.origin + (ix + 0.5) * self.cell, self.origin + (iy + 0.5) * self.cell)

    def _inside(self, ix, iy):
        return (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)

    def _carve(self, camera, ends, stop_short=0.0, max_range=4.0):
        """Mark UNKNOWN cells FREE along the segments camera -> ends (never overwrites obstacles)."""
        if not len(ends):
            return
        steps = int(max_range / (self.cell / 2)) + 1
        along = np.linspace(0.0, 1.0, steps, endpoint=False)[None, :, None]
        vectors = ends - camera
        length = np.hypot(vectors[:, 0], vectors[:, 1])
        scale = np.where(length > 0, np.maximum(length - stop_short, 0) / np.maximum(length, 1e-9), 0.0)
        samples = (camera + vectors[:, None, :] * scale[:, None, None] * along).reshape(-1, 2)
        ix, iy = self.index(samples[:, 0], samples[:, 1])
        ok = self._inside(ix, iy)
        ix, iy = ix[ok], iy[ok]
        unknown = self.grid[ix, iy] == UNKNOWN
        self.grid[ix[unknown], iy[unknown]] = FREE

    def update_from_points(self, camera_xy, points, max_range=4.0, open_ends=None):
        """points: (N, 3) world hit points (NaN rows are ignored). open_ends: (M, 2) points where
        rays travelled to max_range without a return; they only carve free space.
        """
        points = np.asarray(points, dtype=float)
        camera = np.asarray(camera_xy, dtype=float)
        hit = np.isfinite(points).all(axis=1)
        self._carve(camera, points[hit, :2], stop_short=self.cell / 2, max_range=max_range)
        if open_ends is not None:
            self._carve(camera, np.asarray(open_ends, dtype=float), max_range=max_range)
        # Floor hits are free at the hit cell; obstacle hits are occupied (sticky).
        z = points[:, 2]
        floor = hit & (z < FLOOR_HEIGHT)
        solid = hit & (z >= FLOOR_HEIGHT) & (z <= MAX_HEIGHT)
        if floor.any():
            fx, fy = self.index(points[floor, 0], points[floor, 1])
            ok = self._inside(fx, fy)
            fx, fy = fx[ok], fy[ok]
            unknown = self.grid[fx, fy] == UNKNOWN
            self.grid[fx[unknown], fy[unknown]] = FREE
        if solid.any():
            # Nudge the mark a quarter cell past the surface so it lands in the obstacle's cell.
            direction = points[solid, :2] - camera
            norm = np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-9)[:, None]
            marks = points[solid, :2] + direction / norm * (self.cell / 4)
            ox, oy = self.index(marks[:, 0], marks[:, 1])
            ok = self._inside(ox, oy)
            self.grid[ox[ok], oy[ok]] = OCCUPIED

    def update_from_frame(self, frame, max_range=4.0, column_stride=6, row_stride=12):
        """Unproject a sparse grid of depth pixels exactly like vision.unproject, vectorised."""
        meta = frame.metadata
        height, width = frame.depth.shape
        rows = np.arange(row_stride // 2, height, row_stride)
        cols = np.arange(column_stride // 2, width, column_stride)
        v, u = np.meshgrid(rows, cols, indexing="ij")
        z = frame.depth[v, u].astype(float)
        valid = np.isfinite(z) & (z > 0.05)
        near = valid & (z <= max_range)
        rotation = np.asarray(meta["camera_rotation"])
        origin = np.asarray(meta["camera_position"])

        def to_world(depth):
            camera = np.stack([((u + 0.5) - meta["cx"]) / meta["fx"] * depth,
                               -((v + 0.5) - meta["cy"]) / meta["fy"] * depth, -depth], axis=-1)
            return origin + camera @ rotation.T

        world = to_world(np.where(near, z, 1.0))
        world[~near] = np.nan
        # Rays with no return are NOT carved as free: the camera sits above the 0.4 m walls, so such a ray
        # passes over a wall (or the world's edge) and says nothing about the ground beneath it. Carving
        # them leaked "free" space through walls and created unreachable frontiers outside the world.
        # Free space comes from hits only: a ray to a floor or obstacle point is clear up to that point.
        self.update_from_points(origin[:2], world.reshape(-1, 3), max_range, None)

    def mark_balls(self, centers):
        """Flag occupied cells within BALL_MARK_M of a perceived ball centre as ball cells (less inflation)."""
        if not self.balls_relieved:
            return
        reach = int(math.ceil(BALL_MARK_M / self.cell))
        for x, y in centers:
            ix, iy = (int(v) for v in self.index(x, y))
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    a, b = ix + dx, iy + dy
                    if self._inside(a, b) and self.grid[a, b] == OCCUPIED and math.hypot(dx, dy) * self.cell <= BALL_MARK_M:
                        self.soft[a, b] = True

    def blocked(self, inflate_m=INFLATE_M):
        """Cells the robot centre may not enter: occupied (inflated) or never observed."""
        import cv2

        reach = int(math.ceil(inflate_m / self.cell))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        occupied = self.grid == OCCUPIED
        grown = cv2.dilate((occupied & ~self.soft).astype(np.uint8), kernel) > 0
        if self.soft.any():
            soft_reach = int(math.ceil(max(min(MIN_REACH_M, inflate_m), inflate_m - BALL_RELIEF_M) / self.cell))
            soft_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * soft_reach + 1, 2 * soft_reach + 1))
            grown |= cv2.dilate((occupied & self.soft).astype(np.uint8), soft_kernel) > 0
        # Teammates' shared positions (multi-duck arms only) steer the route, not the static-obstacle safety margin:
        # a robot centre may not come within body + body + margin of a teammate's centre.
        for px, py in getattr(self, "peer_points", ()):
            ix, iy = self.index(px, py)
            reach = int(math.ceil(PEER_BLOCK_M / self.cell))
            xs = slice(max(int(ix) - reach, 0), int(ix) + reach + 1)
            ys = slice(max(int(iy) - reach, 0), int(iy) + reach + 1)
            gx, gy = np.mgrid[xs, ys]
            grown[xs, ys] |= np.hypot(gx - ix, gy - iy) * self.cell <= PEER_BLOCK_M
        return grown | (self.grid == UNKNOWN)

    def frontier_cells(self, min_cluster=3):
        """Free cells touching unknown space, in clusters of at least `min_cluster` cells."""
        import cv2

        free, unknown = self.grid == FREE, self.grid == UNKNOWN
        touching = np.zeros_like(unknown)
        touching[1:, :] |= unknown[:-1, :]
        touching[:-1, :] |= unknown[1:, :]
        touching[:, 1:] |= unknown[:, :-1]
        touching[:, :-1] |= unknown[:, 1:]
        mask = (free & touching).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.T.copy(), connectivity=8)
        keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_cluster]
        return [np.argwhere(labels.T == i) for i in keep]

    def vantage_targets(self, position, inflate_m=INFLATE_M, min_gap_m=0.4):
        """The reachable cell closest to the nearest frontier cluster, as a one-entry target dict, or None.

        When every frontier is unreachable, the body can still stand as close as the map allows and look
        again: a doorway or gap behind clutter is often unknown only because it was occluded from where the
        body has been (cf. SEER, which keeps a detected door "to be confirmed" until the robot has been
        there; and the mode-switching / recovery-mode frontier searches that leave a deadlock by
        re-observing instead of giving up).
        """
        import cv2

        blocked = self.blocked(inflate_m)
        start = tuple(int(v) for v in self.index(position[0], position[1]))
        if not self._inside(*start):
            return None
        near = (slice(max(start[0] - 3, 0), start[0] + 4), slice(max(start[1] - 3, 0), start[1] + 4))
        blocked[near] &= self.grid[near] != FREE
        if blocked[start]:
            return None
        _, labels = cv2.connectedComponents((~blocked).astype(np.uint8).T.copy(), connectivity=8)
        reach = labels.T == labels.T[start]
        # Distance (in cells) from every cell to the nearest reachable one; the frontier cell with the
        # smallest value is the one the body can get closest to.
        gap = cv2.distanceTransform((~reach).astype(np.uint8), cv2.DIST_L2, 3)
        best = None
        for cluster in self.frontier_cells():
            d = gap[cluster[:, 0], cluster[:, 1]]
            k = int(d.argmin())
            if best is None or d[k] < best[0]:
                best = (float(d[k]), cluster[k])
        if best is None or best[0] * self.cell < min_gap_m:
            return None  # a frontier that close is reachable already; the failure is not about the vantage point
        reachable = np.argwhere(reach)
        nearest = reachable[int(np.hypot(reachable[:, 0] - best[1][0], reachable[:, 1] - best[1][1]).argmin())]
        cell = (int(nearest[0]), int(nearest[1]))
        return {cell: self.center(*cell)}

    def plan_to_frontier(self, position, avoid=(), min_distance=0.4, avoid_radius=0.6, inflate_m=INFLATE_M,
                         targets_override=None):
        """Waypoints (world x, y) to the cheapest reachable frontier, or None.

        Dijkstra over known-free, uninflated-blocked cells; `avoid` lists world points whose
        neighbourhood is excluded so a frontier that failed once is not retried forever.
        `targets_override` ({cell: (x, y)}) replaces the frontier cells as the goal set.
        """
        import heapq

        blocked = self.blocked(inflate_m)
        start = tuple(int(v) for v in self.index(position[0], position[1]))
        if not self._inside(*start):
            return None
        # The robot may already stand inside a wall's inflation: let it leave through known-free cells.
        near = (slice(max(start[0] - 3, 0), start[0] + 4), slice(max(start[1] - 3, 0), start[1] + 4))
        blocked[near] &= self.grid[near] != FREE
        targets = {}
        for cluster in ([] if targets_override is not None else self.frontier_cells()):
            for cell in cluster:
                x, y = self.center(cell[0], cell[1])
                if any(math.hypot(x - ax, y - ay) < avoid_radius for ax, ay in avoid):
                    continue
                targets[(int(cell[0]), int(cell[1]))] = (x, y)
        if targets_override is not None:
            targets = dict(targets_override)
        if not targets:
            return None
        cost, parent, queue = {start: 0.0}, {}, [(0.0, start)]
        goal = None
        while queue:
            current_cost, current = heapq.heappop(queue)
            if current_cost > cost.get(current, math.inf):
                continue
            x, y = self.center(*current)
            if current in targets and math.hypot(x - position[0], y - position[1]) >= min_distance:
                goal = current
                break
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if not (dx or dy):
                        continue
                    other = (current[0] + dx, current[1] + dy)
                    if not self._inside(*other) or blocked[other]:
                        continue
                    if dx and dy and (blocked[current[0] + dx, current[1]] or blocked[current[0], current[1] + dy]):
                        continue
                    new = current_cost + math.hypot(dx, dy) * self.cell
                    if new < cost.get(other, math.inf):
                        cost[other], parent[other] = new, current
                        heapq.heappush(queue, (new, other))
        if goal is None:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(parent[cells[-1]])
        cells.reverse()
        points = [self.center(*c) for c in cells]
        # Waypoints every ~0.5 m, always ending on the frontier cell itself.
        spaced = [points[i] for i in range(5, len(points), 5)]
        if not spaced or spaced[-1] != points[-1]:
            spaced.append(points[-1])
        return spaced

    def as_scene(self, inflate_m=INFLATE_M, min_pad=MIN_PAD_M):
        """A planning scene made only of perceived obstacles, for navigation.execute().

        `inflate_m` is the same clearance the frontier planner used, so a route it found is not
        then rejected as unreachable by the navigator's own (otherwise fixed) padding.
        """
        pad = max(min_pad, inflate_m - 0.05 - 0.14)  # cell radius and robot radius are already counted
        cells = np.argwhere(self.grid == OCCUPIED)
        obstacles = []
        for index, (ix, iy) in enumerate(cells):
            x, y = self.center(ix, iy)
            soft = self.soft[ix, iy]
            obstacles.append({"name": f"cell_{index}", "x": float(x), "y": float(y), "radius": self.cell / 2,
                              "path_margin": max(min_pad, pad - BALL_RELIEF_M) if soft else pad})
        half = self.n * self.cell / 2
        return {"bounds": [-half, half, -half, half], "objects": {}, "obstacles": obstacles,
                "walls": [], "grid": self.cell}

    def clear_robots(self, points, radius_m=ROBOT_FILTER_M):
        """Multi-duck arms that share positions: occupied cells within `radius_m` of a known robot centre are that
        robot's body seen by a teammate's depth camera, not an obstacle; mark them free."""
        for px, py in points:
            ix, iy = self.index(px, py)
            reach = int(math.ceil(radius_m / self.cell))
            xs = slice(max(int(ix) - reach, 0), int(ix) + reach + 1)
            ys = slice(max(int(iy) - reach, 0), int(iy) + reach + 1)
            gx, gy = np.mgrid[xs, ys]
            disc = (np.hypot(gx - ix, gy - iy) * self.cell <= radius_m) & (self.grid[xs, ys] == OCCUPIED)
            self.grid[xs, ys][disc] = FREE
            self.soft[xs, ys][disc] = False

    def explored_cells(self):
        return int((self.grid != UNKNOWN).sum())
