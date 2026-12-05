"""Multi-SemExp baseline (MULTIAGENT-DESIGN.md section 3): SemExp's learned global policy, trained with PPO in a 2-D
top-down version of the benchmark's procedural worlds, then frozen and run by every duck on the team's shared map.

SemExp (Chaplot et al., NeurIPS 2020) = semantic mapping + a learned global policy that picks a long-term goal on the
top-down map every 25 local steps + a deterministic local planner. Only the global policy is learned, and it only ever
sees the top-down map, so it is trained here on a 2-D rendition of the same worlds (`vision_world.make_world`, same
target-colour rule as the team task, training seeds 124000-124999):

- map: 0.1 m grid, UNKNOWN / FREE / OCCUPIED as `mapping.OccupancyMap`; depth rays over the robot camera's 97 deg field
  of view to 4 m (the harness's mapping range);
- target seen: a target-colour ball within 3 m, inside the field of view, not occluded;
- local planner: shortest path on the known map with unknown space treated as free (as SemExp's FMM planner), 0.25 m
  per local step, heading along the motion;
- global policy input: start-centred +-7.2 m window at 0.2 m (72 x 72): obstacles, explored, own position, own
  trajectory; output: a long-term goal on a 12 x 12 grid over the window (a categorical stand-in for SemExp's Gaussian
  goal); reward: decrease of the geodesic distance to the nearest target ball + 2.5 when it is seen (SemExp's reward).

    python -X utf8 -m microduck_qwen.semexp train --out adapters/semexp-v1 --updates 600
    python -X utf8 -m microduck_qwen.semexp eval --policy adapters/semexp-v1/policy.pt --seeds 125000 --count 20
"""

import argparse
import heapq
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
CELL = 0.10
# World size from MICRODUCK_WORLD ("2x2" default, or "3x3"); the window is start-centred and must cover every room from
# any start room (2x2: up to 5.4 m, 3x3: up to 9.0 m). The policy input stays 72 x 72; 3x3 pools 0.3 m cells.
WORLD = tuple(int(v) for v in os.environ.get("MICRODUCK_WORLD", "2x2").lower().split("x"))
HALF_WINDOW_M, OBS_CELL, MAX_GLOBAL = {(2, 2): (7.2, 0.20, 20), (3, 3): (10.8, 0.30, 30)}[WORLD]
N_CELLS = round(2 * HALF_WINDOW_M / CELL)          # 144 (2x2) / 216 (3x3)
OBS = round(2 * HALF_WINDOW_M / OBS_CELL)          # 72
GOAL_GRID = 12
HFOV = math.radians(97.0)
RANGE_M = 4.0
SEE_M = 3.0
BODY_M = 0.19                                     # robot radius 0.14 m + 0.05 m margin for traversability
STEP_M = 0.25
LOCAL_STEPS = 25
SEEN_BONUS = 2.5
TRAIN_SEEDS = (124000, 125000)


def unique_target(scene, rng):
    from .team_run import unique_target as rule
    return rule(scene, rng)


def segment_distance(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    n = dx * dx + dy * dy
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / n, 0, 1) if n > 0 else 0
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


class World:
    """True geometry of one layout on a start-centred grid."""

    def __init__(self, seed):
        from .vision_world import make_world

        self.seed = seed
        self.scene = make_world(seed, WORLD, 1.0)
        rng = random.Random(seed)
        self.colour = unique_target(self.scene, rng)
        self.n = N_CELLS
        xs = -HALF_WINDOW_M + (np.arange(self.n) + 0.5) * CELL
        self.cx, self.cy = np.meshgrid(xs, xs, indexing="ij")
        clearance = np.full(self.cx.shape, np.inf)
        x0, x1, y0, y1 = self.scene["bounds"]
        outside = (self.cx < x0) | (self.cx > x1) | (self.cy < y0) | (self.cy > y1)
        for w in self.scene["walls"]:
            clearance = np.minimum(clearance, segment_distance(self.cx, self.cy, w["x1"], w["y1"], w["x2"], w["y2"]) - w["thickness"] / 2)
        for o in self.scene["obstacles"] + list(self.scene["objects"].values()):
            clearance = np.minimum(clearance, np.hypot(self.cx - o["x"], self.cy - o["y"]) - o["radius"])
        self.solid = (clearance <= 0) | outside
        self.free = (clearance >= BODY_M) & ~outside
        self.targets = [(o["x"], o["y"]) for o in self.scene["objects"].values()
                        if o.get("shape", "sphere") == "sphere" and o["color"] == self.colour]
        self.target_cells = {self.cell(x, y) for x, y in self.targets}
        self.goal_field = self._field([self.nearest_free(*self.cell(x, y)) for x, y in self.targets], self.free)

    def cell(self, x, y):
        return (min(max(int((x + HALF_WINDOW_M) / CELL), 0), self.n - 1), min(max(int((y + HALF_WINDOW_M) / CELL), 0), self.n - 1))

    def nearest_free(self, i, j):
        free = np.argwhere(self.free)
        k = int(np.hypot(free[:, 0] - i, free[:, 1] - j).argmin())
        return int(free[k, 0]), int(free[k, 1])

    def _field(self, sources, passable):
        dist = np.full(passable.shape, np.inf)
        queue = []
        for s in sources:
            dist[s] = 0.0
            queue.append((0.0, s))
        heapq.heapify(queue)
        while queue:
            d, (i, j) = heapq.heappop(queue)
            if d > dist[i, j]:
                continue
            for di, dj, w in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
                a, b = i + di, j + dj
                if 0 <= a < self.n and 0 <= b < self.n and passable[a, b] and d + w * CELL < dist[a, b]:
                    dist[a, b] = d + w * CELL
                    heapq.heappush(queue, (dist[a, b], (a, b)))
        return dist


class Agent:
    """One robot's map and pose in a World."""

    def __init__(self, world, x=0.0, y=0.0, heading=0.0, shared_map=None):
        self.world = world
        self.map = shared_map if shared_map is not None else np.zeros((world.n, world.n), dtype=np.uint8)
        self.x, self.y, self.heading = x, y, heading
        self.trajectory = np.zeros((world.n, world.n), dtype=bool)
        self.seen = False
        self.look()

    def look(self):
        """Depth rays over the field of view; returns True when a target ball is seen."""
        w = self.world
        angles = self.heading + np.linspace(-HFOV / 2, HFOV / 2, 65)
        ranges = np.arange(CELL / 2, RANGE_M, CELL / 2)
        for a in angles:
            ca, sa = math.cos(a), math.sin(a)
            for r in ranges:
                i, j = w.cell(self.x + r * ca, self.y + r * sa)
                if w.solid[i, j]:
                    self.map[i, j] = OCCUPIED
                    if (i, j) in w.target_cells and r <= SEE_M:
                        self.seen = True
                    break
                if self.map[i, j] != OCCUPIED:
                    self.map[i, j] = FREE
        self.trajectory[w.cell(self.x, self.y)] = True
        for tx, ty in w.targets:  # a ball's centre cell may be inside the solid margin: check line of sight directly
            dist = math.hypot(tx - self.x, ty - self.y)
            off = abs((math.atan2(ty - self.y, tx - self.x) - self.heading + math.pi) % (2 * math.pi) - math.pi)
            if dist <= SEE_M and off <= HFOV / 2 and self._clear(tx, ty):
                self.seen = True
        return self.seen

    def _clear(self, tx, ty):
        w = self.world
        steps = max(2, int(math.hypot(tx - self.x, ty - self.y) / (CELL / 2)))
        for k in range(1, steps - 2):
            x = self.x + (tx - self.x) * k / steps
            y = self.y + (ty - self.y) * k / steps
            if w.solid[w.cell(x, y)] and w.cell(x, y) not in w.target_cells:
                return False
        return True

    def walk_towards(self, gx, gy, steps=LOCAL_STEPS):
        """SemExp's local planner: shortest path on the known map with unknown treated as free; 0.25 m per step."""
        w = self.world
        passable = (self.map != OCCUPIED) & w.free   # a real collision always stops motion (true free space)
        start = w.cell(self.x, self.y)
        goal = w.cell(gx, gy)
        if not passable[goal]:
            free = np.argwhere(passable)
            k = int(np.hypot(free[:, 0] - goal[0], free[:, 1] - goal[1]).argmin())
            goal = (int(free[k, 0]), int(free[k, 1]))
        field = w._field([goal], passable | (np.arange(w.n)[:, None] == start[0]) & (np.arange(w.n)[None, :] == start[1]))
        for _ in range(steps):
            i, j = w.cell(self.x, self.y)
            if not math.isfinite(field[i, j]) or field[i, j] < STEP_M / 2:
                break
            best, here = None, field[i, j]
            for a in range(-3, 4):
                for b in range(-3, 4):
                    p, q = i + a, j + b
                    if 0 <= p < w.n and 0 <= q < w.n and math.isfinite(field[p, q]):
                        gain = here - field[p, q] - 0.0 * math.hypot(a, b)
                        if math.hypot(a, b) * CELL <= STEP_M + 1e-6 and (best is None or gain > best[0]):
                            best = (gain, p, q)
            if best is None or best[0] <= 0:
                break
            _, p, q = best
            nx, ny = -HALF_WINDOW_M + (p + 0.5) * CELL, -HALF_WINDOW_M + (q + 0.5) * CELL
            self.heading = math.atan2(ny - self.y, nx - self.x)
            self.x, self.y = nx, ny
            if self.look():
                break


def observation(agent, others=()):
    """4 x 72 x 72 start-centred window: obstacles, explored, own position, own trajectory (max-pooled 2 x 2)."""
    m = agent.map
    k = round(OBS_CELL / CELL)
    def pool(a):
        return a.reshape(OBS, k, OBS, k).max(axis=(1, 3)).astype(np.float32)
    position = np.zeros_like(agent.trajectory)
    i, j = agent.world.cell(agent.x, agent.y)
    position[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3] = True
    return np.stack([pool(m == OCCUPIED), pool(m != UNKNOWN), pool(position), pool(agent.trajectory)])


def goal_xy(action):
    gi, gj = divmod(int(action), GOAL_GRID)
    span = 2 * HALF_WINDOW_M / GOAL_GRID
    return (-HALF_WINDOW_M + (gi + 0.5) * span, -HALF_WINDOW_M + (gj + 0.5) * span)


class Episode:
    def __init__(self, seed):
        self.world = World(seed)
        self.agent = Agent(self.world)
        self.steps = 0
        i, j = self.world.cell(0, 0)
        self.distance = self.world.goal_field[self.world.nearest_free(i, j)]

    def step(self, action):
        self.agent.walk_towards(*goal_xy(action))
        self.steps += 1
        i, j = self.world.cell(self.agent.x, self.agent.y)
        d = self.world.goal_field[i, j] if math.isfinite(self.world.goal_field[i, j]) else self.distance
        reward = (self.distance - d) + (SEEN_BONUS if self.agent.seen else 0.0)
        self.distance = d
        done = self.agent.seen or self.steps >= MAX_GLOBAL
        return observation(self.agent), reward, done


def policy_network():
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(4, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 32, 3, stride=1, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(32 * 9 * 9, 256), nn.ReLU(), nn.Linear(256, GOAL_GRID * GOAL_GRID + 1))


def act(net, obs, device, greedy=False):
    import torch

    with torch.no_grad():
        out = net(torch.as_tensor(obs[None], device=device))
        logits, value = out[0, :-1], out[0, -1]
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax() if greedy else dist.sample()
        return int(action), float(dist.log_prob(action)), float(value)


REWARD_SCALE = 0.2   # metres of geodesic progress -> reward units (keeps returns near 1 for the value head)


def _worker(conn, seed):
    """One environment process: receives an action (or None to reset), sends (obs, reward, done, info)."""
    rng = random.Random(seed)

    def new_episode():
        while True:
            s = rng.randrange(*TRAIN_SEEDS)
            try:
                if World(s).colour is not None:
                    return Episode(s)
            except ValueError:
                continue

    episode = new_episode()
    conn.send((observation(episode.agent), 0.0, False, None))
    while True:
        action = conn.recv()
        if action == "close":
            return
        obs, reward, done = episode.step(action)
        info = None
        if done:
            info = {"seen": episode.agent.seen, "steps": episode.steps}
            episode = new_episode()
            obs = observation(episode.agent)
        conn.send((obs, reward * REWARD_SCALE, done, info))


def greedy_eval(net, device, seeds=125000, count=20):
    """Development-set check during training (dev layouts only): mean global steps to the first sighting."""
    import torch

    net.eval()
    steps, seen, seed, done = [], 0, seeds, 0
    while done < count:
        if World(seed).colour is None:
            seed += 1
            continue
        e = Episode(seed)
        obs = observation(e.agent)
        while True:
            obs, _, finished = e.step(act(net, obs, device, greedy=True)[0])
            if finished:
                break
        seen += e.agent.seen
        steps.append(e.steps if e.agent.seen else MAX_GLOBAL)
        done += 1
        seed += 1
    net.train()
    return {"dev_seen_rate": seen / count, "dev_mean_global_steps": round(sum(steps) / len(steps), 2)}


def train(out, updates=1500, envs=32, horizon=8, seed=0, lr=2.5e-4, eval_every=100):
    """PPO (clip 0.2, GAE 0.95, gamma 0.99, 4 epochs) over global steps, `envs` environment processes on layouts drawn
    from the training seeds; every `eval_every` updates a greedy check on dev layouts keeps the best checkpoint."""
    import multiprocessing as mp
    import torch

    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = policy_network().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for k in range(envs):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_worker, args=(child, seed * 1000 + k), daemon=True)
        proc.start()
        pipes.append(parent)
        procs.append(proc)
    obs = [p.recv()[0] for p in pipes]
    log, finished, started, best = [], [], time.time(), None
    try:
        for update in range(updates):
            traj = []  # per step: (obs batch, actions, logp, values, rewards, dones)
            for _ in range(horizon):
                with torch.no_grad():
                    out_ = net(torch.as_tensor(np.stack(obs), device=device))
                    dist = torch.distributions.Categorical(logits=out_[:, :-1])
                    actions = dist.sample()
                    logp, values = dist.log_prob(actions), out_[:, -1]
                for p, a in zip(pipes, actions.tolist()):
                    p.send(a)
                results = [p.recv() for p in pipes]
                traj.append((np.stack(obs), actions.cpu(), logp.cpu(), values.cpu(),
                             torch.tensor([r[1] for r in results]), torch.tensor([float(r[2]) for r in results])))
                finished += [r[3] for r in results if r[3] is not None]
                obs = [r[0] for r in results]
            with torch.no_grad():
                last = net(torch.as_tensor(np.stack(obs), device=device))[:, -1].cpu()
            adv = torch.zeros(horizon, envs)
            gae, next_v = torch.zeros(envs), last
            for t in reversed(range(horizon)):
                _, _, _, v, r, d = traj[t]
                delta = r + 0.99 * next_v * (1 - d) - v
                gae = delta + 0.99 * 0.95 * (1 - d) * gae
                adv[t], next_v = gae, v
            ret = adv + torch.stack([t[3] for t in traj])
            o = torch.as_tensor(np.concatenate([t[0] for t in traj]), device=device)
            a = torch.cat([t[1] for t in traj]).to(device)
            old = torch.cat([t[2] for t in traj]).to(device)
            adv_f = adv.reshape(-1).to(device)
            adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
            ret_f = ret.reshape(-1).to(device)
            for _ in range(4):
                for idx in torch.randperm(len(a), device=device).split(64):
                    out_ = net(o[idx])
                    dist = torch.distributions.Categorical(logits=out_[:, :-1])
                    ratio = torch.exp(dist.log_prob(a[idx]) - old[idx])
                    loss = (-torch.min(ratio * adv_f[idx], ratio.clamp(0.8, 1.2) * adv_f[idx]).mean()
                            + 0.5 * (out_[:, -1] - ret_f[idx]).pow(2).mean() - 0.01 * dist.entropy().mean())
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            if (update + 1) % 20 == 0:
                recent = finished[-200:]
                entry = {"update": update + 1, "episodes": len(finished),
                         "seen_rate": round(sum(f["seen"] for f in recent) / max(len(recent), 1), 3),
                         "mean_global_steps": round(sum(f["steps"] for f in recent) / max(len(recent), 1), 2),
                         "minutes": round((time.time() - started) / 60, 1)}
                if (update + 1) % eval_every == 0:
                    entry.update(greedy_eval(net, device))
                    torch.save(net.state_dict(), out / f"policy-u{update + 1}.pt")
                    score = (entry["dev_seen_rate"], -entry["dev_mean_global_steps"])
                    if best is None or score > best[0]:
                        best = (score, update + 1)
                        torch.save(net.state_dict(), out / "policy.pt")
                log.append(entry)
                print(json.dumps(entry), flush=True)
                (out / "training_log.json").write_text(json.dumps(log, indent=2))
    finally:
        for p in pipes:
            try:
                p.send("close")
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=5)
    (out / "README.md").write_text(
        "SemExp-style global policy for the Multi-SemExp baseline (microduck_qwen/semexp.py), PPO on 2-D renditions of "
        f"training seeds {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[1] - 1}; {updates} updates x {envs} envs x {horizon} global steps. "
        f"policy.pt = best greedy dev check (update {best[1] if best else None}); training_log.json has the curve.\n")
    return net


def load_policy(path):
    import torch

    net = policy_network()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def evaluate(policy_path, seeds, count, greedy=True, baseline=None):
    """2-D sanity check only (benchmark numbers come from MuJoCo): success within MAX_GLOBAL global steps and the
    mean number of global steps to the first sighting (failures count as MAX_GLOBAL)."""
    net = load_policy(policy_path) if policy_path else None
    seen, done, seed, steps = 0, 0, seeds, []
    rng = random.Random(0)
    while done < count:
        if World(seed).colour is None:
            seed += 1
            continue
        e = Episode(seed)
        obs = observation(e.agent)
        while True:
            a = act(net, obs, "cpu", greedy)[0] if net is not None else rng.randrange(GOAL_GRID * GOAL_GRID)
            obs, _, finished = e.step(a)
            if finished:
                break
        seen += e.agent.seen
        steps.append(e.steps if e.agent.seen else MAX_GLOBAL)
        done += 1
        seed += 1
    return {"seen_rate": seen / count, "mean_global_steps": round(sum(steps) / len(steps), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--updates", type=int, default=1500)
    t.add_argument("--envs", type=int, default=32)
    e = sub.add_parser("eval")
    e.add_argument("--policy", type=Path)
    e.add_argument("--seeds", type=int, default=125000)
    e.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.command == "train":
        train(args.out, args.updates, args.envs)
    else:
        print(json.dumps({"policy": str(args.policy) if args.policy else "random goals",
                          **evaluate(args.policy, args.seeds, args.count)}))


if __name__ == "__main__":
    main()
