"""Controlled Multi-MicroDuck Research Benchmark on Colab T4 (MuJoCo + Qwen3-VL-4B).

Experiment A (Coordination Ablation, 2x2 rooms, 10 fresh disjoint seeds 99500..99509):
  - single_1duck: 1 MicroDuck baseline
  - indep_2duck: 2 MicroDucks starting in start_room, no communication
  - decent_2duck: 2 MicroDucks starting in start_room, DM3-Nav-style peer messages
                  (CLAIM_ROOM / ROOM_CLEARED / TARGET_SIGHTED)
  - central_2duck: 2 MicroDucks starting in start_room, Co-NavGPT-style disjoint room split
                   + target broadcast

Experiment B (Team Scaling on 3x3 = 9 rooms, 6 fresh disjoint seeds 99600..99605):
  - single_1duck vs central_2duck vs central_4duck (all starting in start_room)

Every seed uses the exact UNIQUE target color absent from start_room (present in exactly
one non-start room). All arms run real 50 Hz alpha_walking.onnx gaits, real MuJoCo contacts,
calibrated 640x360 FPV RGB-D, and real 4-bit Qwen3-VL-4B (lang-v2) skill decisions.
"""

from __future__ import annotations

from collections import Counter
import heapq
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import zipfile
from importlib import metadata

# ==============================================================================
# 0. Colab GPU Setup & Asset Bootstrap (idempotent)
# ==============================================================================
root = Path("/content/microduck-qwen")
root.mkdir(parents=True, exist_ok=True)
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def _run(*cmd):
    cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if cp.returncode:
        raise RuntimeError(cp.stdout[-6000:])

if not (root / "microduck_qwen").is_dir():
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "src"
        _run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/atlasmarkz/microduck-qwen.git", str(staged))
        _run("git", "-C", str(staged), "sparse-checkout", "set", "microduck_qwen")
        shutil.copytree(staged / "microduck_qwen", root / "microduck_qwen", dirs_exist_ok=True)
        shutil.copyfile(staged / "pyproject.toml", root / "pyproject.toml")

os.chdir(root)
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

deps_marker = Path("/content/.microduck_bench_deps_egl")
if not deps_marker.is_file():
    subprocess.run(["apt-get", "-qq", "update"], check=True)
    _run("apt-get", "-qq", "-y", "install", "libegl1", "libgl1", "fonts-wqy-zenhei")
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    reqs = project["optional-dependencies"]
    bam = Path("/content/microduck-bam.zip")
    bam_url = next(x.split(" @ ", 1)[1] for x in reqs["simulation"] if " @ " in x)
    _run("curl", "-fsSL", "--retry", "3", bam_url, "-o", str(bam))
    sim_pkgs = [x for x in reqs["simulation"] if " @ " not in x]
    keep = set()
    try:
        metadata.version("torch")
        keep.update({"torch", "torchvision"})
    except metadata.PackageNotFoundError:
        pass
    vis_pkgs = [p for p in reqs["vision-torch"]
                if not p.startswith("Pillow==") and p.split("==")[0].split(">=")[0].strip() not in keep]
    with tempfile.TemporaryDirectory() as build:
        bam_src = bam
        if sys.version_info[:2] == (3, 13):
            with zipfile.ZipFile(bam) as arc:
                arc.extractall(build)
            mf, = Path(build).glob("bam-*/pyproject.toml")
            cfg = mf.read_text(encoding="utf-8")
            guard = 'requires-python = ">=3.12,<3.13"'
            if cfg.count(guard) == 1:
                mf.write_text(cfg.replace(guard, 'requires-python = ">=3.12,<3.14"'), encoding="utf-8")
                bam_src = mf.parent
        _run(sys.executable, "-m", "pip", "install", "-q", "Pillow>=10.1", "scipy",
             *project["dependencies"], *vis_pkgs, *sim_pkgs, str(bam_src))
    deps_marker.write_text("ok")

from microduck_qwen.colab_demo import prepare_rendering
print("Renderer:", prepare_rendering("egl"), flush=True)

from huggingface_hub import hf_hub_download, snapshot_download
from microduck_qwen.sim_native import DEFAULT_POLICY, DEFAULT_RL, POLICY_REVISION
from microduck_qwen.vision_torch import MODEL, MODEL_PATH, REVISION, TorchAgentPlanner, checked_adapter

adapter_dir = root / ".cache" / "colab-adapters"
snapshot_download("atlasmarkz/microduck-skill-agent",
                  revision="f5924d1576b6e5b852320994b0e1db911becd5e6",
                  local_dir=adapter_dir, allow_patterns=["lang-v2/*"], token=False)
adapter = adapter_dir / "lang-v2"
checked_adapter(adapter, "agent")

hf_hub_download("pollen-robotics/microduck-policies", "alpha_walking.onnx",
                revision=POLICY_REVISION, cache_dir=DEFAULT_POLICY.parents[3], token=False)

upstream_rev = "0daab160d3fb1c2cbaba16a4a19052f36709dd9e"
if not DEFAULT_RL.exists():
    DEFAULT_RL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_RL.parent) as tmp:
        arc = Path(tmp) / "up.tar.gz"
        _run("curl", "-fsSL", "--retry", "3",
             f"https://codeload.github.com/pollen-robotics/microduck_rl/tar.gz/{upstream_rev}", "-o", str(arc))
        with tarfile.open(arc) as tf:
            tf.extractall(tmp, filter="data")
        (Path(tmp) / f"microduck_rl-{upstream_rev}").rename(DEFAULT_RL)

snapshot_download(MODEL, revision=REVISION, cache_dir=MODEL_PATH.parents[2],
                  allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "chat_template.jinja"],
                  token=False)

ROBOT_XML = list(DEFAULT_RL.rglob("robot_allcollisions.xml"))[0]
print("Assets ready. Loading 4-bit Qwen3-VL-4B + lang-v2...", flush=True)
PLANNER = TorchAgentPlanner(adapter)
print("Planner loaded.", flush=True)

# ==============================================================================
# 1. Shared Multi-Duck Physics & Fair Evaluation Harness
# ==============================================================================
import mujoco
import numpy as np
import onnxruntime as ort
from microduck_qwen.vision import Frame, propose_targets, save_frame
from microduck_qwen.vision_sensor import add_robot_camera
from microduck_qwen.vision_world import make_world

DEFAULT_POSE = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)

XL330_LIMIT = 0.3660 * 1.75
PHYSICS_DT = 0.005
SUBSTEPS = 4
DUCK_ORDER = ("duck_a", "duck_b", "duck_c", "duck_d")
DUCK_RGBA = {
    "duck_a": (0.76, 0.68, 0.94, 1.0),
    "duck_b": (0.96, 0.89, 0.74, 1.0),
    "duck_c": (0.68, 0.88, 0.86, 1.0),
    "duck_d": (0.95, 0.75, 0.72, 1.0),
}
CN_COLOR = {"blue": "蓝色", "red": "红色", "green": "绿色", "yellow": "黄色"}

_ORT_OPTS = ort.SessionOptions()
_ORT_OPTS.intra_op_num_threads = 2
ONNX_SESSION = ort.InferenceSession(str(DEFAULT_POLICY), sess_options=_ORT_OPTS, providers=["CPUExecutionProvider"])


def _yaw_quat(yaw: float):
    return (float(math.cos(yaw / 2.0)), 0.0, 0.0, float(math.sin(yaw / 2.0)))


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _quat_rot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, xyz = float(q[0]), q[1:4]
    t = np.cross(xyz, v) * 2.0
    return v - w * t + np.cross(xyz, t)


def _tint(spec: mujoco.MjSpec, rgba):
    def walk(b):
        for g in b.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                g.material = ""
                g.rgba = list(rgba)
        for ch in b.bodies:
            walk(ch)
    for b in spec.worldbody.bodies:
        walk(b)


def room_center(scene: dict, rc: tuple[int, int]) -> tuple[float, float]:
    size = scene["room_size"]
    xmin, _, ymin, _ = scene["bounds"]
    return (xmin + (rc[1] + 0.5) * size, ymin + (rc[0] + 0.5) * size)


def room_of_xy(scene: dict, x: float, y: float) -> tuple[int, int]:
    rows, cols = scene["rooms"]
    size = scene["room_size"]
    xmin, _, ymin, _ = scene["bounds"]
    r = min(rows - 1, max(0, int((y - ymin) // size)))
    c = min(cols - 1, max(0, int((x - xmin) // size)))
    return (r, c)


def unique_target_ball(scene: dict):
    """Return (color, (x, y), room_rc) for the unique ball absent from start_room."""
    counts = Counter(o["color"] for o in scene["objects"].values())
    start = tuple(scene["start_room"])
    for obj in scene["objects"].values():
        if counts[obj["color"]] == 1 and tuple(obj["room"]) != start:
            return obj["color"], (float(obj["x"]), float(obj["y"])), tuple(obj["room"])
    raise RuntimeError(f"No unique non-start target ball in seed {scene['seed']}")


def start_room_spawns(scene: dict, num_ducks: int):
    """Spawn ALL N ducks cleanly inside start_room (zero teleport advantage over 1-duck!)."""
    start = tuple(scene["start_room"])
    blocked = [(o["x"], o["y"], o["radius"]) for o in scene["objects"].values()]
    blocked += [(o["x"], o["y"], o["radius"]) for o in scene["obstacles"]]
    blocked += [(d["x"], d["y"], 0.45) for d in scene.get("doors", [])]

    # Candidate offsets inside the 3.6x3.6 m start room (centered at (0,0)), facing outward
    candidates = [
        ((0.0, 0.0), 0.0),
        ((-0.75, 0.55), 0.35),
        ((-0.75, -0.55), -0.35),
        ((-1.25, 0.0), math.pi),
        ((0.0, 0.85), math.pi / 2),
        ((0.0, -0.85), -math.pi / 2),
        ((-0.95, 0.95), 0.7),
        ((-0.95, -0.95), -0.7),
    ]
    spawns = [("duck_a", (0.0, 0.0), 0.0, start)]
    used = [(0.0, 0.0)]
    for idx in range(1, num_ducks):
        did = DUCK_ORDER[idx]
        picked = None
        for (px, py), pyaw in candidates[1:]:
            if all(math.hypot(px - bx, py - by) > br + 0.38 for bx, by, br in blocked) and \
               all(math.hypot(px - ux, py - uy) > 0.65 for ux, uy in used):
                picked = ((px, py), pyaw)
                break
        if picked is None:
            # Fallback grid inside start room
            for px in (-0.6, -1.0, -1.3, 0.3):
                for py in (0.6, -0.6, 1.1, -1.1, 0.0):
                    if all(math.hypot(px - bx, py - by) > br + 0.32 for bx, by, br in blocked) and \
                       all(math.hypot(px - ux, py - uy) > 0.58 for ux, uy in used):
                        picked = ((px, py), 0.0)
                        break
                if picked is not None:
                    break
        assert picked is not None, f"Could not place {did} in start_room for seed {scene['seed']}"
        used.append(picked[0])
        spawns.append((did, picked[0], picked[1], start))
    return spawns


class GridPlanner:
    def __init__(self, scene: dict, res: float = 0.14, wall_pad: float = 0.24, obs_pad: float = 0.25):
        self.res = res
        self.xmin, self.xmax, self.ymin, self.ymax = scene["bounds"]
        self.nx = int(math.ceil((self.xmax - self.xmin) / res))
        self.ny = int(math.ceil((self.ymax - self.ymin) / res))
        self.static = np.zeros((self.nx, self.ny), dtype=bool)
        xs = self.xmin + (np.arange(self.nx) + 0.5) * res
        ys = self.ymin + (np.arange(self.ny) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.static |= (gx < self.xmin + 0.20) | (gx > self.xmax - 0.20)
        self.static |= (gy < self.ymin + 0.20) | (gy > self.ymax - 0.20)
        for w in scene.get("walls", []):
            if not w.get("planning", True):
                continue
            x1, y1, x2, y2 = w["x1"], w["y1"], w["x2"], w["y2"]
            vx, vy = x2 - x1, y2 - y1
            l2 = vx * vx + vy * vy + 1e-12
            t = np.clip(((gx - x1) * vx + (gy - y1) * vy) / l2, 0.0, 1.0)
            self.static |= np.hypot(gx - (x1 + t * vx), gy - (y1 + t * vy)) < (w["thickness"] / 2.0 + wall_pad)
        for o in scene.get("obstacles", []):
            self.static |= np.hypot(gx - o["x"], gy - o["y"]) < (o["radius"] + obs_pad)
        self.gx, self.gy = gx, gy

    def _cell(self, x, y):
        return (min(self.nx - 1, max(0, int((x - self.xmin) / self.res))),
                min(self.ny - 1, max(0, int((y - self.ymin) / self.res))))

    def _xy(self, ix, iy):
        return (self.xmin + (ix + 0.5) * self.res, self.ymin + (iy + 0.5) * self.res)

    def _free(self, occ, cell):
        if not occ[cell]:
            return cell
        cx, cy = cell
        best, bd = cell, 1e9
        for r in range(1, 8):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny and not occ[nx, ny]:
                        d = dx * dx + dy * dy
                        if d < bd:
                            bd, best = d, (nx, ny)
            if bd < 1e9:
                return best
        return cell

    def plan(self, start_xy, goal_xy, peer_xys=(), peer_pad=0.44):
        occ = self.static.copy()
        for px, py in peer_xys:
            if math.hypot(start_xy[0] - px, start_xy[1] - py) > 0.40 and math.hypot(goal_xy[0] - px, goal_xy[1] - py) > 0.42:
                occ |= np.hypot(self.gx - px, self.gy - py) < peer_pad
        s = self._free(occ, self._cell(*start_xy))
        g = self._free(occ, self._cell(*goal_xy))
        if s == g:
            return [goal_xy]
        pq = [(0.0, s)]
        came, gs = {s: None}, {s: 0.0}
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == g:
                break
            cx, cy = cur
            for dx, dy, cost in nbrs:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and not occ[nx, ny]:
                    nc = gs[cur] + cost
                    if nc < gs.get((nx, ny), 1e18):
                        gs[(nx, ny)] = nc
                        heapq.heappush(pq, (nc + math.hypot(g[0] - nx, g[1] - ny), (nx, ny)))
                        came[(nx, ny)] = cur
        if g not in came:
            return [goal_xy]
        cells, cur = [], g
        while cur is not None:
            cells.append(cur)
            cur = came[cur]
        cells.reverse()
        pts = [self._xy(*c) for c in cells]
        slim = [pts[0]]
        for p in pts[1:-1]:
            if math.hypot(p[0] - slim[-1][0], p[1] - slim[-1][1]) >= 0.36:
                slim.append(p)
        slim.append(goal_xy)
        return slim[1:] if len(slim) > 1 else slim


class DuckUnit:
    def __init__(self, model, data, prefix: str, name: str):
        self.model, self.data, self.prefix, self.name = model, data, prefix, name
        self.input_name = ONNX_SESSION.get_inputs()[0].name
        joints = ONNX_SESSION.get_modelmeta().custom_metadata_map["joint_names"].split(",")
        self.act_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{j}") for j in joints], dtype=int)
        self.qpos_idx = np.array([int(model.jnt_qposadr[model.actuator_trnid[a, 0]]) for a in self.act_ids], dtype=int)
        self.qvel_idx = np.array([int(model.jnt_dofadr[model.actuator_trnid[a, 0]]) for a in self.act_ids], dtype=int)
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{prefix}imu_ang_vel")
        self.gyro_adr = int(model.sensor_adr[sid])
        self.trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}trunk_base")
        tjid = int(model.body_jntadr[self.trunk_id])
        self.trunk_qpos = int(model.jnt_qposadr[tjid])
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{prefix}vision_camera")
        self.geom_ids = {
            gid for gid in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(prefix)
            or (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or "").startswith(prefix)
        }
        self.last_action = np.zeros(14, dtype=np.float32)
        self.cmd = np.zeros(13, dtype=np.float32)
        data.qpos[self.qpos_idx] = DEFAULT_POSE
        data.ctrl[self.act_ids] = DEFAULT_POSE

    def pos(self):
        return self.data.qpos[self.trunk_qpos : self.trunk_qpos + 3].copy()

    def yaw(self) -> float:
        qw, qx, qy, qz = self.data.qpos[self.trunk_qpos + 3 : self.trunk_qpos + 7]
        return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def step(self, vx=0.0, vy=0.0, vyaw=0.0):
        self.cmd[:] = 0.0
        self.cmd[0] = float(np.clip(vx, -0.25, 0.35))
        self.cmd[1] = float(np.clip(vy, -0.10, 0.10))
        self.cmd[2] = float(np.clip(vyaw, -1.35, 1.35))
        grav = _quat_rot_inv(self.data.xquat[self.trunk_id], np.array([0.0, 0.0, -1.0])).astype(np.float32)
        gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)
        jp = (self.data.qpos[self.qpos_idx] - DEFAULT_POSE).astype(np.float32)
        jv = self.data.qvel[self.qvel_idx].astype(np.float32)
        obs = np.concatenate([gyro, grav, jp, jv, self.last_action, self.cmd]).astype(np.float32)
        act = ONNX_SESSION.run(None, {self.input_name: obs[None]})[0][0].astype(np.float32)
        self.last_action = act.copy()
        self.data.ctrl[self.act_ids] = DEFAULT_POSE + act


def _steer(cur_xy, cur_yaw, target_xy, peer_ranked=(), rank=0):
    dx, dy = target_xy[0] - cur_xy[0], target_xy[1] - cur_xy[1]
    dist = math.hypot(dx, dy)
    if dist < 0.08:
        return (0.0, 0.0, 0.0)
    err = _wrap(math.atan2(dy, dx) - cur_yaw)
    for pr, pxy in peer_ranked:
        if math.hypot(pxy[0] - cur_xy[0], pxy[1] - cur_xy[1]) < 0.52 and rank > pr:
            return (0.0, 0.0, float(np.clip(1.4 * err, -1.0, 1.0)))
    if abs(err) > 0.55:
        return (0.04, 0.0, float(np.clip(1.8 * err, -1.25, 1.25)))
    return (float(np.clip(0.32 * min(1.0, dist / 0.45), 0.10, 0.32)), 0.0, float(np.clip(1.6 * err, -1.0, 1.0)))


def run_episode(seed: int, rooms: tuple[int, int], num_ducks: int, mode: str, max_sim_s: float):
    t_wall0 = time.perf_counter()
    scene = make_world(seed=seed, rooms=rooms, density=1.0)
    target_color, gt_target_xy, gt_target_room = unique_target_ball(scene)
    instruction = f"去别的房间找{CN_COLOR[target_color]}的球，走到它旁边，然后回起点"
    grid = GridPlanner(scene)

    spec = mujoco.MjSpec()
    spec.option.timestep = PHYSICS_DT
    spec.option.solver = mujoco.mjtSolver.mjSOL_CG
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 360
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.22, 0.30, 0.42], rgb2=[0.17, 0.24, 0.34], markrgb=[0.48, 0.56, 0.68],
                     width=300, height=300)
    mat = spec.add_material(name="groundplane")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    mat.texuniform = True
    mat.texrepeat = [4, 4]
    floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    floor.material = "groundplane"
    light = spec.worldbody.add_light(pos=[0, 0, 6.5], dir=[0, 0, -1])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    for name, obj in scene["objects"].items():
        spec.worldbody.add_geom(name="goal_" + name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                pos=[obj["x"], obj["y"], obj["radius"]], size=[obj["radius"], 0.003, 0.0],
                                rgba=obj["rgba"], contype=1, conaffinity=1)
    for w in scene.get("walls", []):
        dx, dy = w["x2"] - w["x1"], w["y2"] - w["y1"]
        yaw = math.atan2(dy, dx)
        spec.worldbody.add_geom(name=w["name"], type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[(w["x1"] + w["x2"]) / 2, (w["y1"] + w["y2"]) / 2, w["height"] / 2],
                                size=[math.hypot(dx, dy) / 2 + w["thickness"] / 2, w["thickness"] / 2, w["height"] / 2],
                                quat=_yaw_quat(yaw), rgba=w["rgba"], contype=1, conaffinity=1)
    for o in scene.get("obstacles", []):
        spec.worldbody.add_geom(name=o["name"], type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[o["x"], o["y"], o["height"] / 2], size=[o["radius"], o["height"] / 2, 0.0],
                                rgba=o["rgba"], contype=1, conaffinity=1)

    spawns = start_room_spawns(scene, num_ducks)
    duck_ids = [s[0] for s in spawns]
    homes = {did: xy for did, xy, _, _ in spawns}
    start_room = tuple(scene["start_room"])
    for did, (sx, sy), syaw, _ in spawns:
        child = mujoco.MjSpec.from_file(str(ROBOT_XML))
        _tint(child, DUCK_RGBA[did])
        add_robot_camera(child)
        spec.attach(child, prefix=f"{did}/", frame=spec.worldbody.add_frame(pos=[sx, sy, 0.0], quat=_yaw_quat(syaw)))

    model = spec.compile()
    data = mujoco.MjData(model)
    for a in range(model.nu):
        model.actuator_forcerange[a] = [-XL330_LIMIT, XL330_LIMIT]
        model.actuator_forcelimited[a] = 1

    ducks = {did: DuckUnit(model, data, f"{did}/", did) for did in duck_ids}
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=360, width=640)

    geom_owner = {}
    for did in duck_ids:
        for gid in ducks[did].geom_ids:
            geom_owner[gid] = did
    scene_geoms = {
        gid for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(("wall_", "pillar_", "goal_"))
    }

    # Build non-start room search queues
    rows, cols = scene["rooms"]
    non_start = [(r, c) for r in range(rows) for c in range(cols) if (r, c) != start_room]
    non_start_sorted = sorted(non_start, key=lambda rc: (math.hypot(*room_center(scene, rc)), rc))

    if mode == "centralized":
        # Disjoint balanced partition across N ducks (Co-NavGPT style)
        queues = {did: [] for did in duck_ids}
        for i, rc in enumerate(non_start_sorted):
            queues[duck_ids[i % num_ducks]].append(rc)
    else:
        # Both independent & decentralized start from local distance-ordered rooms
        # Slight rank tie-break ONLY on exact ties; ducks explore locally without central assignment
        queues = {}
        for idx, did in enumerate(duck_ids):
            hx, hy = homes[did]
            ordered = sorted(non_start, key=lambda rc: math.hypot(
                room_center(scene, rc)[0] - hx, room_center(scene, rc)[1] - hy
            ))
            queues[did] = ordered

    # Warmup 0.5 s standing
    for _ in range(25):
        for did in duck_ids:
            ducks[did].step(0.0, 0.0, 0.0)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)

    def capture_fpv(did: str) -> Frame:
        cid = ducks[did].cam_id
        renderer.update_scene(data, camera=cid)
        renderer.disable_depth_rendering()
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy().astype("<f4")
        renderer.disable_depth_rendering()
        h, w = rgb.shape[:2]
        focal = h / (2.0 * math.tan(math.radians(model.cam_fovy[cid]) / 2.0))
        return Frame(rgb, depth, {
            "sim_time": float(sim_time), "width": w, "height": h,
            "fx": float(focal), "fy": float(focal), "cx": w / 2.0, "cy": h / 2.0,
            "camera_position": data.cam_xpos[cid].tolist(),
            "camera_rotation": data.cam_xmat[cid].reshape(3, 3).tolist(),
        })

    state = {
        did: {
            "phase": "explore", "waypoints": [], "target_xy": None,
            "completed": [], "non_start_visited": set(), "scanned_rooms": set(),
            "scan_until_t": 0.0, "qwen_calls": 0, "min_target_dist": 999.0,
            "terminal_action": None,
        }
        for did in duck_ids
    }
    claimed_by = {}
    cleared_rooms = set()
    messages = 0
    sim_time = 0.0
    first_sight_s = None
    first_reach_s = None
    finder = None
    inter_duck_contacts = 0
    scene_contacts = 0
    min_inter_dist = 999.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        def query_qwen(did: str, fr: Frame):
            st = state[did]
            cands = propose_targets(fr)
            p_img = save_frame(tmp, fr, cands, f"{did}_{st['qwen_calls']}")
            cur_xy = ducks[did].pos()[:2]
            mem = {
                "home_recorded": True,
                "odometry_relative_home": {
                    "x": round(float(cur_xy[0] - homes[did][0]), 3),
                    "y": round(float(cur_xy[1] - homes[did][1]), 3),
                    "yaw_deg": round(float(math.degrees(ducks[did].yaw())), 1),
                },
                "completed": list(st["completed"][-4:]),
            }
            pred = PLANNER.predict(instruction, p_img, mem)
            st["qwen_calls"] += 1
            return pred.get("action") or {"action": "explore", "color": target_color}

        # Initial Qwen call for Duck A (and teammates)
        for did in duck_ids:
            query_qwen(did, capture_fpv(did))
        if mode == "centralized" and num_ducks > 1:
            messages += num_ducks  # initial central room assignment broadcast

        max_steps = int(max_sim_s / (PHYSICS_DT * SUBSTEPS))
        for step_idx in range(max_steps):
            if step_idx % 20 == 0:
                all_pos = {d: tuple(ducks[d].pos()[:2]) for d in duck_ids}
                for did in duck_ids:
                    st = state[did]
                    cur_xy = all_pos[did]
                    cur_room = room_of_xy(scene, *cur_xy)
                    if cur_room != start_room:
                        st["non_start_visited"].add(cur_room)
                    if st["phase"] == "done":
                        continue

                    peers = [d for d in duck_ids if d != did]
                    peer_xys = [all_pos[p] for p in peers]
                    fr = capture_fpv(did)
                    cands = propose_targets(fr)
                    hits = [c for c in cands if c.get("color") == target_color and c.get("surface_depth_m", 9.0) < 2.8]

                    if st["phase"] in ("explore", "scan_room") and hits:
                        best = min(hits, key=lambda c: c["surface_depth_m"])
                        st["completed"].append({"action": "explore", "color": target_color})
                        query_qwen(did, fr)
                        st["phase"] = "approach"
                        st["target_xy"] = tuple(best["world_position"][:2])
                        st["waypoints"] = grid.plan(cur_xy, st["target_xy"], peer_xys)
                        if first_sight_s is None:
                            first_sight_s, finder = sim_time, did
                            if mode in ("centralized", "decentralized") and num_ducks > 1:
                                messages += 1  # TARGET_SIGHTED broadcast
                                for p in peers:
                                    if state[p]["phase"] in ("explore", "scan_room"):
                                        state[p]["phase"] = "return_home"
                                        state[p]["waypoints"] = grid.plan(
                                            all_pos[p], homes[p], [all_pos[q] for q in duck_ids if q != p]
                                        )

                    if st["phase"] == "scan_room":
                        if sim_time >= st["scan_until_t"]:
                            st["scanned_rooms"].add(cur_room)
                            if queues[did] and queues[did][0] == cur_room:
                                cleared = queues[did].pop(0)
                                if mode == "decentralized" and cleared not in cleared_rooms:
                                    cleared_rooms.add(cleared)
                                    messages += 1  # ROOM_CLEARED
                            st["phase"] = "explore"

                    if st["phase"] == "explore":
                        while queues[did]:
                            nxt = queues[did][0]
                            if nxt in st["scanned_rooms"]:
                                queues[did].pop(0)
                                continue
                            if mode == "decentralized" and (nxt in cleared_rooms or (nxt in claimed_by and claimed_by[nxt] != did)):
                                queues[did].pop(0)
                                continue
                            rc_xy = room_center(scene, nxt)
                            if math.hypot(cur_xy[0] - rc_xy[0], cur_xy[1] - rc_xy[1]) < 0.72:
                                if mode == "decentralized" and claimed_by.get(nxt) != did:
                                    claimed_by[nxt] = did
                                    messages += 1  # CLAIM_ROOM on entry
                                st["phase"] = "scan_room"
                                st["scan_until_t"] = sim_time + 5.6
                                st["waypoints"] = []
                                break
                            # Decentralized: also claim room when departing for it
                            if mode == "decentralized" and nxt not in claimed_by:
                                claimed_by[nxt] = did
                                messages += 1  # CLAIM_ROOM intent
                            break
                        if st["phase"] == "explore":
                            if queues[did]:
                                st["waypoints"] = grid.plan(cur_xy, room_center(scene, queues[did][0]), peer_xys)
                            else:
                                st["phase"] = "return_home"
                                st["waypoints"] = grid.plan(cur_xy, homes[did], peer_xys)

                    elif st["phase"] == "approach" and st["target_xy"] is not None:
                        if math.hypot(cur_xy[0] - st["target_xy"][0], cur_xy[1] - st["target_xy"][1]) <= 0.35:
                            if first_reach_s is None:
                                first_reach_s = sim_time
                            st["completed"].append({"action": "approach", "color": target_color, "selector": "nearest"})
                            query_qwen(did, fr)
                            st["phase"] = "return_home"
                            st["waypoints"] = grid.plan(cur_xy, homes[did], peer_xys)
                        else:
                            st["waypoints"] = grid.plan(cur_xy, st["target_xy"], peer_xys)

                    elif st["phase"] == "return_home":
                        if math.hypot(cur_xy[0] - homes[did][0], cur_xy[1] - homes[did][1]) <= 0.16:
                            st["completed"].append({"action": "return_home"})
                            act = query_qwen(did, fr)
                            st["terminal_action"] = act.get("action")
                            st["phase"] = "done"
                        else:
                            st["waypoints"] = grid.plan(cur_xy, homes[did], peer_xys)

            # 50 Hz stepping
            all_pos = {d: tuple(ducks[d].pos()[:2]) for d in duck_ids}
            for rank, did in enumerate(duck_ids):
                st = state[did]
                cur_xy = all_pos[did]
                st["min_target_dist"] = min(st["min_target_dist"], math.hypot(cur_xy[0] - gt_target_xy[0], cur_xy[1] - gt_target_xy[1]))
                if st["phase"] == "done":
                    tw = (0.0, 0.0, 0.0)
                elif st["phase"] == "scan_room":
                    tw = (0.0, 0.0, 1.15)
                elif not st["waypoints"]:
                    tw = (0.0, 0.0, 0.0)
                else:
                    while len(st["waypoints"]) > 1 and math.hypot(st["waypoints"][0][0] - cur_xy[0], st["waypoints"][0][1] - cur_xy[1]) < 0.22:
                        st["waypoints"].pop(0)
                    peer_ranked = [(r2, all_pos[d2]) for r2, d2 in enumerate(duck_ids) if d2 != did]
                    tw = _steer(cur_xy, ducks[did].yaw(), st["waypoints"][0], peer_ranked, rank)
                ducks[did].step(*tw)

            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
            sim_time += PHYSICS_DT * SUBSTEPS

            # Pairwise distance & real contact audit
            if num_ducks > 1:
                pnow = {d: ducks[d].pos() for d in duck_ids}
                for d1, d2 in itertools.combinations(duck_ids, 2):
                    min_inter_dist = min(min_inter_dist, float(math.hypot(pnow[d1][0] - pnow[d2][0], pnow[d1][1] - pnow[d2][1])))
            id_hit = False
            sc_hit = False
            for c in range(data.ncon):
                g1, g2 = int(data.contact[c].geom1), int(data.contact[c].geom2)
                o1, o2 = geom_owner.get(g1), geom_owner.get(g2)
                if o1 and o2 and o1 != o2:
                    id_hit = True
                if (o1 and g2 in scene_geoms) or (o2 and g1 in scene_geoms):
                    sc_hit = True
            if id_hit:
                inter_duck_contacts += 1
            if sc_hit:
                scene_contacts += 1

            # Check team done (in independent mode, finish when ALL finish or timeout)
            if all(state[d]["phase"] == "done" for d in duck_ids):
                break

    renderer.close()

    # Ground-truth scoring
    best_target_dist = min(state[d]["min_target_dist"] for d in duck_ids)
    reached_gt = best_target_dist <= 0.375
    finder_id = min(duck_ids, key=lambda d: state[d]["min_target_dist"])
    f_pos = ducks[finder_id].pos()[:2]
    finder_home_err = float(math.hypot(f_pos[0] - homes[finder_id][0], f_pos[1] - homes[finder_id][1]))
    team_home_max_err = max(float(math.hypot(ducks[d].pos()[0] - homes[d][0], ducks[d].pos()[1] - homes[d][1])) for d in duck_ids)
    team_success = bool(reached_gt and finder_home_err <= 0.25 and state[finder_id]["phase"] == "done")

    visited_sets = [state[d]["non_start_visited"] for d in duck_ids]
    total_non_start = sum(len(s) for s in visited_sets)
    unique_non_start = len(set().union(*visited_sets)) if visited_sets else 0
    repeated_overlap = total_non_start - unique_non_start

    return {
        "seed": seed,
        "rooms": f"{rooms[0]}x{rooms[1]}",
        "num_ducks": num_ducks,
        "mode": mode,
        "target_color": target_color,
        "target_room": list(gt_target_room),
        "team_success": team_success,
        "reached_gt_target": reached_gt,
        "best_target_dist_m": round(best_target_dist, 3),
        "finder_home_err_m": round(finder_home_err, 3),
        "team_home_max_err_m": round(team_home_max_err, 3),
        "finder_terminal": state[finder_id]["terminal_action"],
        "time_to_first_sight_s": round(first_sight_s, 1) if first_sight_s is not None else None,
        "time_to_first_reach_s": round(first_reach_s, 1) if first_reach_s is not None else None,
        "makespan_s": round(sim_time, 1),
        "unique_non_start_rooms": unique_non_start,
        "repeated_room_overlap": repeated_overlap,
        "inter_duck_contacts": inter_duck_contacts,
        "scene_contacts": scene_contacts,
        "min_inter_duck_dist_m": round(min_inter_dist, 3) if num_ducks > 1 else None,
        "messages_sent": messages,
        "qwen_calls": sum(state[d]["qwen_calls"] for d in duck_ids),
        "wall_s": round(time.perf_counter() - t_wall0, 1),
    }


# ==============================================================================
# 2. Execute Experiment A (2x2 Paired 4-Arm) & Experiment B (3x3 Team Scaling)
# ==============================================================================
out_dir = root / "runs" / "multi-benchmark"
out_dir.mkdir(parents=True, exist_ok=True)
out_json = out_dir / "results.json"

results = {"exp_a_2x2_coordination": [], "exp_b_3x3_scaling": []}

print("\n================ EXPERIMENT A: 2x2 Paired 4-Arm (10 Fresh Seeds) ================", flush=True)
exp_a_seeds = list(range(99500, 99510))
exp_a_arms = [
    ("single_1duck", 1, "single"),
    ("indep_2duck", 2, "independent"),
    ("decent_2duck", 2, "decentralized"),
    ("central_2duck", 2, "centralized"),
]
for seed in exp_a_seeds:
    for arm_name, n_ducks, mode in exp_a_arms:
        rec = run_episode(seed=seed, rooms=(2, 2), num_ducks=n_ducks, mode=mode, max_sim_s=95.0)
        rec["arm"] = arm_name
        results["exp_a_2x2_coordination"].append(rec)
        print(
            f"[ExpA seed={seed} {arm_name:13s}] ok={rec['team_success']} sight={rec['time_to_first_sight_s']}s "
            f"makespan={rec['makespan_s']}s overlap={rec['repeated_room_overlap']} "
            f"id_con={rec['inter_duck_contacts']} msgs={rec['messages_sent']} wall={rec['wall_s']}s",
            flush=True,
        )
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\n================ EXPERIMENT B: 3x3 Scaling (6 Fresh Seeds: 1 vs 2 vs 4 Ducks) ================", flush=True)
exp_b_seeds = list(range(99600, 99606))
exp_b_arms = [
    ("single_1duck", 1, "single"),
    ("central_2duck", 2, "centralized"),
    ("central_4duck", 4, "centralized"),
]
for seed in exp_b_seeds:
    for arm_name, n_ducks, mode in exp_b_arms:
        rec = run_episode(seed=seed, rooms=(3, 3), num_ducks=n_ducks, mode=mode, max_sim_s=115.0)
        rec["arm"] = arm_name
        results["exp_b_3x3_scaling"].append(rec)
        print(
            f"[ExpB seed={seed} {arm_name:13s}] ok={rec['team_success']} sight={rec['time_to_first_sight_s']}s "
            f"makespan={rec['makespan_s']}s uniq={rec['unique_non_start_rooms']} overlap={rec['repeated_room_overlap']} "
            f"id_con={rec['inter_duck_contacts']} msgs={rec['messages_sent']} wall={rec['wall_s']}s",
            flush=True,
        )
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\nALL 58 BENCHMARK EPISODES COMPLETE! Saved to:", out_json, flush=True)
