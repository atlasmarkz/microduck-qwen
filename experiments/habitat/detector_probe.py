"""Detector-only probe (experiments/THEORY-TEAM-DECISION.md): how often is a goal in plain view missed, and by which
detector or prompt? No navigation, no VLM. Train scenes only. Runs in Co-NavGPT2's environment (cloud_job.py, mode
"detprobe"), from its folder, where the detector weights are:

    python detector_probe.py all OUT_DIR        render every train scene present, detect, write OUT_DIR/report.md
    python detector_probe.py scene OUT_DIR NAME (used by "all": one scene, one process)

Views, all from the robots' camera (640 x 480, 79 degrees, 0.88 m, level): around up to 4 goal objects per class and scene,
5 views each, 1-5 m away and up to 30 degrees off centre, kept when at least 640 pixels of the object show; and 40 random views.
Truth comes from the semantic sensor. Images and label maps stay in /content; OUT_DIR gets views.jsonl, the best true
and best false score per view and class (scores/*.npz) and some missed views to check by eye.
YOLO-World-S runs with every prompt set; the detector in use, YOLO-World-L, with the current set and the best one for S.
"""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

import numpy as np

import analyze_detector as A
import conav_hooks as H
import weak_evidence as W

DATA = Path(os.environ.get("HABITAT_DATA", "/content/data"))
CACHE = Path(os.environ.get("DETPROBE_CACHE", "/content/detprobe"))
HEIGHT, WIDTH, HFOV = 480, 640, 79.0            # Co-NavGPT2's multi_objectnav_hm3d.yaml
OBJECTS, VIEWS, RANDOM, TRIES = 4, 5, 40, 40
DIST_M, JITTER_DEG, MIN_PX = (1.0, 5.0), 30.0, 640
LOOK = {"chair": {"chair", "armchair", "recliner"}, "bed": {"bed"}, "plant": {"plant", "flowerpot", "flower", "flowers"},
        "toilet": {"toilet", "bidet"}, "tv_monitor": {"tv", "television", "monitor"}, "sofa": {"sofa", "couch"}}
NO_LABEL = {"unknown", "", "misc", "object", "objects", "void"}
N = len(A.CLASSES)                              # label map: 0 other, 1..N goal, N+1..2N lookalike, 2N+1 not annotated
CONF, BATCH = 0.01, 16                          # the whole curve; Co-NavGPT2 itself asks for boxes from 0.1

CURRENT = [("chair", 0), ("bed", 1), ("potted plant", 2), ("toilet", 3), ("tv_screen", 4), ("couch", 5)]
PLAIN = [(p if p != "tv_screen" else "tv", c) for p, c in CURRENT]
SYNONYMS = PLAIN + [("armchair", 0), ("office chair", 0), ("house plant", 2), ("television", 4), ("computer monitor", 4), ("sofa", 5)]
DISTRACT = SYNONYMS + [(p, None) for p in ("picture frame", "mirror", "window", "cabinet", "nightstand", "bench", "stool",
                                           "ottoman", "bathtub", "sink", "fireplace", "microwave")]
PROMPTS = {"current": CURRENT, "plain": PLAIN, "synonyms": SYNONYMS, "distract": DISTRACT}
WEIGHTS = {"S": "yolov8s-world.pt", "L": "yolov8l-world.pt"}


# --- truth -----------------------------------------------------------------------------------------------------------
def code_table(objects, goal_class):
    """Label-map code per semantic id. `objects`: (semantic id, annotated name); `goal_class`: semantic id -> class."""
    table = np.zeros(max([s for s, _ in objects] + [0]) + 1, np.uint8)
    table[0] = 2 * N + 1
    for sid, name in objects:
        name = name.strip().lower()
        if sid in goal_class:
            table[sid] = 1 + goal_class[sid]
        elif name in NO_LABEL:
            table[sid] = 2 * N + 1
        else:                                   # "office chair", not "chair cushion" or "tv stand"
            last = name.replace(" set", "").split()[-1]
            table[sid] = next((N + 1 + c for c, k in enumerate(A.CLASSES) if last in LOOK[k]), 0)
    return table


def label_box(code, box, c, goal_boxes):
    """1: the box lies on a goal object of class c; 0: it does not; None: a lookalike the dataset does not list as a goal, or
    mostly pixels without annotation. `goal_boxes`: tight boxes of the visible goal objects of class c."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    patch = code[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
    if not patch.size:
        return None
    if np.mean(patch == 1 + c) >= 0.3 or any(W.iou(box, g) >= 0.5 for g in goal_boxes):
        return 1
    if np.mean(patch == N + 1 + c) >= 0.3 or np.mean(patch == 2 * N + 1) > 0.5:
        return None
    return 0


def best_scores(boxes, conf, prompt, prompts, code, goal_boxes):
    """Per class, the highest confidence of a true and of a false box. A box on which a distractor prompt scores higher
    is dropped."""
    out = np.zeros((2, N), np.float32)
    cls = [prompts[int(p)][1] for p in prompt]
    rivals = [j for j, c in enumerate(cls) if c is None]
    for i in np.argsort(-np.asarray(conf, float)):
        c = cls[i]
        if c is None or (out[:, c] >= conf[i]).all():
            continue
        if any(conf[j] > conf[i] and W.iou(boxes[i], boxes[j]) >= 0.5 for j in rivals):
            continue
        lab = label_box(code, boxes[i], c, [g[1:5] for g in goal_boxes if g[0] == c])
        if lab is not None:
            out[1 - lab, c] = max(out[1 - lab, c], conf[i])
    return out                                  # row 0: true, row 1: false


# --- rendering -------------------------------------------------------------------------------------------------------
def look_yaw(pos, target):
    """Heading (radians about +y) that turns habitat's -z axis from `pos` towards `target`."""
    return float(np.arctan2(pos[0] - target[0], pos[2] - target[2]))


def to_world(cam_pts, pos, yaw):
    """Camera points (x right, y down, z forward) of a level camera at floor position `pos` -> habitat world."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (np.asarray(cam_pts) * [1, -1, -1]) @ R.T + np.asarray(pos) + [0, H.CAMERA_HEIGHT_M, 0]


def intrinsics():
    f = WIDTH / 2 / np.tan(np.deg2rad(HFOV / 2))
    return f, f, (WIDTH - 1) / 2, (HEIGHT - 1) / 2


def scene_goals(name):
    """[(class index, goal position)] of every annotated goal object in the scene's train episodes."""
    data = json.load(gzip.open(DATA / f"datasets/objectnav/hm3d/v2/train/content/{name}.json.gz", "rt"))
    out = []
    for key, goals in data["goals_by_category"].items():
        c = next((i for i, k in enumerate(A.CLASSES) if key.endswith("_" + k)), None)
        if c is not None:
            out += [(c, g["position"]) for g in goals]
    return out


def make_sim(mesh):
    import habitat_sim
    import magnum as mn

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_dataset_config_file = str(DATA / "scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json")
    backend.scene_id, backend.gpu_device_id, backend.enable_physics = str(mesh), 0, False
    specs = []
    for uuid, kind in (("rgb", "COLOR"), ("depth", "DEPTH"), ("semantic", "SEMANTIC")):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution = uuid, getattr(habitat_sim.SensorType, kind), [HEIGHT, WIDTH]
        s.position, s.hfov = [0.0, H.CAMERA_HEIGHT_M, 0.0], mn.Deg(HFOV)
        specs.append(s)
    agent = habitat_sim.agent.AgentConfiguration(height=0.88, radius=0.18, sensor_specifications=specs)
    return habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))


def render_scene(out, name):
    import cv2
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    mesh = next((DATA / "scene_datasets/hm3d_v0.2/train").glob(f"*-{name}/{name}.basis.glb"))
    sim = make_sim(mesh)
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    sim.pathfinder.seed(seed % 2**31)
    goals = scene_goals(name)
    annotated = [o for o in sim.semantic_scene.objects if o is not None]
    names = [(int(o.semantic_id), o.category.name() if o.category is not None else "") for o in annotated]
    centres = np.array([o.aabb.center for o in annotated], float).reshape(-1, 3)
    halves = np.array([o.aabb.sizes for o in annotated], float).reshape(-1, 3) / 2
    objs = {}                                   # semantic id -> (class, index): the object whose box centre is the goal's position
    for c, p in goals:
        d = np.linalg.norm(centres - np.asarray(p, float), axis=1) if len(centres) else np.array([np.inf])
        j = int(np.argmin(np.where(np.isfinite(d), d, np.inf)))
        if d[j] < 0.2:
            objs[names[j][0]] = (c, j)
    if len(objs) < 0.8 * len(goals):
        raise SystemExit(f"GOALS {name}: only {len(objs)} of {len(goals)} goals match an annotated object")
    table = code_table(names, {s: c for s, (c, _) in objs.items()})
    points = np.array([sim.pathfinder.get_random_navigable_point() for _ in range(4000)], float)
    points = points[np.isfinite(points).all(axis=1)]
    K, rows, inside = intrinsics(), [], []
    (CACHE / "views").mkdir(parents=True, exist_ok=True)

    def look(pos, yaw):
        state = habitat_sim.AgentState()
        state.position, state.rotation = np.asarray(pos, np.float32), quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
        sim.get_agent(0).set_state(state)
        return sim.get_sensor_observations()

    def keep(obs, pos, yaw, **row):
        sem = np.asarray(obs["semantic"]).astype(np.int64)
        code = table[np.where(sem < len(table), sem, 0)]
        boxes = []
        for s in np.unique(sem):
            if int(s) in objs:
                v, u = np.nonzero(sem == s)
                if len(v) >= 64:
                    boxes.append([objs[int(s)][0], int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1, len(v)])
        vid = f"{name}_{len(rows):04d}"
        cv2.imwrite(str(CACHE / "views" / f"{vid}.png"), np.asarray(obs["rgb"])[..., 2::-1].copy())      # RGBA -> BGR, as upstream
        cv2.imwrite(str(CACHE / "views" / f"{vid}_code.png"), code)
        rows.append(dict(row, id=vid, scene=name, pos=[round(float(x), 2) for x in pos], yaw=round(yaw, 3), goal_boxes=boxes,
                         goal_px=[int((code == 1 + c).sum()) for c in range(N)],
                         look_px=[int((code == N + 1 + c).sum()) for c in range(N)]))

    for c in range(N):
        mine = sorted(s for s in objs if objs[s][0] == c)
        for s in rng.permutation(mine)[:OBJECTS]:
            j = objs[int(s)][1]
            centre = centres[j]
            d = np.hypot(points[:, 0] - centre[0], points[:, 2] - centre[2])
            up = centre[1] - points[:, 1]
            near = np.flatnonzero((d >= DIST_M[0]) & (d <= DIST_M[1]) & (up > -0.2) & (up < 2.5))
            # even over distance: the candidates are drawn ring by ring (1-2, 2-3, 3-4, 4-5 m)
            order, ring = [], [rng.permutation(near[(d[near] // 1).astype(int) == r]) for r in range(1, 5)]
            for k in range(TRIES):
                order += [int(r[k]) for r in ring if k < len(r)]
            kept = 0
            for i in order[:TRIES]:
                if kept == VIEWS:
                    break
                yaw = look_yaw(points[i], centre) + np.deg2rad(rng.uniform(-JITTER_DEG, JITTER_DEG))
                obs = look(points[i], yaw)
                mask = np.asarray(obs["semantic"]) == s
                depth = np.where(mask, np.asarray(obs["depth"], float), 0.0)
                if mask.sum() < MIN_PX or not (depth > 0).any() or np.median(depth[depth > 0]) > DIST_M[1]:
                    continue
                world = to_world(W.back_project(depth, *K, stride=4), points[i], yaw)
                if len(world):
                    inside.append(np.mean(np.all(np.abs(world - centre) <= halves[j] + 0.1, axis=1)))
                keep(obs, points[i], yaw, kind="goal", cls=c, obj=f"{name}/{int(s)}", name=names[j][1],
                     px=int(mask.sum()), dist=round(float(np.median(depth[depth > 0])), 2))
                kept += 1
    for i in rng.permutation(len(points))[:RANDOM]:
        yaw = float(rng.uniform(-np.pi, np.pi))
        keep(look(points[i], yaw), points[i], yaw, kind="random", cls=None)
    sim.close()
    # the labels, the camera's position and its heading all have to be right for the object's pixels to land in its annotated box
    share = float(np.mean(inside)) if inside else None
    if share is not None and share < 0.8:
        raise SystemExit(f"GEOMETRY {name}: only {share:.2f} of a goal object's pixels fall in its box")
    (Path(out) / "scenes").mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "scenes" / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"SCENE {name}: {sum(r['kind'] == 'goal' for r in rows)} goal views of {len({r.get('obj') for r in rows} - {None})} objects, "
          f"{RANDOM} random, {len(objs)}/{len(goals)} goals matched, box check {share}", flush=True)


def render_all(out, workers=3):
    names = sorted(p.name[:-len(".basis.glb")] for p in (DATA / "scene_datasets/hm3d_v0.2/train").glob("*/*.basis.glb"))
    names = [n for n in names if (DATA / f"datasets/objectnav/hm3d/v2/train/content/{n}.json.gz").exists()]
    if not names:
        raise SystemExit("no train scenes with episodes")
    done, bad = [], []

    def one(name):
        if len(bad) >= 3 and not done:          # a wrong set-up fails everywhere: do not go through all scenes
            return
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "scene", str(out), name],
                           capture_output=True, text=True)
        lines = (r.stdout + r.stderr).strip().splitlines()
        (bad if r.returncode else done).append(name)
        print("\n".join(lines[-8:]) if r.returncode else next(x for x in lines if x.startswith("SCENE")), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names))
    print(f"RENDERED {len(done)} scenes, failed {len(bad)}: {bad}", flush=True)
    if len(done) < 0.8 * len(names):
        raise SystemExit("RENDERING FAILED in more than a fifth of the scenes")
    with open(Path(out) / "views.jsonl", "w") as f:
        for n in sorted(done):
            f.write((Path(out) / "scenes" / f"{n}.jsonl").read_text())


# --- detection -------------------------------------------------------------------------------------------------------
def detect(out, views, configs):
    """Every (model, prompt set) of `configs` over every view; the images are read once."""
    import cv2
    import torch
    from ultralytics import YOLO

    models, scores, ms = {}, {}, {}
    for m, p in configs:                        # one model object per prompt set: nothing is left over from another set
        models[m, p] = YOLO(WEIGHTS[m]).to("cuda" if torch.cuda.is_available() else "cpu")
        models[m, p].set_classes([q for q, _ in PROMPTS[p]])
        scores[m, p], ms[m, p] = np.zeros((len(views), 2, N), np.float32), 0.0

    def read(v):
        base = str(CACHE / "views" / v["id"])
        return cv2.imread(base + ".png"), cv2.imread(base + "_code.png", cv2.IMREAD_GRAYSCALE)
    with ThreadPoolExecutor(4) as pool:
        for a in range(0, len(views), BATCH):
            part = views[a:a + BATCH]
            data = list(pool.map(read, part))
            for key, model in models.items():
                with torch.no_grad():
                    res = model.predict([im for im, _ in data], conf=CONF, verbose=False)
                for i, r in enumerate(res):
                    b = r.boxes
                    scores[key][a + i] = best_scores(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                                                     PROMPTS[key[1]], data[i][1], part[i]["goal_boxes"])
                    ms[key] += r.speed["inference"]
    (Path(out) / "scores").mkdir(exist_ok=True)
    for (m, p), s in scores.items():
        np.savez_compressed(Path(out) / "scores" / f"{m}-{p}.npz", s=s)
        print(f"DETECTED {m}-{p}: {ms[m, p] / len(views):.1f} ms per image", flush=True)
    return {f"{m}-{p}": s for (m, p), s in scores.items()}


def save_misses(out, views, s, count=60):
    """Goal views the detector in use misses at its own cut, for a check of the labels by eye."""
    import cv2

    missed = [i for i, v in enumerate(views) if v["kind"] == "goal" and s[i, 0, v["cls"]] <= A.CUTS[v["cls"]]]
    (Path(out) / "missed").mkdir(exist_ok=True)
    for i in np.random.default_rng(0).permutation(missed)[:count]:
        v = views[int(i)]
        im = cv2.imread(str(CACHE / "views" / f"{v['id']}.png"))
        for g in v["goal_boxes"]:
            if g[0] == v["cls"]:
                cv2.rectangle(im, tuple(g[1:3]), tuple(g[3:5]), (0, 255, 0), 1)
        cv2.imwrite(str(Path(out) / "missed" / f"{A.CLASSES[v['cls']]}_{v['id']}_{s[int(i), 0, v['cls']]:.2f}.jpg"), im)


def main(out):
    t0 = time.time()
    render_all(out)
    t1 = time.time()
    views = [json.loads(line) for line in open(Path(out) / "views.jsonl")]
    small = detect(out, views, [("S", p) for p in PROMPTS])
    pick = A.pick_prompt(views, {p: small[f"S-{p}"] for p in PROMPTS})
    print("PICKED for L:", pick, flush=True)
    large = detect(out, views, [("L", "current")] + ([("L", pick)] if pick != "current" else []))
    save_misses(out, views, large["L-current"])
    text = A.report(out)
    (Path(out) / "report.md").write_text(text)
    print(text)
    print(f"PROBE DONE render {t1 - t0:.0f} s, detect {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "scene":
        render_scene(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[2])
