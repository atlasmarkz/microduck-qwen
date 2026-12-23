"""Detector-only probe (experiments/THEORY-TEAM-DECISION.md): labels, camera geometry, cuts and the go/stop rule."""

import ast
import gzip
import json
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

HAB = Path(__file__).resolve().parents[1] / "experiments/habitat"
sys.path.insert(0, str(HAB))
import analyze_detector as A      # noqa: E402
import detector_probe as P        # noqa: E402
import weak_evidence as W         # noqa: E402

TV = A.CLASSES.index("tv_monitor")


class TruthTest(unittest.TestCase):
    def test_codes(self):
        t = P.code_table([(1, "tv"), (2, "tv stand"), (3, "office chair"), (4, "chair cushion"), (5, "unknown"), (6, "monitor"),
                          (7, "sofa set"), (8, "toilet paper")], {1: TV})
        n = P.N
        self.assertEqual(list(t), [2 * n + 1, 1 + TV, 0, n + 1, 0, 2 * n + 1, n + 1 + TV, n + 1 + A.CLASSES.index("sofa"), 0])

    def test_box_labels(self):
        code = np.zeros((100, 100), np.uint8)
        code[10:30, 10:30], code[10:30, 50:70], code[60:90, 60:90] = 1 + TV, P.N + 1 + TV, 2 * P.N + 1
        code[70:72, 10:40] = 1 + TV                                 # a thin object fills little of its own box
        self.assertEqual(P.label_box(code, [10, 10, 30, 30], TV, []), 1)
        self.assertIsNone(P.label_box(code, [50, 10, 70, 30], TV, []))
        self.assertIsNone(P.label_box(code, [60, 60, 90, 90], TV, []))
        self.assertEqual(P.label_box(code, [30, 40, 50, 55], TV, []), 0)
        self.assertEqual(P.label_box(code, [10, 10, 30, 30], 0, []), 0)
        self.assertEqual(P.label_box(code, [10, 66, 40, 76], TV, [[10, 65, 40, 77]]), 1)

    def test_best_scores_and_distractors(self):
        code = np.zeros((100, 100), np.uint8)
        code[10:30, 10:30] = 1 + TV
        boxes = np.array([[10, 10, 30, 30], [40, 40, 60, 60], [40, 40, 60, 61], [11, 10, 30, 30]], float)
        prompts = [("tv", TV), ("mirror", None), ("television", TV)]
        out = P.best_scores(boxes, np.array([0.4, 0.6, 0.7, 0.3]), np.array([0, 0, 1, 2]), prompts, code, [])
        self.assertAlmostEqual(float(out[0, TV]), 0.4, 5)
        self.assertEqual(out[1, TV], 0)                              # the mirror wins on that box
        out = P.best_scores(boxes[:2], np.array([0.4, 0.6]), np.array([0, 0]), prompts, code, [])
        self.assertAlmostEqual(float(out[1, TV]), 0.6, 5)

    def test_every_prompt_set_covers_every_class(self):
        for name, prompts in P.PROMPTS.items():
            self.assertEqual({c for _, c in prompts} - {None}, set(range(P.N)), name)
            self.assertEqual(len({p for p, _ in prompts}), len(prompts), name)


class GeometryTest(unittest.TestCase):
    def test_camera_faces_the_target_and_points_land_on_it(self):
        fx, fy, cx, cy = P.intrinsics()
        self.assertAlmostEqual(np.degrees(2 * np.arctan(P.WIDTH / 2 / fx)), P.HFOV)
        rng = np.random.default_rng(0)
        for _ in range(20):
            pos = rng.uniform(-5, 5, 3)
            target = pos + [*rng.uniform(1, 3, 1), 0.88, *rng.uniform(-3, 3, 1)]
            yaw = P.look_yaw(pos, target)
            forward = np.array([-np.sin(yaw), 0, -np.cos(yaw)])      # habitat: -z turned by yaw about +y
            d = target - pos - [0, 0.88, 0]
            np.testing.assert_allclose(forward, d / np.linalg.norm(d), atol=1e-9)
            np.testing.assert_allclose(P.to_world([[0, 0, np.linalg.norm(d)]], pos, yaw)[0], target, atol=1e-9)
        up = P.to_world([[0, -1, 2]], np.zeros(3), 0.3)[0]           # image up is world up
        self.assertAlmostEqual(up[1], 1.88)

    def test_right_of_the_image_is_right_of_the_robot(self):
        np.testing.assert_allclose(P.to_world([[1, 0, 2]], np.zeros(3), 0.0)[0], [1, 0.88, -2], atol=1e-9)


def write_probe(d, base_hit, new_hit, new_false=0.0, per_class=60, objects=15, new="plain"):
    """Synthetic probe folder: detection rates of the current and the new prompt set per goal view."""
    rng, views = np.random.default_rng(0), []
    for c in range(len(A.CLASSES)):
        for i in range(per_class):
            px = [0] * 6
            px[c] = 900
            views.append({"kind": "goal", "cls": c, "obj": f"{c}/{i % objects}", "scene": f"s{i % 10}", "dist": 1.5 + i % 3,
                          "goal_px": px, "look_px": [0] * 6, "goal_boxes": [], "id": f"g{c}_{i}"})
    views += [{"kind": "random", "cls": None, "scene": f"s{i % 10}", "goal_px": [0] * 6, "look_px": [0] * 6, "goal_boxes": [],
               "id": f"r{i}"} for i in range(400)]
    (Path(d) / "scores").mkdir()
    (Path(d) / "views.jsonl").write_text("".join(json.dumps(v) + "\n" for v in views))

    def scores(hit, false):
        s = np.zeros((len(views), 2, 6), np.float32)
        for i, v in enumerate(views):
            s[i, 1] = 0.05
            if v["cls"] is None:
                s[i, 1] = np.where(rng.random(6) < false, 0.95, 0.05)
            else:
                s[i, 0, v["cls"]] = 0.9 if rng.random() < hit else 0.2
        return s
    sets = {"S-current": scores(base_hit, 0), f"S-{new}": scores(new_hit, 0), "L-current": scores(base_hit, 0.01),
            f"L-{new}": scores(new_hit, new_false)}
    for k, s in sets.items():
        np.savez_compressed(Path(d) / "scores" / f"{k}.npz", s=s)
    return views, sets


class VerdictTest(unittest.TestCase):
    def verdict(self, *a, **k):
        with tempfile.TemporaryDirectory() as d:
            write_probe(d, *a, **k)
            return A.report(d).split("**Verdict**: ")[1]

    def test_go_and_stop(self):
        # weak scores of 0.2 are above every false score, so both sets could lower their cut: make the current one unable to
        with mock.patch.object(A, "CUTS", np.full(6, 0.25)):
            self.assertTrue(self.verdict(0.0, 0.9).startswith("GO"))
        self.assertTrue(self.verdict(0.5, 0.5, new_false=0.3).startswith("STOP"))

    def test_more_false_alarms_do_not_buy_a_go(self):
        # the new set hits everything at 0.9, but raises false alarms at 0.95 in a third of the views
        self.assertTrue(self.verdict(0.5, 1.0, new_false=0.33).startswith("STOP"))

    def test_too_little_data(self):
        self.assertTrue(self.verdict(0.2, 0.9, per_class=30).startswith("NO VERDICT"))
        self.assertTrue(self.verdict(0.2, 0.9, objects=5).startswith("NO VERDICT"))

    def test_cut_allows_exactly_the_given_false_alarms(self):
        x = np.array([0.1, 0.9, 0.5, 0.5, 0.3])
        for k in range(6):
            self.assertLessEqual((x > A.cut_for(x, k)).sum(), k)
        self.assertEqual(A.cut_for(x, 1), 0.5)

    def test_weights_are_the_pilot_timeouts(self):
        self.assertEqual(list(A.timeout_counts()), [14, 3, 5, 12, 23, 3])

    def test_pick_prefers_the_better_set_and_the_first_on_a_tie(self):
        with tempfile.TemporaryDirectory() as d:
            views, s = write_probe(d, 0.3, 0.9)
        hide = {k: np.where(v == np.float32(0.2), 0, v) for k, v in s.items()}
        self.assertEqual(A.pick_prompt(views, {"current": hide["S-current"], "plain": hide["S-plain"]}), "plain")
        self.assertEqual(A.pick_prompt(views, {"current": hide["S-plain"], "plain": hide["S-plain"]}), "current")


class FakeSim:
    """Two boxes in an empty world, rendered by ray casting (camera looks along -z, turned by yaw about +y)."""
    BOXES = [(3, "tv", [4.0, 1.0, 0.0], [0.3, 0.3, 0.3]), (7, "cabinet", [0.0, 1.0, 5.0], [0.4, 0.8, 0.4])]

    def __init__(self, camera=0.88):
        self.camera, self.rng, self.state = camera, np.random.default_rng(0), None
        self.pathfinder = types.SimpleNamespace(seed=lambda s: None, get_random_navigable_point=lambda: np.array(
            [self.rng.uniform(-6, 6), 0.0, self.rng.uniform(-6, 6)]))
        self.semantic_scene = types.SimpleNamespace(objects=[types.SimpleNamespace(
            id=f"{n}_{s}", semantic_id=s, category=types.SimpleNamespace(name=lambda n=n: n),
            aabb=types.SimpleNamespace(center=c, sizes=2 * np.array(h))) for s, n, c, h in self.BOXES])

    def get_agent(self, i):
        return types.SimpleNamespace(set_state=lambda s: setattr(self, "state", s))

    def close(self):
        pass

    def get_sensor_observations(self):
        yaw, eye = self.state.rotation, np.asarray(self.state.position, float) + [0, self.camera, 0]
        t = np.tan(np.radians(79.0 / 2))
        x = (np.arange(640) + 0.5 - 320) / 320 * t
        y = -(np.arange(480) + 0.5 - 240) / 320 * t
        X, Y = np.meshgrid(x, y)
        ray = np.stack([X * np.cos(yaw) - np.sin(yaw), Y, -X * np.sin(yaw) - np.cos(yaw)], axis=-1)
        depth, sem = np.zeros((480, 640)), np.zeros((480, 640), np.uint32)
        for s, _, c, h in self.BOXES:
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (np.array(c) - h - eye) / ray, (np.array(c) + h - eye) / ray
            near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            hit = (near < far) & (near > 0) & ((depth == 0) | (near < depth))
            depth[hit], sem[hit] = near[hit], s
        return {"rgb": np.dstack([sem * 10, sem, sem, sem]).astype(np.uint8), "depth": depth, "semantic": sem}


class RenderTest(unittest.TestCase):
    def render(self, camera=0.88, goal=(4.0, 1.0, 0.0)):
        saved = {}
        hs = types.ModuleType("habitat_sim")
        hs.AgentState = types.SimpleNamespace
        common = types.ModuleType("habitat_sim.utils.common")
        common.quat_from_angle_axis = lambda yaw, axis: yaw
        cv2 = types.SimpleNamespace(imwrite=lambda path, im: saved.__setitem__(Path(path).stem, im))
        with tempfile.TemporaryDirectory() as d:
            mesh = Path(d) / "scene_datasets/hm3d_v0.2/train/00001-abc/abc.basis.glb"
            mesh.parent.mkdir(parents=True)
            mesh.touch()
            ep = Path(d) / "datasets/objectnav/hm3d/v2/train/content/abc.json.gz"
            ep.parent.mkdir(parents=True)
            with gzip.open(ep, "wt") as f:
                json.dump({"goals_by_category": {"abc.basis.glb_tv_monitor": [{"position": goal}]}}, f)
            with mock.patch.dict(sys.modules, {"cv2": cv2, "habitat_sim": hs, "habitat_sim.utils": types.ModuleType("u"),
                                               "habitat_sim.utils.common": common}), \
                    mock.patch.object(P, "DATA", Path(d)), mock.patch.object(P, "CACHE", Path(d) / "cache"), \
                    mock.patch.object(P, "make_sim", lambda mesh: FakeSim(camera)):
                P.render_scene(d, "abc")
            return [json.loads(x) for x in (Path(d) / "scenes/abc.jsonl").read_text().splitlines()], saved

    def test_one_scene(self):
        rows, saved = self.render()
        goal = [r for r in rows if r["kind"] == "goal"]
        self.assertEqual((len(goal), len(rows) - len(goal)), (P.VIEWS, P.RANDOM))
        self.assertEqual(len(saved), 2 * len(rows))
        self.assertGreater(np.ptp([r["dist"] for r in goal]), 2.0)       # spread over distance
        for r in goal:
            self.assertEqual((r["cls"], r["name"]), (TV, "tv"))
            self.assertGreaterEqual(r["px"], P.MIN_PX)
            self.assertEqual(r["px"], r["goal_px"][TV])
            code = saved[r["id"] + "_code"]
            self.assertEqual(P.label_box(code, r["goal_boxes"][0][1:5], TV, []), 1)
            rgb = saved[r["id"]][code == 1 + TV]                         # BGR on disk: red (30) is the last channel
            self.assertEqual(rgb[0].tolist(), [3, 3, 30])
        self.assertTrue(any(r["goal_px"][TV] == 0 for r in rows))        # negatives exist

    def test_unmatched_goals_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "GOALS"):
            self.render(goal=(4.0, 0.0, 1.0))

    def test_a_wrong_camera_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "GEOMETRY"):
            self.render(camera=0.0)                                  # the pilot's own 0.88 m mistake


class DetectTest(unittest.TestCase):
    def test_detect_loop_with_a_fake_model(self):
        """Batches, box labels and the file layout, with cv2, torch and ultralytics replaced."""
        class Arr(np.ndarray):
            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        class Yolo:
            def __init__(self, weights):
                pass

            def to(self, device):
                return self

            def set_classes(self, names):
                self.names = names

            def predict(self, images, conf, verbose):
                k = next(i for i, n in enumerate(self.names) if n.startswith("tv"))
                a = lambda x: np.array(x, float).view(Arr)     # noqa: E731
                return [types.SimpleNamespace(speed={"inference": 1.0}, boxes=types.SimpleNamespace(
                    xyxy=a([[10, 10, 30, 30]]), conf=a([im[0, 0, 0] / 100]), cls=a([k]))) for im in images]

        def imread(path, flag=None):
            i = int(Path(path).stem.split("_")[1])
            if path.endswith("_code.png"):
                code = np.zeros((40, 40), np.uint8)
                code[10:30, 10:30] = 1 + TV if i % 2 == 0 else 0
                return code
            return np.full((40, 40, 3), i, np.uint8)
        views = [{"id": f"s_{i:04d}", "goal_boxes": []} for i in range(20)]
        cv2 = types.SimpleNamespace(imread=imread, IMREAD_GRAYSCALE=0)
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), no_grad=mock.MagicMock)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(
                sys.modules, {"cv2": cv2, "torch": torch, "ultralytics": types.SimpleNamespace(YOLO=Yolo)}):
            P.detect(d, views, [("S", "current"), ("S", "plain")])
            for p in ("current", "plain"):
                s = np.load(Path(d) / "scores" / f"S-{p}.npz")["s"]
                np.testing.assert_allclose(s[::2, 0, TV], np.arange(0, 20, 2) / 100, atol=1e-6)
                np.testing.assert_allclose(s[1::2, 1, TV], np.arange(1, 20, 2) / 100, atol=1e-6)
                self.assertEqual(s[:, :, :TV].max(), 0)


class CloudTest(unittest.TestCase):
    def test_runs_on_the_simulator_environments_python(self):
        for f in ("detector_probe.py", "analyze_detector.py", "conav_hooks.py", "weak_evidence.py"):
            ast.parse((HAB / f).read_text(encoding="utf-8"), feature_version=(3, 8))

    def test_job_uses_train_scenes(self):
        import kaggle_launch as K
        a = types.SimpleNamespace(name="p", mode="detprobe", deadline_h=2, split="val", agents=2, P=2, planner="vlm", scenes=None,
                                  max_episodes=None, env=[], dev_scenes=40, dev_per_scene=4, score_h=2.0, dev_skip=0, dev_exclude=None)
        with mock.patch.object(K, "git", return_value="abc"):
            job = K.make_job(a, "kaggle", "/kaggle/working")
        self.assertEqual((job["mode"], job["run"]["split"]), ("detprobe", "dev"))


if __name__ == "__main__":
    unittest.main()
