"""Weak-evidence gate (experiments/PLAN-WEAK-EVIDENCE.md): logger geometry, commit rule, preregistered verdicts."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/habitat"))
import analyze_weak as A          # noqa: E402
import conav_hooks as H           # noqa: E402
import weak_evidence as W         # noqa: E402


def box(conf, true, c=(0.0, 0.0, 0.0)):
    return {"conf": conf, "c": list(c), "is_goal": true, "on_target": 0.0}


def frame(step, boxes, key="s0/0", robot=0, pos=(2.0, 0.9, 0.0), px=0):
    return {"key": key, "goal": "chair", "robot": robot, "step": step, "pos": list(pos), "sem": True, "goal_px": px, "boxes": boxes}


def episode(success, steps, goal="chair"):
    return {"goal": goal, "steps": steps, "metrics": {"success": float(success)}}


class LoggerTest(unittest.TestCase):
    """A wall 3 m in front of a robot turned by `yaw`, the goal box on it: seen, and placed at its true world position."""

    def log(self, yaw, blocked=False):
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])            # habitat: camera looks along -z
        start = np.array([1.0, 0.2, -4.0])
        cam_pos = start + [0, H.CAMERA_HEIGHT_M, 0]
        target = cam_pos + R @ [0, 0, -3.0]
        aj, flip = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]), np.diag([1.0, -1, -1])
        T = np.eye(4)
        T[:3, :3] = aj @ R.T @ R @ flip                              # as VLM_Agent.get_transform_matrix at the start pose
        depth = np.full((480, 640), 1.0 if blocked else 3.0)
        mask = np.zeros((1, 480, 640), bool)
        mask[0, 220:260, 300:340] = True
        agent = types.SimpleNamespace(agent_id=0, goal_id=4, l_step=7, init_sim_rotation=R, init_agent_position=start,
                                      camera_K=types.SimpleNamespace(fx=388.0, fy=388.0, cx=320.0, cy=240.0))
        det = types.SimpleNamespace(xyxy=np.array([[300, 220, 340, 260.0]]), confidence=np.array([0.3]), class_id=np.array([4]), mask=mask)
        old = dict(H._gt), dict(H._sem), H.WEAK_DIR
        with tempfile.TemporaryDirectory() as d:
            try:
                H.WEAK_DIR = d
                H._gt.update(tree=None, episode={"scene": "s", "episode_id": "0", "goal": "tv_monitor"}, weak_errors=0)
                H._sem.update(ok=True, ids=["tv_1"], cats=["tv"], centre=target[None], half=np.full((1, 3), 0.4),
                              volume=np.array([0.512]), goal_ids=["tv_1"])
                H.raw_detections(agent, det, depth, T)
                self.assertEqual(H._gt["weak_errors"], 0)
                return json.loads(Path(d, "frames.jsonl").read_text()), target
            finally:
                H._gt.clear(), H._gt.update(old[0]), H._sem.clear(), H._sem.update(old[1])
                H.WEAK_DIR = old[2]

    def test_seen_and_placed(self):
        for yaw in (0.0, 1.1, -2.5):
            r, target = self.log(yaw)
            self.assertGreater(r["goal_px"], A.IN_VIEW_PX)
            np.testing.assert_allclose(r["boxes"][0]["c"], target, atol=0.03)
            self.assertTrue(r["boxes"][0]["is_goal"])

    def test_occluded_goal_is_not_in_view(self):
        r, _ = self.log(0.4, blocked=True)
        self.assertEqual(r["goal_px"], 0)
        self.assertFalse(r["boxes"][0]["is_goal"])

    def test_smaller_object_owns_its_pixels(self):
        centre, half = np.zeros((2, 3)), np.array([[1.0, 1, 1], [0.2, 0.2, 0.2]])
        self.assertEqual(W.visible_goal(np.zeros((5, 3)), centre, half, [0]), (0, None))
        self.assertEqual(W.visible_goal(np.full((5, 3), 0.5), centre, half, [0]), (5 * 64, 0))

    def test_rival_needs_the_same_box(self):
        xy = np.array([[0, 0, 10, 10.0], [0, 0, 10, 9.0], [50, 50, 60, 60.0]])
        self.assertEqual(W.rival(0, xy, np.array([0.3, 0.6, 0.9]), np.array([1, 5, 5])), 0.6)


class SemanticAxesTest(unittest.TestCase):
    def test_axes_do_not_depend_on_the_view_points(self):
        """One view point happens to lie next to where another axis map would put the box (pilot, 53 of 320 episodes)."""
        obj = types.SimpleNamespace(id="tv_3", category=types.SimpleNamespace(name=lambda: "tv"),
                                    aabb=types.SimpleNamespace(center=[4.0, 1.0, 0.0], sizes=[0.6, 0.6, 0.6]))
        vp = types.SimpleNamespace(agent_state=types.SimpleNamespace(position=[4.0, 0.0, 0.9]))
        env = types.SimpleNamespace(sim=types.SimpleNamespace(semantic_annotations=lambda: types.SimpleNamespace(objects=[obj])),
                                    current_episode=types.SimpleNamespace(goals=[types.SimpleNamespace(position=[4.0, 1.0, 0.0], view_points=[vp])]))
        old = dict(H._sem)
        try:
            H._semantic_start(env)
            self.assertTrue(H._sem["ok"])
            np.testing.assert_allclose(H._sem["centre"][0], [4.0, 1.0, 0.0])
        finally:
            H._sem.clear(), H._sem.update(old)


class CommitTest(unittest.TestCase):
    def test_zero_weight_is_the_confidence_threshold(self):
        f = [frame(i, [box(c, True)], pos=(2 * np.cos(i), 0.9, 2 * np.sin(i))) for i, c in enumerate((0.3, 0.6, 0.5))]
        s = [a for a, _ in A.events(f, 0.0)]
        np.testing.assert_allclose(1 - np.exp(-np.array(s)), [0.3, 0.6, 0.6])

    def test_only_new_views_add(self):
        same = A.events([frame(i, [box(0.5, True)]) for i in range(5)], 1.0)
        self.assertAlmostEqual(same[-1][0], same[0][0])
        two = A.events([frame(0, [box(0.5, True)]), frame(1, [box(0.5, True)], robot=1)], 1.0)
        self.assertAlmostEqual(two[-1][0], 2 * two[0][0])


class VerdictTest(unittest.TestCase):
    def data(self, weak_share, px, n=40):
        eps, fr = {}, {}
        for i in range(n):
            k = f"s{i}/0"
            eps[k] = episode(False, 500)
            fr[k] = [frame(0, [box(0.3, True)] if i < weak_share * n else [], key=k, px=px)]
        return eps, fr

    def test_rule_a_bands(self):
        for share, px, text in ((0.5, 700, "PASS"), (0.3, 700, "decide with the user"), (0.1, 700, "replace the detector"),
                                (0.1, 0, "exploration")):
            self.assertIn(text, A.report(*self.data(share, px)).split("**Rule A**")[1].split("**Rule B**")[0])
        self.assertIn("INSUFFICIENT", A.report(*self.data(0.5, 700, n=10)))

    def test_rule_b_separates_accumulation_from_a_threshold(self):
        eps, multi, single = {}, {}, {}
        for i in range(60):            # a strong false box in one view first, the goal weak but from many views
            k = f"s{i}/0"
            eps[k] = episode(False, 500)
            false = frame(0, [box(0.7, False, (9, 0, 9))], key=k)
            views = [frame(j + 1, [box(0.6, True)], key=k, pos=(2 * np.cos(j), 0.9, 2 * np.sin(j))) for j in range(6)]
            multi[k], single[k] = [false] + views, [false]
        self.assertGreater(A.rule_b(eps, multi)["diff"], 0.9)
        self.assertEqual(A.rule_b(eps, single)["diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
