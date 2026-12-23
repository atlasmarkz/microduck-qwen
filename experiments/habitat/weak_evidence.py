"""Weak-evidence diagnostic (experiments/PLAN-WEAK-EVIDENCE.md): geometry used by conav_hooks.raw_detections. Numpy only."""

import numpy as np

CONF_MIN = 0.1                      # Co-NavGPT2's own detector floor
STRIDE = 8                          # every 8th pixel in both directions; one sample stands for 64 pixels
SLACK_M = 0.05


def back_project(depth, fx, fy, cx, cy, stride=STRIDE):
    """Camera-frame points (x right, y down, z forward) of the valid pixels of a subsampled depth image."""
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = np.asarray(depth, float)[v, u]
    ok = z > 0
    u, v, z = u[ok], v[ok], z[ok]
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)


def visible_goal(world, centre, half, goal_idx, stride=STRIDE):
    """(pixels, index) of the goal object with the largest visible area. A point belongs to the smallest box holding it,
    so a cushion on a sofa or a wall behind a TV does not count as the larger object."""
    goal_idx = np.asarray(sorted(set(goal_idx)), int)
    if not len(world) or not len(goal_idx):
        return 0, None
    in_goal = np.zeros(len(world), bool)
    for j in goal_idx:
        in_goal |= np.all(np.abs(world - centre[j]) <= half[j] + SLACK_M, axis=1)
    pts = world[in_goal]
    if not len(pts):
        return 0, None
    inside = np.all(np.abs(pts[:, None] - centre[None]) <= half[None] + SLACK_M, axis=2)
    owner = np.argmin(np.where(inside, np.prod(2 * half, axis=1)[None], np.inf), axis=1)
    counts = np.array([(owner == j).sum() for j in goal_idx])
    if not counts.max():
        return 0, None
    return int(counts.max()) * stride * stride, int(goal_idx[np.argmax(counts)])


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def rival(i, xyxy, conf, cls):
    """Highest confidence of another class on the same box (IoU >= 0.5): the detector's own doubt."""
    c = [float(conf[j]) for j in range(len(conf)) if cls[j] != cls[i] and iou(xyxy[i], xyxy[j]) >= 0.5]
    return round(max(c), 4) if c else None
