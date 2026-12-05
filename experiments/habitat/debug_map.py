"""Map/planning debug for one episode without the planner: reset, observe, print map statistics, save a map image.

    python experiments/habitat/debug_map.py --split val_mini --index 7 --out /content/runs/debug
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from microduck_qwen import habitat_agent as h  # noqa: E402


class NoDetector:
    calls = 0

    def __call__(self, rgb, goal):
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val_mini")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("/content/runs/debug"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sim = h.Sim(7951, args.split)
    try:
        ep = h.Episode(sim, NoDetector(), args.index, args.out)
        from PIL import Image
        Image.fromarray(ep.obs["rgb"]).save(args.out / f"rgb-{args.index}.jpg")
        d = ep.obs["depth"]
        print("depth min/median/max", float(d.min()), float(np.median(d)), float(d.max()))
        for k in range(4):
            x, y, yaw = h.pose(ep.obs)
            g = ep.map.grid
            field, _, passable = ep.map.costs(x, y)
            fr = ep.map.frontiers(passable)
            reach = np.isfinite(field) & passable
            print(f"look {k}: pose ({x:.2f},{y:.2f},{np.degrees(yaw):.0f}) free {int((g == h.FREE).sum())} "
                  f"occ {int((g == h.OCCUPIED).sum())} passable {int(passable.sum())} reachable {int(reach.sum())} "
                  f"frontier-goal cells {int(fr.sum())} reachable goals {int((fr & np.isfinite(field)).sum())}")
            win = ep.map.last_window
            img = np.zeros(g[win].shape + (3,), np.uint8)
            img[g[win] == h.FREE] = (200, 200, 200)
            img[g[win] == h.OCCUPIED] = (0, 0, 0)
            img[passable[win]] = (120, 200, 120)
            img[reach[win]] = (60, 160, 60)
            img[fr[win]] = (220, 60, 60)
            i0, j0 = ep.map.index(x, y)
            img[max(i0 - win[0].start - 2, 0):i0 - win[0].start + 3, max(j0 - win[1].start - 2, 0):j0 - win[1].start + 3] = (40, 40, 255)
            Image.fromarray(np.kron(img, np.ones((3, 3, 1), np.uint8))).save(args.out / f"map-{args.index}-{k}.png")
            for _ in range(3):
                ep.act("turn_left")
    finally:
        sim.close()
    print("DEBUG DONE")


if __name__ == "__main__":
    main()
