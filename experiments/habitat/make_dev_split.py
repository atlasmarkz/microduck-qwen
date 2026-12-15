"""Build the CoVer-Nav development split from HM3D v2 ObjectNav TRAIN episodes (never val).

    python experiments/habitat/make_dev_split.py PER_SCENE [SEED]

For every train scene whose mesh is present under scene_datasets/hm3d_v0.2/train/, PER_SCENE episodes are drawn
with a fixed seed and written as the split "dev" (datasets/objectnav/hm3d/v2/dev/dev.json.gz + content/), so
Co-NavGPT2 runs it like any split (conav_run.sh / conav_par.sh with split "dev"). The chosen episode ids are printed
and saved in dev/episodes.txt.
"""

import gzip
import json
import os
import random
import sys
from pathlib import Path

root = Path(os.environ.get("HABITAT_DATA", "/content/data"))
episodes_root = root / "datasets/objectnav/hm3d/v2"
per_scene, seed = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
present = sorted(p.parent.name.split("-", 1)[1] for p in (root / "scene_datasets/hm3d_v0.2/train").glob("*/*.basis.glb"))
if not present:
    raise SystemExit("no train scenes present")
# a later pilot batch must not repeat a scene of an earlier one: DEV_EXCLUDE names a file of scene names (repo-relative)
exclude = os.environ.get("DEV_EXCLUDE")
if exclude:
    repo = Path(__file__).resolve().parents[2]
    taken = set((repo / exclude).read_text().split())
    if taken & set(present):
        raise SystemExit(f"DEV SPLIT OVERLAP with {exclude}: {sorted(taken & set(present))}")
    print(f"DEV SPLIT disjoint from {exclude} ({len(taken)} scenes)")

dev = episodes_root / "dev"
(dev / "content").mkdir(parents=True, exist_ok=True)
top = json.load(gzip.open(episodes_root / "train/train.json.gz", "rt"))
top["episodes"] = []
json.dump(top, gzip.open(dev / "dev.json.gz", "wt"))

rng = random.Random(seed)
chosen = []
for scene in present:
    src = episodes_root / f"train/content/{scene}.json.gz"
    if not src.exists():
        print("no train episodes for", scene)
        continue
    data = json.load(gzip.open(src, "rt"))
    eps = sorted(data["episodes"], key=lambda e: str(e["episode_id"]))
    data["episodes"] = rng.sample(eps, min(per_scene, len(eps)))
    json.dump(data, gzip.open(dev / f"content/{scene}.json.gz", "wt"))
    chosen += [f"{scene} {e['episode_id']} {e['object_category']}" for e in data["episodes"]]
(dev / "episodes.txt").write_text("\n".join(chosen) + "\n")
print(f"DEV SPLIT {len(chosen)} episodes from {len(present)} train scenes (seed {seed})")
