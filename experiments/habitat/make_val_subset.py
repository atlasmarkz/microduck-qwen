"""Draw the matched HM3D v0.2 val subset used where a full val run is too expensive (MCoCoNav: ~32 min per episode).

    python experiments/habitat/make_val_subset.py RECORDS_GLOB N SEED > experiments/habitat/subsets/val-N-seedS.txt

Stratified by goal category in proportion to the full val (largest remainder rounding), uniformly random within each
category with a fixed seed. Only the episode list (scene, habitat's per-scene episode index, goal) is read from the
records, never an outcome, so the subset does not depend on how any method did. Lines: "scene.basis.glb/episode_id";
lines starting with # are comments.
"""

import collections
import glob
import json
import random
import sys

pattern, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
episodes = {}
for path in sorted(glob.glob(pattern)):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        episodes[f"{r['scene']}/{r['episode_id']}"] = r["goal"]
by_goal = collections.defaultdict(list)
for key, goal in sorted(episodes.items()):
    by_goal[goal].append(key)
total = len(episodes)
quota = {g: n * len(v) / total for g, v in by_goal.items()}
take = {g: int(q) for g, q in quota.items()}
for g in sorted(quota, key=lambda g: -(quota[g] - take[g]))[: n - sum(take.values())]:
    take[g] += 1
rng = random.Random(seed)
chosen = sorted(k for g in sorted(by_goal) for k in rng.sample(by_goal[g], take[g]))
print(f"# HM3D v0.2 val subset: {n} of {total} episodes, stratified by goal, seed {seed}")
print("# per goal: " + ", ".join(f"{g} {take[g]}/{len(by_goal[g])}" for g in sorted(by_goal)))
print(f"# scenes: {len({k.split('/')[0] for k in chosen})}")
print("\n".join(chosen))
