"""Cross-platform check: the same episodes run on Colab and on another platform (Kaggle, Modal) must have identical
outcomes before that platform's runs enter any table.

    python experiments/habitat/compare_platforms.py REFERENCE_DIR OTHER_DIR

Each directory holds episodes.jsonl files (searched recursively, e.g. runs/habitat/val-qwen-k2/*.jsonl backed up from
Colab, runs/kaggle/<fetch>/<name>/run/part-*/episodes.jsonl). Episodes are matched on (scene, episode_id); an episode
matches when success, SPL, steps, VLM assignment calls and distance to goal (to 1e-3 m) are all equal. Exit code 0 only
if every episode of OTHER_DIR is in REFERENCE_DIR and all match.
"""

import json
from pathlib import Path
import sys


def load(root):
    eps = {}
    for f in Path(root).rglob("*.jsonl"):
        for line in f.open(encoding="utf-8"):
            e = json.loads(line)
            if "episode_id" in e and "scene" in e:
                eps[(e["scene"], e["episode_id"])] = e
    return eps


def key(e):
    m = e["metrics"]
    return (m.get("success"), round(m.get("spl") or 0.0, 4), e["steps"], e.get("assign_calls"),
            round(m.get("distance_to_goal") or 0.0, 3))


def main():
    ref, other = load(sys.argv[1]), load(sys.argv[2])
    if not other:
        raise SystemExit("no episodes in " + sys.argv[2])
    same = 0
    for k in sorted(other):
        o = other[k]
        r = ref.get(k)
        if r is None:
            print("MISSING in reference", k)
            continue
        ok = key(r) == key(o)
        same += ok
        print("MATCH" if ok else "DIFF ", k[0][:24], k[1], "ref", key(r), "other", key(o),
              f"wall {r['wall_s']:.0f}s vs {o['wall_s']:.0f}s", o.get("platform", "?"))
    print(f"PLATFORM CHECK {same}/{len(other)} identical")
    sys.exit(0 if same == len(other) else 1)


if __name__ == "__main__":
    main()
