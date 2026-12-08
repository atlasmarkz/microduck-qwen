"""Which episodes a run skips (shared by conav_hooks for Co-NavGPT2 and mcoco_hooks for MCoCoNav).

- CONAV_ONLY=FILE: run only the listed episodes (a matched subset, e.g. subsets/val-100-seed0.txt).
- CONAV_SKIP_DONE=FILE: skip episodes an interrupted run already finished (resume).
Files hold "scene.basis.glb/episode_id" lines (habitat's per-scene episode index); lines starting with # are comments.
Relative paths are taken from this repository's root. A skipped episode is reset past (no steps, no record), so the
behaviour on the episodes that do run is unchanged.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sets = {}


def keys(path):
    if path not in _sets:
        full = path if os.path.isabs(path) else os.path.join(ROOT, path)
        _sets[path] = {line.strip() for line in open(full) if line.strip() and not line.startswith("#")}
    return _sets[path]


def key(episode):
    return f"{os.path.basename(episode.scene_id)}/{episode.episode_id}"


def skip(episode):
    only, done = os.environ.get("CONAV_ONLY", ""), os.environ.get("CONAV_SKIP_DONE", "")
    k = key(episode)
    return bool((only and k not in keys(only)) or (done and k in keys(done)))
