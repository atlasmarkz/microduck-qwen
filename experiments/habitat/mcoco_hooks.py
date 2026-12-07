"""Per-episode records for MCoCoNav runs (patched in by mcoco_patch.py), in the same format as conav_hooks.episode_end,
so compare_platforms.py, the scorers and the orchestrator read them unchanged.

Environment: CONAV_EPISODE_LOG (required), CONAV_MAX_EPISODES, CONAV_PLATFORM, CONAV_NUM_AGENTS.

`metrics` are habitat's own measures (SUCCESS within 0.2 m of a goal view point after STOP, SPL against the geodesic
shortest path, DISTANCE_TO_GOAL), as for every other method here. `mcoconav_internal` is what MCoCoNav's own log counts:
an episode succeeds when some robot has the goal class in its predicted map and also in its ground-truth-semantics map
(agent.Find_Goal and agent_GT.Find_Goal), with SPL from the straight-line distance between start and end
(agent.get_spl); an unknown goal label (goal_id + 4 > 24) fails. Both are kept so its paper number can be related to
the standard one.
"""

import json
import os
import shutil
import time

import numpy as np

LOG = os.environ.get("CONAV_EPISODE_LOG", "")
MAX_EPISODES = int(os.environ.get("CONAV_MAX_EPISODES", "0"))
_state = {"start": time.time(), "calls": 0, "episodes": 0}


def vlm_call():
    _state["calls"] += 1


def episode_start(env):
    _state.update(start=time.time(), calls=0)


def _flat(metrics):
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub, v in value.items():
                flat[f"{key}/{sub}"] = float(v) if np.isscalar(v) else None
        else:
            flat[key] = float(value) if np.isscalar(value) else None
    return flat


def episode_end(env, agents, agents_gt, args, count, agg_metrics):
    if not LOG:
        raise SystemExit("CONAV_EPISODE_LOG is not set")
    episode = env.current_episode
    unknown = int(agents[0].goal_id) + 4 > 24
    found = [bool(a.Find_Goal) for a in agents]
    found_gt = [bool(a.Find_Goal) for a in agents_gt] if agents_gt else [None] * len(agents)
    internal_success = (not unknown) and any(f and (g is None or g) for f, g in zip(found, found_gt))
    now = time.time()
    record = {"count": count, "episode_id": str(episode.episode_id), "scene": os.path.basename(episode.scene_id),
              "goal": episode.object_category, "planner": "mcoconav", "num_agents": args.num_agents,
              "steps": int(agents[0].l_step), "assign_calls": _state["calls"], "wall_s": round(now - _state["start"], 1),
              "metrics": _flat(env.get_metrics()),
              "mcoconav_internal": {"success": float(internal_success), "spl": float(agg_metrics.get("SPL") or 0.0),
                                    "unknown_label": unknown, "find_goal": found, "find_goal_gt": found_gt},
              "platform": os.environ.get("CONAV_PLATFORM", "colab")}
    _state["episodes"] += 1
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    # MCoCoNav writes several PNGs per step under {dump_location}/dump; keep its text logs, drop the images
    shutil.rmtree(os.path.join(args.dump_location, "dump"), ignore_errors=True)
    if MAX_EPISODES and _state["episodes"] >= MAX_EPISODES:
        print(f"CONAV_MAX_EPISODES {MAX_EPISODES} reached", flush=True)
        os._exit(0)
