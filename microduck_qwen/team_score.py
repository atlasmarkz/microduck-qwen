"""Team metrics of the multi-MicroDuck benchmark (MULTIAGENT-DESIGN.md section 4), from the benchmarks' own code.

- Team SR: the team's declaration (the first duck to stop) is a find success under the habitat ObjectNav viewpoint rule
  (`bench_score`), on episodes with d* >= 1 m (AMENDMENT-1).
- Team SPL: the standard geodesic SPL (Anderson et al. 2018) of the duck whose declaration succeeded, else 0.
  (MCoCoNav's `get_spl` uses Euclidean start-to-current distance and a max over agents; not used, see below.)
- MSPL (DM3-Nav; HM3D-M3 `benchmark/metrics.py`): SR * d* / max(d*, max_j L_j), with d* the oracle team makespan, here
  the shortest geodesic from any duck's start to the success region (one target).
- DTG of the declaring duck, makespan (simulation time to the declaration), first sighting (simulation time of the
  first explore that found the target colour), exploration redundancy (overlap of the ducks' visited 0.25 m cells),
  duck-duck and scene contact steps, VLM calls and queue time.
- SoftSPL (habitat's SOFT_SPL): progress (1 - final DTG / start distance, floored at 0) times the path efficiency
  d* / max(d*, path), of the declaring duck, or of the duck with the most progress when nobody declared; 0 after a fall.
- SCT (Yokoyama et al. 2021, success weighted by completion time): SR * C* / max(C*, makespan), with C* = team d* /
  V_REF_MPS, the time the team's shortest route takes at the duck's cruising speed.
- Messages: what the team's coordination exchanged (positions, claims, hypotheses; Coordinator.messages).
- Sighting-to-declaration time: makespan minus the first sighting (search vs. confirm-and-approach), successes only.

    python -m microduck_qwen.team_score RUN_DIR [...] --out scores.jsonl
"""

import argparse
import json
import math
from pathlib import Path

from .bench_score import OBJECTNAV_MIN_DSTAR_M, ScoringMap, load_states, path_length, score_episode

REDUNDANCY_CELL_M = 0.25
# Cruising speed of a MicroDuck for SCT's ideal completion time: the 95th percentile of 1 s trunk speeds over 120
# development trajectories (dev rounds 3-6, ~137k windows; median 0.10 m/s). The navigator's commands (0.30-0.40) are
# policy inputs, not speeds.
V_REF_MPS = 0.12


def visited_cells(rows):
    return {(int(x // REDUNDANCY_CELL_M), int(y // REDUNDANCY_CELL_M)) for _, x, y, _ in rows}


def score_team(team_dir, scene):
    team = json.loads((team_dir / "team.json").read_text(encoding="utf-8"))
    smap = ScoringMap(scene)
    ducks = team["ducks"]
    per, cells = [], []
    for index in range(ducks):
        episode = json.loads((team_dir / f"duck-{index}" / "episode.json").read_text(encoding="utf-8"))
        states = load_states(team_dir / f"duck-{index}-states.jsonl")
        record = score_episode(episode, scene, team["homes"][index], smap, states)
        steps = [s for s in episode.get("steps", []) if s.get("memory")]
        t0 = steps[0]["sim_time"] if steps else None
        rows = [r for r in states if t0 is None or r[0] >= t0 - 1e-6]
        cells.append(visited_cells(rows))
        # First sighting: the explore that found the colour has returned by the next decision's resting pose.
        found = [k for k, s in enumerate(steps) if (s.get("execution") or {}).get("found")]
        sighting = steps[found[0] + 1]["sim_time"] if found and found[0] + 1 < len(steps) else None
        record.update(duck=index, path_m=round(path_length(rows), 3),
                      first_sighting_sim=None if sighting is None else round(sighting, 2),
                      queue_s=round(sum((s.get("prediction") or {}).get("queue_s") or 0.0 for s in steps), 2),
                      start_sim=t0, error=episode.get("error"))
        per.append(record)
    declaration = team.get("declaration")
    d_stars = [r["d_star_m"] for r in per if r.get("d_star_m") is not None]
    team_d_star = min(d_stars) if d_stars else None
    if declaration is not None:
        who = per[declaration["duck"]]
        # A fall fails the episode (PROTOCOL.md section 2); a fallen duck stops the shared simulator for the team.
        success = bool(who.get("find_success")) and who.get("terminal") is not None and not who.get("fallen")             and not team.get("fell")
        dtg = who.get("viewpoint_dtg_m")
        episode = json.loads((team_dir / f"duck-{declaration['duck']}" / "episode.json").read_text(encoding="utf-8"))
        stop_step = [s for s in episode["steps"] if s.get("memory")][-1]
        makespan = stop_step["sim_time"] - min(r["start_sim"] for r in per if r["start_sim"] is not None)
    else:
        success, dtg, makespan = False, min((r.get("viewpoint_dtg_m") for r in per if r.get("viewpoint_dtg_m") is not None),
                                            default=None), None
    objectnav = team_d_star is not None and team_d_star >= OBJECTNAV_MIN_DSTAR_M
    lengths = [r["path_m"] for r in per]
    # Standard SPL (Anderson et al. 2018) of the duck whose declaration succeeded, with geodesic d*. MCoCoNav's code
    # instead takes the max over agents of Euclidean(start, current position) / path length, which credits agents
    # that never reached the goal; that variant is not used.
    team_spl = 0.0
    if success:
        who = per[declaration["duck"]]
        team_spl = who["d_star_m"] / max(who["path_m"], who["d_star_m"]) if who.get("d_star_m") else 0.0
    mspl = team_d_star / max(team_d_star, max(lengths)) if success and team_d_star else 0.0
    def soft(r):
        d0, d1 = r.get("d_star_m"), r.get("viewpoint_dtg_m")
        if not d0 or d1 is None:
            return 0.0
        return max(0.0, 1.0 - d1 / d0) * d0 / max(d0, r["path_m"])
    if team.get("fell"):
        soft_spl = 0.0
    elif declaration is not None:
        soft_spl = soft(per[declaration["duck"]])
    else:
        soft_spl = max((soft(r) for r in per), default=0.0)
    ideal_s = team_d_star / V_REF_MPS if team_d_star else None
    sct = ideal_s / max(ideal_s, makespan) if success and ideal_s and makespan else 0.0
    union = set().union(*cells) if cells else set()
    redundancy = (sum(len(c) for c in cells) - len(union)) / len(union) if union and ducks > 1 else 0.0
    sightings = [r["first_sighting_sim"] - r["start_sim"] for r in per if r["first_sighting_sim"] is not None]
    first_sighting = min(sightings) if sightings else None
    sighting_to_declare = (makespan - first_sighting if success and makespan is not None and first_sighting is not None
                           else None)
    stats = team.get("collection_stats") or {}
    return {"ducks": ducks, "arm": team["arm"], "color": team["color"], "group": "objectnav" if objectnav else "short",
            "success": success, "team_spl": round(team_spl, 4), "mspl": round(mspl, 4),
            "soft_spl": round(soft_spl, 4), "sct": round(sct, 4),
            "messages": (team.get("coordination") or {}).get("messages"),
            "sighting_to_declare_sim_s": None if sighting_to_declare is None else round(sighting_to_declare, 2),
            "dtg_m": None if dtg is None else round(dtg, 3), "d_star_m": team_d_star,
            "makespan_sim_s": None if makespan is None else round(makespan, 2),
            "first_sighting_sim_s": None if first_sighting is None else round(first_sighting, 2),
            "redundancy": round(redundancy, 4), "path_m": lengths, "max_path_m": max(lengths),
            "duck_duck_contact_steps": stats.get("duck_duck_contact_steps"),
            "scene_contact_steps": stats.get("steps_with_scene_contact"),
            "duck_scene_contact_steps": stats.get("duck_scene_contact_steps"),
            "min_duck_distance_m": stats.get("minimum_duck_distance_m"),
            "vlm_calls": sum(r.get("vlm_calls") or 0 for r in per), "queue_s": round(sum(r["queue_s"] for r in per), 2),
            "declaring_duck": None if declaration is None else declaration["duck"], "fell": bool(team.get("fell")),
            "wall_s": team.get("wall_s"),
            "per_duck": [{k: r.get(k) for k in ("duck", "find_success", "terminal", "d_star_m", "path_m", "viewpoint_dtg_m",
                                                  "first_sighting_sim", "queue_s", "error")} for r in per]}


def score_run(run_dir):
    run_dir = Path(run_dir)
    out = []
    for seed_dir in sorted(run_dir.glob("seed-*")):
        team_dir = seed_dir / "team"
        if not (team_dir / "team.json").exists():
            continue
        scene = json.loads(next(seed_dir.glob("simulator-*.scene.json")).read_text(encoding="utf-8"))
        record = score_team(team_dir, scene)
        record.update(run=run_dir.name, seed=int(seed_dir.name.split("-")[1]))
        out.append(record)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w", encoding="utf-8") as handle:
        for run in args.runs:
            for record in score_run(run):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
