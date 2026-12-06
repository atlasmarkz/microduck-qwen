"""Team episodes of the multi-MicroDuck benchmark (experiments/benchmark-v1/MULTIAGENT-DESIGN.md).

Task: cooperative object search, find only. Every duck starts in the start room; the instruction names the colour of
the one ball whose colour is absent from the start room and present in exactly one other room. Each duck runs the
deployed single-agent loop (`free_run.free_episode`) in its own thread, so a one-duck team is the single-agent code path.

- One Qwen model serves every duck, one decision at a time (`SharedPlanner`); queue time is recorded per decision.
- Team termination needs no ground truth: the first terminal decision (`stop` / `done`) of any duck is the team's
  declaration, as habitat's STOP; the other ducks' running skills are cancelled through the executor's existing
  cancellation check, and their next decision is refused.
- Coordination arms plug in through `coordination.py` (step 3); `independent` is the uncoordinated lower bound.

    python -X utf8 -m microduck_qwen.team_run --ducks 2 --arm independent --seeds 125000 --count 2 --output runs/multi-dev/x
"""

import argparse
import json
import os
from pathlib import Path
import random
import threading
import time

from .agent_language import explore_phrasings
from .coordination import ARMS
from .sim_data import request
from .sim_runner import start_scene, stop_process
from .state_log import StateLog

TERMINAL_DECLARATIONS = ("stop", "done")


class TeamFinished(RuntimeError):
    """A teammate has declared; this duck's episode ends without a further decision."""


def unique_target(scene, rng):
    """The colour absent from the start room and present in exactly one other room, or None for this layout."""
    start = tuple(scene["start_room"])
    rooms = {}
    for obj in scene["objects"].values():
        if obj.get("shape", "sphere") == "sphere":
            rooms.setdefault(obj["color"], set()).add(tuple(obj["room"]))
    colours = sorted(c for c, where in rooms.items() if start not in where and len(where) == 1)
    return rng.choice(colours) if colours else None


def instruction_for(colour, rng):
    """A held-out (valid split) phrasing of 'find the <colour> ball in another room' without a return tail."""
    forms = [text for text, tail in explore_phrasings("valid", colour) if tail in ("none", "stop")]
    return rng.choice(forms)


class Team:
    """Shared state of one team episode: who declared first, when, and the cancel files of every duck."""

    def __init__(self, directory, ducks):
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.declaration = None
        self.cancel_files = [directory / f"duck-{i}.cancel" for i in range(ducks)]

    def declare(self, duck, action):
        with self.lock:
            if self.finished.is_set():
                return False
            self.declaration = {"duck": duck, "action": action, "wall_ns": time.time_ns()}
            stamp = str(time.time_ns() + 1)
            for index, path in enumerate(self.cancel_files):
                if index != duck:
                    path.write_text(stamp)
            self.finished.set()
            return True


class SharedPlanner:
    """One model for the whole team; decisions are served one at a time."""

    def __init__(self, planner):
        self.planner, self.lock = planner, threading.Lock()
        self.adapter = getattr(planner, "adapter", None)


class DuckPlanner:
    """The planner as one duck sees it: refuses after a teammate's declaration, reports its own declaration."""

    def __init__(self, shared, team, duck):
        self.shared, self.team, self.duck = shared, team, duck
        self.adapter = shared.adapter

    def __getattr__(self, name):  # begin / observe hooks of a scripted planner pass through
        return getattr(self.shared.planner, name)

    def predict(self, instruction, image, memory):
        if self.team.finished.is_set():
            raise TeamFinished("a teammate declared arrival")
        asked = time.monotonic()
        with self.shared.lock:
            if self.team.finished.is_set():
                raise TeamFinished("a teammate declared arrival")
            queue_s = time.monotonic() - asked
            prediction = self.shared.planner.predict(instruction, image, memory)
        prediction = dict(prediction, queue_s=round(queue_s, 3), duck=self.duck)
        action = (prediction.get("action") or {}).get("action")
        if action in TERMINAL_DECLARATIONS:
            if not self.team.declare(self.duck, action):
                raise TeamFinished("a teammate declared arrival first")
        return prediction


def duck_info(info, index):
    duck = info["ducks"][index]
    return dict(info, port=duck["port"], socket=duck["socket"], home_pose=duck["home_pose"], duck=index)


def run_team_episode(directory, info, instruction, colour, shared, arm, ducks, seed=0):
    from .free_run import free_episode

    directory.mkdir(parents=True, exist_ok=True)
    team = Team(directory, ducks)
    workdir = directory / "coordination"
    workdir.mkdir(exist_ok=True)
    coordinator = ARMS[arm](ducks, seed, vlm=shared, workdir=workdir)
    coordinator.colour = colour
    specs = [{"action": "explore", "color": colour}, {"teacher_nearest": colour}]
    meta = {"color": colour, "tail": "none", "kind": "team_find", "arm": arm, "ducks": ducks}
    results, threads = [None] * ducks, []

    def duck_loop(index):
        per = duck_info(info, index)
        planner = DuckPlanner(shared, team, index)
        try:
            with StateLog(per["port"], directory / f"duck-{index}-states.jsonl"):
                results[index] = free_episode(directory / f"duck-{index}", per, instruction, specs, planner,
                                              meta=dict(meta, duck=index), cancel_file=team.cancel_files[index],
                                              team=coordinator, duck=index)
        finally:
            coordinator.duck_ended(index, results[index])  # CoVer-Nav reopens this duck's open sightings

    started = time.monotonic()
    for index in range(ducks):
        thread = threading.Thread(target=duck_loop, args=(index,), name=f"duck-{index}", daemon=True)
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
    try:
        stats = request(info["port"], "collection_stats")
    except OSError:
        stats = None  # the simulator has stopped: one physics world for every duck, so a fall ends it for all
    sim_log = directory.parent / "simulator-0.log"
    fell = sim_log.exists() and "Robot fell" in sim_log.read_text(encoding="utf-8", errors="replace")
    team_report = {"instruction": instruction, "color": colour, "arm": arm, "ducks": ducks,
                   "declaration": team.declaration, "fell": fell, "wall_s": round(time.monotonic() - started, 1),
                   "collection_stats": stats, "homes": [d["home_pose"] for d in info["ducks"]],
                   "duck_errors": [(r or {}).get("error") for r in results],
                   "coordination": coordinator.summary()}
    (directory / "team.json").write_text(json.dumps(team_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return team_report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ducks", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--arm", choices=sorted(ARMS), default="independent")
    parser.add_argument("--seeds", type=int, required=True, help="first layout seed; invalid layouts are skipped")
    parser.add_argument("--count", type=int, default=1, help="valid layouts to run")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7931)
    parser.add_argument("--max-seed-scan", type=int, default=200)
    parser.add_argument("--world", type=int, nargs=2, default=(2, 2), metavar=("ROWS", "COLS"), help="rooms of the world")
    args = parser.parse_args()
    os.environ["MICRODUCK_WORLD"] = "x".join(map(str, args.world))  # read by semexp (Multi-SemExp's window and policy)
    from .vision_world import make_world
    from .agent import AgentPlanner

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shared = SharedPlanner(AgentPlanner(args.adapter))
    report = {"arm": args.arm, "ducks": args.ducks, "adapter": shared.adapter,
              "termination": os.environ.get("MICRODUCK_TERMINATION", "0") != "0", "world": list(args.world),
              "episodes": [], "skipped_seeds": []}
    seed, done = args.seeds, 0
    while done < args.count and seed < args.seeds + args.max_seed_scan:
        rng = random.Random(seed)
        colour = unique_target(make_world(seed, tuple(args.world), 1.0), rng)
        if colour is None:
            report["skipped_seeds"].append(seed)
            seed += 1
            continue
        instruction = instruction_for(colour, rng)
        scene_dir = output / f"seed-{seed}"
        scene_dir.mkdir(exist_ok=True)
        process, log, info, failures = start_scene(scene_dir, seed, "none", args.port, collect_gt=True,
                                                   world=tuple(args.world), density=1.0, ducks=args.ducks)
        try:
            episode = run_team_episode(scene_dir / "team", info, instruction, colour, shared, args.arm, args.ducks, seed)
        finally:
            stop_process(process)
            log.close()
        report["episodes"].append({"seed": seed, "color": colour, "instruction": instruction,
                                   "declaration": episode["declaration"], "wall_s": episode["wall_s"]})
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        done += 1
        seed += 1
    print("TEAM RUN DONE", output)


if __name__ == "__main__":
    main()
