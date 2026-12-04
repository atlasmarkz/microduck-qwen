"""Functional smoke test of the multi-duck simulator (MULTIAGENT-DESIGN step 1).

    python -X utf8 -m experiments.benchmark-v1.multi.smoke_ducks   # not importable that way; run as a file:
    python -X utf8 experiments/benchmark-v1/multi/smoke_ducks.py --ducks 2 --port 7951

Starts `sim_native --ducks N` on a world layout, then checks: every duck answers on its own observer port and renders
its own camera frame; walking one duck forward for a few seconds moves that duck only; the per-duck contact counters
exist; the simulation keeps up with wall time (real-time factor).
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from microduck_qwen.navigation import Observer, Robot  # noqa: E402
from microduck_qwen.sim_data import collection_frame, request  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ducks", type=int, default=2)
    parser.add_argument("--port", type=int, default=7951)
    parser.add_argument("--seed", type=int, default=125000)
    parser.add_argument("--walk-s", type=float, default=6.0)
    args = parser.parse_args()
    out = ROOT / "runs" / "multi-dev" / f"smoke{args.ducks}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "simulator.json"
    manifest.unlink(missing_ok=True)
    log = (out / "sim.log").open("w")
    sim = subprocess.Popen([sys.executable, "-X", "utf8", "-u", "-m", "microduck_qwen.sim_native", "--vision", "--collect-gt",
                            "--world", "2", "2", "--seed", str(args.seed), "--ducks", str(args.ducks),
                            "--port", str(args.port), "--seconds", "90", "--manifest", str(manifest)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while not manifest.exists():
            if sim.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("simulator did not become ready; see " + str(out / "sim.log"))
            time.sleep(0.5)
        info = json.loads(manifest.read_text(encoding="utf-8"))
        ducks = info["ducks"]
        assert len(ducks) == args.ducks, ducks
        observers = [Observer(d["port"]) for d in ducks]
        start = [o.read() for o in observers]
        frames = [collection_frame(d["port"])[0] for d in ducks]
        for d, f in zip(ducks, frames):
            print(f"duck {d['index']}: home {d['home_pose']} camera {f.rgb.shape} at {[round(v, 2) for v in f.metadata['camera_position']]}")
        mover = Robot(ducks[-1]["socket"])
        wall0, sim0 = time.monotonic(), start[0]["sim_time"]
        while time.monotonic() - wall0 < args.walk_s:
            mover.move(vx=0.3)
            time.sleep(0.1)
        mover.stop()
        time.sleep(1.0)
        end = [o.read() for o in observers]
        rtf = (end[0]["sim_time"] - sim0) / (time.monotonic() - wall0)
        moved = [math.hypot(e["trunk"][0] - s["trunk"][0], e["trunk"][1] - s["trunk"][1]) for s, e in zip(start, end)]
        stats = request(ducks[0]["port"], "collection_stats")
        print("displacement per duck (m):", [round(m, 3) for m in moved])
        print("real-time factor:", round(rtf, 3))
        print("collection_stats:", stats)
        ok = moved[-1] > 0.3 and all(m < 0.05 for m in moved[:-1]) and "duck_scene_contact_steps" in stats
        print("SMOKE", "PASS" if ok else "FAIL")
    finally:
        sim.terminate()
        sim.wait(timeout=10)


if __name__ == "__main__":
    main()
