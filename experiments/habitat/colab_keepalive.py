"""Keep Colab sessions alive while their detached jobs run, and copy finished episodes home.

Colab prunes a session about 30 minutes after its last code execution, even while a detached job is still running
on the VM (2026-12-14: pilot-dev160 and mcoco100rest-c both 'pruned' 30 min after the last status call). This loop
runs a trivial execution on each session every --every minutes (one thread per session) and, every --sync minutes, downloads the run's
episode records (and detection records) to runs/colab/<name>-live/, so a lost VM loses at most one sync interval.
It stops watching a session once its job has exited or the session is gone.

    python3 experiments/habitat/colab_keepalive.py pilot-dev160 mcoco100rest-c
"""

import argparse
import datetime
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_launch import OUT_ROOT, ROOT, colab, exec_code  # noqa: E402

PING = "import subprocess; print('ALIVE' if subprocess.run('pgrep -f /content/job.py', shell=True).returncode == 0 else 'EXITED')"
PACK = ("import subprocess; print(subprocess.run('cd {out}/{name} && tar -czf /content/{name}-live.tgz "
        "$(ls -d run/part-*/episodes.jsonl run/part-*/detections/detections.jsonl run/scores.jsonl 2>/dev/null) "
        "../{name}.log', shell=True, capture_output=True, text=True).stderr[-300:])")


def stamp():
    return f"{datetime.datetime.now():%H:%M}"


def sync(name):
    dest = ROOT / "runs/colab" / f"{name}-live"
    dest.mkdir(parents=True, exist_ok=True)
    exec_code(name, PACK.format(out=OUT_ROOT, name=name))
    colab("download", "-s", name, f"/content/{name}-live.tgz", str(dest / "live.tgz"), timeout=300)
    subprocess.run(["tar", "-xzf", str(dest / "live.tgz"), "-C", str(dest)], check=True)
    n = sum(1 for f in dest.glob("run/part-*/episodes.jsonl") for _ in open(f))
    return n


def watch(name, every, sync_min):
    """One thread per session, so a session whose executions hang cannot delay the others' keep-alive."""
    last_sync, missing = 0.0, 0
    while True:
        try:
            listing = colab("sessions", check=False, timeout=120)
        except subprocess.TimeoutExpired:
            listing = ""
        # gone only when three listings in a row answer without it (one failed listing ended a live watch, 03:37)
        if f"[{name}]" in listing:
            missing = 0
        elif "No active sessions" in listing or "] gpu-" in listing or "] cpu-" in listing:
            missing += 1
        if missing >= 3:
            print(stamp(), name, "SESSION GONE", flush=True)
            return
        state = "?"
        for _ in range(3):
            try:
                state = "EXITED" if "EXITED" in exec_code(name, PING, timeout=90) else "ALIVE"
                break
            except (Exception, SystemExit, subprocess.TimeoutExpired):
                time.sleep(10)
        if state == "?":
            print(stamp(), name, "PING FAILED 3 times", flush=True)
        if state == "EXITED" or (state == "ALIVE" and time.time() - last_sync > 60 * sync_min):
            try:
                print(stamp(), name, state, "synced", sync(name), "episodes", flush=True)
                last_sync = time.time()
            except (Exception, SystemExit, subprocess.TimeoutExpired) as e:
                last_sync = time.time() - 60 * sync_min + 600     # retry in 10 min, not every ping
                print(stamp(), name, state, "sync failed:", str(e)[-150:], flush=True)
        if state == "EXITED":
            print(stamp(), name, "JOB EXITED: fetch and stop it", flush=True)
            return
        time.sleep(60 * every)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--every", type=float, default=4, help="minutes between keep-alive executions")
    p.add_argument("--sync", type=float, default=60, help="minutes between copies of the episode records")
    a = p.parse_args()
    threads = [threading.Thread(target=watch, args=(n, a.every, a.sync)) for n in a.names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
