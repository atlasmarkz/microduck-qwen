"""Keep Colab sessions alive while their detached jobs run, and copy finished episodes home.

Colab prunes a session about 30 minutes after its last code execution, even while a detached job is still running
on the VM (2026-12-14: pilot-dev160 and mcoco100rest-c both 'pruned' 30 min after the last status call). This loop
runs a trivial execution on each session every --every minutes and, every --sync minutes, downloads the run's
episode records (and detection records) to runs/colab/<name>-live/, so a lost VM loses at most one sync interval.
It stops watching a session once its job has exited or the session is gone.

    python3 experiments/habitat/colab_keepalive.py pilot-dev160 mcoco100rest-c
"""

import argparse
import datetime
import subprocess
import sys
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
    colab("download", "-s", name, f"/content/{name}-live.tgz", str(dest / "live.tgz"), timeout=900)
    subprocess.run(["tar", "-xzf", str(dest / "live.tgz"), "-C", str(dest)], check=True)
    n = sum(1 for f in dest.glob("run/part-*/episodes.jsonl") for _ in open(f))
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--every", type=float, default=8, help="minutes between keep-alive executions")
    p.add_argument("--sync", type=float, default=60, help="minutes between copies of the episode records")
    a = p.parse_args()
    live, last_sync = set(a.names), {n: 0.0 for n in a.names}
    while live:
        for name in sorted(live):
            if f"[{name}]" not in colab("sessions", check=False):
                print(stamp(), name, "SESSION GONE", flush=True)
                live.discard(name)
                continue
            state = "?"
            for _ in range(3):
                try:
                    state = "EXITED" if "EXITED" in exec_code(name, PING, timeout=180) else "ALIVE"
                    break
                except (Exception, SystemExit):
                    time.sleep(20)
            if state == "EXITED" or time.time() - last_sync[name] > 60 * a.sync:
                try:
                    print(stamp(), name, state, "synced", sync(name), "episodes", flush=True)
                    last_sync[name] = time.time()
                except (Exception, SystemExit) as e:
                    print(stamp(), name, state, "sync failed:", str(e)[-150:], flush=True)
            if state == "EXITED":
                print(stamp(), name, "JOB EXITED: fetch and stop it", flush=True)
                live.discard(name)
        time.sleep(60 * a.every)


if __name__ == "__main__":
    main()
