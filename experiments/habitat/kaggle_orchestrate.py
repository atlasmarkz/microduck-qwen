"""Unattended Kaggle queue: cross-check gate, then shards of a full-val run over the worker kernels (local machine).

    KAGGLE_USERNAME=... python experiments/habitat/kaggle_orchestrate.py PLAN.json

PLAN.json:
  {"gate": {"worker": "w1", "name": "xcheck2", "scenes": [...], "max_episodes": 2, "P": 2,
            "reference": "runs/habitat/val-qwen-k2"},             # optional: run, fetch, compare_platforms; stop on any diff
   "workers": ["w1", "w2"],
   "shards": [{"name": "random-s0", "scenes": [...]}, ...],
   "run": {"split": "val", "planner": "random", "agents": 2, "P": 4},
   "out": "runs/kaggle/val-random"}

One version per worker at a time (the account has 2 batch GPU sessions). A finished worker's output is fetched before the
next shard is pushed to it (Kaggle keeps only the latest version's output). A shard that fails is retried once; a worker
whose kernel lacks the Matterport secrets is dropped and its shard requeued. Everything is logged with timestamps to
OUT/orchestrate.log; the final line is ORCHESTRATE DONE with the merged episode count and SR/SPL.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_launch as kl  # noqa: E402

ROOT = kl.ROOT
POLL_S = 180


def now():
    return time.strftime("%m-%d %H:%M:%S", time.gmtime())


class Log:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a", encoding="utf-8")

    def __call__(self, *args):
        line = f"{now()} " + " ".join(str(a) for a in args)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def retry(fn, log, what, tries=6, wait=60):
    for i in range(tries):
        try:
            return fn()
        except (SystemExit, Exception) as e:  # kaggle CLI failures surface as SystemExit
            log(f"{what} failed ({i + 1}/{tries}): {str(e)[-200:]}")
            time.sleep(wait)
    raise RuntimeError(f"{what} kept failing")


def status(worker):
    return kl.kaggle("kernels", "status", f"{kl.username()}/conav-{worker}", check=False)


def push(worker, name, run, scenes, max_episodes=None):
    a = types.SimpleNamespace(worker=worker, name=name, mode="run", deadline_h=11.3, force=False,
                              split=run["split"], planner=run["planner"], agents=run["agents"], P=run["P"],
                              scenes=",".join(scenes), max_episodes=max_episodes, env=[])
    kl.push(a)


def fetch(worker, to):
    to.mkdir(parents=True, exist_ok=True)
    kl.kaggle("kernels", "output", f"{kl.username()}/conav-{worker}", "-p", str(to))
    return to


def wait_done(worker, log):
    while True:
        try:
            s = status(worker)
        except Exception as e:
            s = f"status error {e}"
        if any(k in s for k in ("COMPLETE", "ERROR", "CANCEL")):
            return s
        time.sleep(POLL_S)


def episodes(d):
    return [json.loads(line) for f in Path(d).rglob("episodes.jsonl") for line in f.open(encoding="utf-8")]


def summary_of(d):
    f = next(Path(d).rglob("summary.json"), None)
    return json.loads(f.read_text()) if f else {}


def log_text(d):
    return "".join(f.read_text(encoding="utf-8", errors="replace") for f in Path(d).rglob("*.log"))


def gate(plan, log):
    g = plan["gate"]
    run = dict(plan["run"], planner=g.get("planner", "vlm"), P=g["P"])
    log("GATE push", g["name"], g["worker"], g["scenes"])
    retry(lambda: push(g["worker"], g["name"], run, g["scenes"], g["max_episodes"]), log, "gate push")
    time.sleep(90)
    s = wait_done(g["worker"], log)
    d = retry(lambda: fetch(g["worker"], ROOT / plan["out"] / "_gate"), log, "gate fetch")
    log("GATE finished:", s.strip()[-40:], "| summary:", json.dumps({k: summary_of(d).get(k) for k in
                                                                     ("episodes", "errors", "phases")}))
    r = subprocess.run([sys.executable, str(ROOT / "experiments/habitat/compare_platforms.py"),
                        str(ROOT / g["reference"]), str(d)], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        log("GATE", line)
    if r.returncode != 0:
        log("GATE FAILED: outcomes differ from Colab (or no episodes); nothing else is started")
        sys.exit(1)
    log("GATE PASSED")


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / plan["out"]
    log = Log(out / "orchestrate.log")
    if plan.get("gate"):
        gate(plan, log)
    queue = [dict(s, tries=0) for s in plan["shards"]]
    busy = {}                      # worker -> shard
    workers = list(plan["workers"])
    while queue or busy:
        for w in [w for w in workers if w not in busy]:
            if not queue:
                break
            s = queue.pop(0)
            if "QUEUED" in status(w) or "RUNNING" in status(w):
                queue.insert(0, s)
                continue
            try:
                push(w, s["name"], plan["run"], s["scenes"])
                busy[w] = s
                log("PUSH", s["name"], "->", w, f"({len(s['scenes'])} scenes, try {s['tries'] + 1})")
            except (SystemExit, Exception) as e:
                log("PUSH failed", s["name"], w, str(e)[-300:])
                queue.insert(0, s)
                time.sleep(600)    # e.g. weekly GPU quota used up: wait and retry
        time.sleep(POLL_S)
        for w, s in list(busy.items()):
            st = status(w)
            if not any(k in st for k in ("COMPLETE", "ERROR", "CANCEL")):
                continue
            del busy[w]
            d = retry(lambda: fetch(w, out / s["name"]), log, f"fetch {s['name']}")
            eps, summ = episodes(d), summary_of(d)
            log("DONE", s["name"], "on", w, st.strip()[-30:], f"| {len(eps)} episodes",
                "| stopped_at_deadline" if summ.get("stopped_at_deadline") else "",
                f"| errors {summ.get('errors')}", f"| phases {summ.get('phases')}")
            if "SECRETS MISSING" in log_text(d):
                log("worker", w, "has no Matterport secrets attached: dropped; shard requeued")
                workers.remove(w)
                queue.insert(0, s)
            elif not eps and s["tries"] < 1:
                s["tries"] += 1
                queue.append(s)
                log("RETRY", s["name"], "(no episodes)")
        if not workers:
            log("NO WORKERS LEFT")
            break
    eps = [e for s in plan["shards"] for e in episodes(out / s["name"])]
    uniq = {(e["scene"], e["episode_id"]): e for e in eps}.values()
    n = len(uniq)
    sr = sum(e["metrics"]["success"] for e in uniq) / max(n, 1)
    spl = sum(e["metrics"].get("spl") or 0 for e in uniq) / max(n, 1)
    log(f"ORCHESTRATE DONE {n} unique episodes  SR@0.2 {sr:.3f}  SPL {spl:.3f}")


if __name__ == "__main__":
    if not os.environ.get("KAGGLE_USERNAME"):
        raise SystemExit("set KAGGLE_USERNAME")
    main()
