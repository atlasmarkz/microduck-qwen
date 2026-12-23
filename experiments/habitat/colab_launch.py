"""Run a Habitat job (cloud_job.py, the same script as on Kaggle and Modal) on a Colab T4 through the `colab` CLI.

    MATTERPORT_ENV_FILE=/path/to/token.env python experiments/habitat/colab_launch.py push --name pilot-smoke \
        --split dev --dev-scenes 2 --dev-per-scene 2 --env CONAV_DET=1 --score-h 0.5 --deadline-h 3
    python experiments/habitat/colab_launch.py status --name pilot-smoke
    python experiments/habitat/colab_launch.py fetch --name pilot-smoke     # -> runs/colab/<name>-<time>/
    python experiments/habitat/colab_launch.py stop --name pilot-smoke      # releases the VM (compute units)

push creates a Colab session (T4, high-RAM) named after the job, uploads the job script (kaggle_launch.job_source:
JOB and the repository files at HEAD written in) and starts it as a background process on the VM, so it does not
depend on this machine staying connected. The Matterport token is read from MATTERPORT_ENV_FILE (the user's own
KEY=VALUE file) and handed to that process only; it is never printed, and the kernel drops it after the start.
"""

import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_launch  # noqa: E402  (job_source, make_job: one job format for every platform)

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = "/content/out"


def colab(*args, check=True, timeout=600):
    r = subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines()
                    if not l.startswith("[colab] ") or "rror" in l)          # drop the update notices
    if check and r.returncode:
        raise SystemExit(f"colab {args[0]} failed ({r.returncode}):\n{out[-3000:]}")
    return out


def exec_code(session, code, env=(), timeout=600):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        args = ["exec", "-s", session, "-f", f.name, "--timeout", "300"]
        for kv in env:
            args += ["--env", kv]
        return colab(*args, timeout=timeout)
    finally:
        os.unlink(f.name)


def token_env():
    path = os.environ.get("MATTERPORT_ENV_FILE", "").strip()
    if not path or not Path(path).expanduser().is_file():
        raise SystemExit("run jobs need MATTERPORT_ENV_FILE: the local file with MATTERPORT_TOKEN_ID=... and "
                         "MATTERPORT_TOKEN_SECRET=... lines")
    vals = {}
    for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
        k, _, v = line.strip().partition("=")
        if k in ("MATTERPORT_TOKEN_ID", "MATTERPORT_TOKEN_SECRET"):
            vals[k] = v.strip().strip('"').strip("'")
    if len(vals) != 2:
        raise SystemExit(f"{path}: needs both MATTERPORT_TOKEN_ID and MATTERPORT_TOKEN_SECRET")
    return [f"{k}={v}" for k, v in vals.items()]


START = """
import os, subprocess
env = dict(os.environ)
os.makedirs("{out}", exist_ok=True)
# below the kernel's priority, so the kernel keeps answering the keep-alive executions while the job saturates the VM
# (pilot-dev160, 2026-12-14: executions hung during the 40-scene download and Colab pruned the session)
p = subprocess.Popen(["nice", "-n", "10", "ionice", "-c2", "-n7", "python3", "-u", "/content/job.py"], stdout=open("{out}/{name}.log", "w"),
                     stderr=subprocess.STDOUT, env=env, start_new_session=True)
for k in ("MATTERPORT_TOKEN_ID", "MATTERPORT_TOKEN_SECRET"):
    os.environ.pop(k, None)
del env
print("STARTED pid", p.pid)
"""

STATUS = """
import glob, os, subprocess
log = "{out}/{name}.log"
alive = subprocess.run("pgrep -f /content/job.py", shell=True, capture_output=True).returncode == 0
n = sum(sum(1 for _ in open(f)) for f in glob.glob("{out}/{name}/run/part-*/episodes.jsonl"))
print("RUNNING" if alive else "FINISHED", "| episodes", n)
print(subprocess.run(f"grep -E 'PHASE|RUN|SCORE|FAILED|DEADLINE|Error|Verdict' {{log}} | tail -12", shell=True,
                     capture_output=True, text=True).stdout if os.path.exists(log) else "no log yet")
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["push", "status", "fetch", "stop"])
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["probe", "run", "detprobe"], default="run")
    p.add_argument("--split", default="val")
    p.add_argument("--planner", default="vlm")
    p.add_argument("--agents", type=int, default=2)
    p.add_argument("--P", type=int, default=2)
    p.add_argument("--scenes")
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--env", nargs="*", action="extend", default=[], help="KEY=VALUE for the run; may be repeated")
    p.add_argument("--deadline-h", type=float, default=11.3)
    p.add_argument("--dev-scenes", type=int, default=40)
    p.add_argument("--dev-per-scene", type=int, default=4)
    p.add_argument("--dev-skip", type=int, default=0, help="skip the first N annotated train scenes (a later batch)")
    p.add_argument("--dev-exclude", help="repo-relative scene list the dev split must not repeat")
    p.add_argument("--score-h", type=float, default=2.0)
    p.add_argument("--gpu", default="T4")
    a = p.parse_args()
    session = a.name
    if a.action == "push":
        secrets = token_env() if a.mode != "probe" else []
        job = kaggle_launch.make_job(a, "colab", OUT_ROOT)
        source = kaggle_launch.job_source(job)
        if f"[{session}]" not in colab("sessions", check=False):
            try:
                print(colab("new", "-s", session, "--gpu", a.gpu, "--high-mem", timeout=900))
            except (Exception, SystemExit) as e:  # the VM can refuse TLS for a while after it is assigned
                if f"[{session}]" not in colab("sessions", check=False):
                    raise
                print("new reported an error but the session exists; waiting for the VM:", str(e)[-200:])
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(source)
        try:
            for attempt in range(8):
                try:
                    colab("upload", "-s", session, f.name, "/content/job.py", timeout=900)
                    break
                except (Exception, SystemExit) as e:
                    if attempt == 7:
                        raise
                    print("upload failed, retrying in 30 s:", str(e)[-200:])
                    time.sleep(30)
        finally:
            os.unlink(f.name)
        print(exec_code(session, START.format(out=OUT_ROOT, name=a.name), env=secrets))
        print("PUSHED colab", {k: v for k, v in job.items() if k != "out_root"})
    elif a.action == "status":
        print(exec_code(session, STATUS.format(out=OUT_ROOT, name=a.name)))
    elif a.action == "fetch":
        tar = f"/content/{a.name}.tar.gz"
        print(exec_code(session, f"import subprocess; print(subprocess.run('tar -czf {tar} -C {OUT_ROOT} {a.name} "
                                 f"{a.name}.log', shell=True, capture_output=True, text=True).stderr[-500:])"))
        dest = ROOT / "runs/colab" / f"{a.name}-{datetime.datetime.now():%Y%m%d-%H%M%S}"
        dest.mkdir(parents=True)
        colab("download", "-s", session, tar, str(dest / "out.tar.gz"), timeout=3600)
        subprocess.run(["tar", "-xzf", str(dest / "out.tar.gz"), "-C", str(dest)], check=True)
        print("FETCHED", dest)
    elif a.action == "stop":
        print(colab("stop", "-s", session))


if __name__ == "__main__":
    main()
