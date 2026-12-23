"""Push a Habitat job to a Kaggle worker kernel, check it, fetch its outputs (local machine).

Needs the kaggle CLI (`pip install kaggle`) and the user's own Kaggle API token, set up by the user; this script never
reads or prints the token. A worker is one private script kernel, <user>/conav-<worker> (GPU, internet on); each push
is a new version of it, so secrets the user attached to the worker once (MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET,
needed by --mode run) stay attached. The repository is private: the files the kernel needs are bundled into the pushed
script (BUNDLE_PATHS at HEAD), so the kernel needs no GitHub credentials; the kernel is private.

    python experiments/habitat/kaggle_launch.py push --worker w1 --name probe1 --mode probe
    python experiments/habitat/kaggle_launch.py push --worker w1 --name xcheck1 --mode run --split val \
        --planner vlm --agents 2 --P 2 --scenes SCENE_A,SCENE_B --max-episodes 3
    python experiments/habitat/kaggle_launch.py push --worker w1 --name detprobe1 --mode detprobe --deadline-h 2
    python experiments/habitat/kaggle_launch.py status --worker w1
    python experiments/habitat/kaggle_launch.py fetch --worker w1          # -> runs/kaggle/<worker>-<time>/
"""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
# what the kernel needs from this (private) repository, bundled into the pushed script at the pushed commit
BUNDLE_PATHS = ["experiments/habitat", "microduck_qwen", "pyproject.toml", "requirements-vision.txt"]


def kaggle(*args, check=True):
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode:
        raise SystemExit(f"kaggle {' '.join(args[:2])} failed: {out[-1500:]}")
    return out


def username():
    # from the environment, not `kaggle config view` (which can echo credentials) and not stored in this repository
    name = os.environ.get("KAGGLE_USERNAME", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit("set KAGGLE_USERNAME to the Kaggle account name (the API token is set up by the user)")
    return name


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def job_source(job):
    """cloud_job.py with JOB and BUNDLE (BUNDLE_PATHS at job["commit"]) written in."""
    source = (ROOT / "experiments/habitat/cloud_job.py").read_text(encoding="utf-8")
    marker = "JOB = {}  # written by kaggle_launch.py"
    bmarker = 'BUNDLE = ""  # written by kaggle_launch.py'
    assert marker in source and bmarker in source
    # core.autocrlf=false: the files exactly as committed (LF), whatever the local checkout uses (CRLF on Windows)
    bundle = subprocess.run(["git", "-C", str(ROOT), "-c", "core.autocrlf=false", "archive", "--format=tar.gz", job["commit"], *BUNDLE_PATHS],
                            capture_output=True, check=True).stdout
    source = source.replace(bmarker, f'BUNDLE = "{base64.b64encode(bundle).decode()}"', 1)
    # a Python literal (None, True), not JSON (null, true): the job dict is pasted into Python source
    source = source.replace(marker, "JOB = " + repr(job), 1)
    compile(source, "job.py", "exec")   # fail here, not after a queue on the worker
    return source


def make_job(a, platform, out_root):
    commit = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"commit {commit[:7]} is not on GitHub yet: push it first (records must name a pushed commit)")
    job = {"name": a.name, "commit": commit, "mode": a.mode, "deadline_h": a.deadline_h, "platform": platform,
           "out_root": out_root}
    if a.mode in ("run", "detprobe"):
        # the detector probe uses train scenes only, whatever --split says
        job["run"] = {"split": "dev" if a.mode == "detprobe" else a.split, "agents": a.agents, "P": a.P, "planner": a.planner,
                      "scenes": [s for s in (a.scenes or "").split(",") if s], "max_episodes": a.max_episodes,
                      "env": dict(kv.split("=", 1) for kv in a.env),
                      "dev_scenes": a.dev_scenes, "dev_per_scene": a.dev_per_scene, "score_h": a.score_h,
                      "dev_skip": getattr(a, "dev_skip", 0), "dev_exclude": getattr(a, "dev_exclude", None)}
    return job


def token_dataset():
    """KAGGLE_TOKEN_DATASET=<slug>: the user's own private dataset with token.env (the Matterport token), attached to
    run jobs; Kaggle Secrets do not answer in API-pushed versions. Only the slug is known here, never the contents."""
    slug = os.environ.get("KAGGLE_TOKEN_DATASET", "").strip()
    if "/" in slug:                  # "owner/name" given: use as is (a bare name is taken as the user's own)
        return [slug]
    return [f"{username()}/{slug}"] if slug else []


def push(a):
    # a version pushed while another is queued or running takes a second batch GPU session (the account has 2), and
    # stale versions then block every new push: one live version per worker
    status = kaggle("kernels", "status", f"{username()}/conav-{a.worker}", check=False)
    if not a.force and re.search(r"QUEUED|RUNNING", status):
        raise SystemExit(f"worker {a.worker} is busy ({status.strip()[-60:]}): wait, cancel it on kaggle.com, or --force")
    if a.mode != "probe" and not token_dataset():
        raise SystemExit("run jobs need KAGGLE_TOKEN_DATASET (the private dataset with token.env): Kaggle Secrets do not "
                         "answer in API-pushed versions")
    job = make_job(a, "kaggle", "/kaggle/working")
    source = job_source(job)
    slug = f"conav-{a.worker}"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "job.py").write_text(source, encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{username()}/{slug}", "title": slug, "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": token_dataset(),
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        out = kaggle("kernels", "push", "-p", d)
    print(out)
    # the CLI exits 0 on a refused push ("Kernel push error: Maximum batch GPU session count of 2 reached.")
    if "error" in out.lower() or "successfully pushed" not in out:
        raise SystemExit(f"NOT PUSHED {slug}: {out.strip()[-300:]}")
    print("PUSHED", slug, json.dumps(job))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["push", "status", "fetch"])
    p.add_argument("--worker", default="w1")
    p.add_argument("--name")
    p.add_argument("--mode", choices=["probe", "run", "detprobe"], default="probe")
    p.add_argument("--split", default="val")
    p.add_argument("--planner", default="vlm")
    p.add_argument("--agents", type=int, default=2)
    p.add_argument("--P", type=int, default=2)
    p.add_argument("--scenes")
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--env", nargs="*", action="extend", default=[],
                   help="extra KEY=VALUE for the run (e.g. CONAV_SEED=0); may be repeated")
    p.add_argument("--deadline-h", type=float, default=11.3)
    p.add_argument("--dev-scenes", type=int, default=40, help="split dev: annotated train scenes (signal pilot)")
    p.add_argument("--dev-per-scene", type=int, default=4, help="split dev: episodes per scene (seed 0)")
    p.add_argument("--dev-skip", type=int, default=0, help="split dev: skip the first scenes (a later batch)")
    p.add_argument("--dev-exclude", help="split dev: fail if a scene of this list is drawn again")
    p.add_argument("--score-h", type=float, default=2.0, help="CONAV_DET=1: hours kept for scoring the crops")
    p.add_argument("--force", action="store_true", help="push even if the worker has a queued or running version")
    a = p.parse_args()
    kernel = f"{username()}/conav-{a.worker}"
    if a.action == "push":
        if not a.name:
            raise SystemExit("--name is required for push")
        push(a)
    elif a.action == "status":
        print(kaggle("kernels", "status", kernel))
    else:
        to = ROOT / "runs/kaggle" / f"{a.worker}-{time.strftime('%Y%m%d-%H%M%S')}"
        to.mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", kernel, "-p", str(to)))
        print("FETCHED", to)


if __name__ == "__main__":
    main()
