"""Run a Habitat job (cloud_job.py) on a Modal T4 and fetch its outputs (local machine).

Needs the modal client (`pip install modal`) logged in by the user (`modal setup`); this script never reads the token.
The job script, with the files it needs from this private repository bundled in (kaggle_launch.job_source), is passed
to the function as an argument; outputs go to the Modal volume `conav-out` and are copied to runs/modal/<name>/.

    python experiments/habitat/modal_launch.py --name probe1                 # probe: EGL, habitat-sim, Qwen endpoints

Only the probe exists so far: run jobs (HM3D through the user's Modal secret `matterport`) are added once the probe
shows that habitat-sim renders on Modal. The GPU is a T4, as on Colab and Kaggle, so Qwen's outputs can match.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("conav")
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-base-ubuntu22.04", add_python="3.13")
         .apt_install("build-essential", "wget", "unzip", "curl", "bzip2", "ca-certificates", "git", "procps", "libegl1", "libgl1", "libglvnd0",
                      "libopengl0", "fonts-liberation")
         .env({"NVIDIA_DRIVER_CAPABILITIES": "all"}))   # graphics (EGL) as well as compute, if the runtime honours it
volume = modal.Volume.from_name("conav-out", create_if_missing=True)


@app.function(image=image, gpu="T4", cpu=4.0, memory=16384, timeout=3 * 3600, volumes={"/vol": volume})
def probe(source: str, name: str) -> str:
    with open("/root/job.py", "w") as f:
        f.write(source)
    rc = subprocess.run([sys.executable, "-u", "/root/job.py"]).returncode
    volume.commit()
    path = Path(f"/vol/{name}/summary.json")
    return json.dumps({"returncode": rc, "summary": json.loads(path.read_text()) if path.exists() else None})


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "experiments/habitat"))
    import kaggle_launch

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    a = p.parse_args()
    a.mode, a.deadline_h = "probe", 2.5
    job = kaggle_launch.make_job(a, "modal", "/vol")
    source = kaggle_launch.job_source(job)
    with modal.enable_output(), app.run():
        result = json.loads(probe.remote(source, a.name))
    print("RESULT", json.dumps(result)[:3000])
    to = root / "runs/modal"
    to.mkdir(parents=True, exist_ok=True)
    modal_cli = str(Path(sys.executable).parent / "modal")
    subprocess.run([modal_cli, "volume", "get", "--force", "conav-out", a.name, str(to)], check=False)
    print("FETCHED", to / a.name)


if __name__ == "__main__":
    main()
