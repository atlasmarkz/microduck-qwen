"""Prepare a Colab Pro GPU session for experiments/benchmark-v1 (run with `colab exec -f`).

Mirrors the live-demo notebook's setup (notebooks/microduck-qwen-live-demo.ipynb, cells 1-2), plus what the held-out
pipeline needs: the full repository at a pinned commit, the lang-v2 adapter at the hash used locally, and the eval
split files of the eval dataset (`/content/splits.tar`, uploaded in chunks; the runner then passes
--skip-image-hashes because the 1.8 GB of training images are not on the runtime).
Environment: BENCH_COMMIT (git commit to check out).
"""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path("/content/microduck-qwen")
COMMIT = os.environ["BENCH_COMMIT"]
ADAPTER_SHA256 = "7cf763c7d045c3a9fe42066ca73ae2797104827e62c468dfd446ce576c429f61"
DATA_TAR = Path("/content/splits.tar")  # manifest.json + train/valid/test.jsonl, uploaded in chunks (no images)


def run(*cmd, **kwargs):
    done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)
    if done.returncode:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" + done.stdout[-6000:])
    return done.stdout


print("GPU:", run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").strip(), flush=True)
if not ROOT.exists():
    run("git", "clone", "https://github.com/atlasmarkz/microduck-qwen.git", str(ROOT))
run("git", "-C", str(ROOT), "fetch", "-q", "origin")
run("git", "-C", str(ROOT), "checkout", "-q", COMMIT)
print("commit:", run("git", "-C", str(ROOT), "rev-parse", "HEAD").strip(), flush=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(MUJOCO_GL="egl", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")

marker = Path("/content/.microduck_bench_deps")
if not marker.exists():
    subprocess.run(["apt-get", "-qq", "update"], check=True)
    run("apt-get", "-qq", "-y", "install", "libegl1", "libgl1", "fonts-wqy-zenhei")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    requirements = project["optional-dependencies"]
    bam = Path("/content/microduck-bam.zip")
    run("curl", "-fsSL", "--retry", "3", next(i.split(" @ ", 1)[1] for i in requirements["simulation"] if " @ " in i),
        "-o", str(bam))
    sim = [i for i in requirements["simulation"] if " @ " not in i]
    keep = {"torch", "torchvision"}
    vision = [p for p in requirements["vision-torch"]
              if not p.startswith("Pillow==") and p.split("==")[0].split(">=")[0].strip() not in keep]
    with tempfile.TemporaryDirectory() as build:
        source = bam
        if sys.version_info[:2] == (3, 13):
            with zipfile.ZipFile(bam) as archive:
                archive.extractall(build)
            manifest, = Path(build).glob("bam-*/pyproject.toml")
            text = manifest.read_text(encoding="utf-8")
            manifest.write_text(text.replace('requires-python = ">=3.12,<3.13"', 'requires-python = ">=3.12,<3.14"'),
                                encoding="utf-8")
            source = manifest.parent
        run(sys.executable, "-m", "pip", "install", "-q", "Pillow>=10.1", *project["dependencies"], *vision, *sim,
            str(source))
    marker.write_text("ok")
print("dependencies ready", flush=True)

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from microduck_qwen.colab_demo import prepare_rendering  # noqa: E402
from microduck_qwen.sim_native import DEFAULT_POLICY, DEFAULT_RL, POLICY_REVISION  # noqa: E402
from microduck_qwen.vision_torch import MODEL, MODEL_PATH, REVISION, checked_adapter  # noqa: E402

print("renderer:", prepare_rendering("egl"), flush=True)
staging = ROOT / ".cache" / "colab-adapters"
snapshot_download("atlasmarkz/microduck-skill-agent", revision="f5924d1576b6e5b852320994b0e1db911becd5e6",
                  local_dir=staging, allow_patterns=["lang-v2/*"], token=False)
(ROOT / "adapters").mkdir(exist_ok=True)
if not (ROOT / "adapters" / "lang-v2").exists():
    shutil.copytree(staging / "lang-v2", ROOT / "adapters" / "lang-v2")
digest = checked_adapter(ROOT / "adapters" / "lang-v2", "agent")["adapter_sha256"]
assert digest == ADAPTER_SHA256, f"adapter hash {digest} differs from the local lang-v2"
hf_hub_download("pollen-robotics/microduck-policies", "alpha_walking.onnx", revision=POLICY_REVISION,
                cache_dir=DEFAULT_POLICY.parents[3], token=False)
upstream = "0daab160d3fb1c2cbaba16a4a19052f36709dd9e"
if not DEFAULT_RL.exists():
    DEFAULT_RL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_RL.parent) as temporary:
        archive_path = Path(temporary) / "upstream.tar.gz"
        run("curl", "-fsSL", "--retry", "3", f"https://codeload.github.com/pollen-robotics/microduck_rl/tar.gz/{upstream}",
            "-o", str(archive_path))
        with tarfile.open(archive_path) as archive:
            archive.extractall(temporary, filter="data")
        (Path(temporary) / f"microduck_rl-{upstream}").rename(DEFAULT_RL)
snapshot_download(MODEL, revision=REVISION, cache_dir=MODEL_PATH.parents[2],
                  allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "chat_template.jinja"],
                  token=False)
print("models ready", flush=True)

if not (ROOT / "data" / "lang-v2" / "manifest.json").exists():
    assert DATA_TAR.is_file(), f"{DATA_TAR} missing: upload the split files first"
    (ROOT / "data").mkdir(exist_ok=True)
    with tarfile.open(DATA_TAR) as archive:
        archive.extractall(ROOT / "data", filter="data")
print("data ready", flush=True)

# sim_runner starts the simulator with ROOT/.venv/bin/python on Linux; Colab has no venv, so point it at this Python.
venv_python = ROOT / ".venv" / "bin" / "python"
if not venv_python.exists():
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.symlink_to(sys.executable)
print("SETUP DONE", flush=True)
