"""Download the HM3D v0.2 validation data the Habitat benchmarks need onto a Colab VM (nothing is stored elsewhere).

Credentials come from the environment (MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET, the user's own Matterport API
token, passed with `colab exec --env` from a local file the user keeps); they are removed from the environment on
start and never printed.

    data/scene_datasets/hm3d_v0.2/  val habitat meshes (3.3 GB) + semantic annotations (2.0 GB) + semantic configs
    data/datasets/objectnav/hm3d/v2/ ObjectNav HM3D v2 episodes (public)

Used by: HM3D v2 ObjectNav val, HM3D-OVON val, 2-robot ObjectNav on HM3D v0.2 (Co-NavGPT / MCoCoNav), HM3D-M3 val.
"""

import os
from pathlib import Path
import tarfile
import zipfile

import requests

ROOT = Path(os.environ.get("HABITAT_DATA", "/content/data"))
MATTERPORT = "https://api.matterport.com/resources/habitat/"
FILES = ["hm3d-val-semantic-configs-v0.2.tar", "hm3d-val-habitat-v0.2.tar", "hm3d-val-semantic-annots-v0.2.tar"]
EPISODES = "https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip"


def fetch(url, out, auth=None):
    if out.exists():
        return
    part = out.with_suffix(out.suffix + ".part")
    with requests.get(url, auth=auth, stream=True, timeout=120) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    part.rename(out)
    print("DOWNLOADED", out.name, out.stat().st_size)


def main():
    auth = (os.environ.pop("MATTERPORT_TOKEN_ID", ""), os.environ.pop("MATTERPORT_TOKEN_SECRET", ""))
    if not all(auth):
        raise SystemExit("MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET not set")
    scenes = ROOT / "scene_datasets/hm3d_v0.2"
    cache = ROOT / "downloads"
    for d in (scenes, cache):
        d.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        fetch(MATTERPORT + name, cache / name, auth)
        # Scene folders go under val/ (episodes reference hm3d_v0.2/val/<scene>/...); dataset configs stay at the root.
        target = scenes if "configs" in name else scenes / "val"
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(cache / name) as tar:
            tar.extractall(target, filter="data")
    del auth
    minival = scenes / "minival"       # val_mini episodes reference hm3d_v0.2/minival/<scene>; those scenes are val scenes
    if not minival.exists():
        minival.symlink_to("val", target_is_directory=True)
    episodes = ROOT / "datasets/objectnav/hm3d/v2"
    if not (episodes / "val").exists():
        fetch(EPISODES, cache / "objectnav_hm3d_v2.zip")
        episodes.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(cache / "objectnav_hm3d_v2.zip") as z:
            z.extractall(episodes.parent)
        unpacked = episodes.parent / "objectnav_hm3d_v2"  # the archive's top folder; habitat-lab expects .../hm3d/v2
        if unpacked.exists() and not episodes.exists():
            unpacked.rename(episodes)
    print("HM3D READY", sum(1 for _ in scenes.rglob("*.basis.glb")), "scene meshes;",
          "episodes:", sorted(p.name for p in episodes.glob("*")))


if __name__ == "__main__":
    main()
