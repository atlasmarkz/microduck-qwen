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


def episodes_and_configs(auth, scenes, cache):
    """ObjectNav HM3D v2 episodes (all splits) and the val semantic configs (the annotated scene-dataset config)."""
    cache.mkdir(parents=True, exist_ok=True)
    name = "hm3d-val-semantic-configs-v0.2.tar"
    fetch(MATTERPORT + name, cache / name, auth)
    with tarfile.open(cache / name) as tar:
        tar.extractall(scenes, filter="data")
    episodes = ROOT / "datasets/objectnav/hm3d/v2"
    if not (episodes / "train").exists():
        fetch(EPISODES, cache / "objectnav_hm3d_v2.zip")
        episodes.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(cache / "objectnav_hm3d_v2.zip") as z:
            z.extractall(episodes.parent)
        unpacked = episodes.parent / "objectnav_hm3d_v2"
        if unpacked.exists() and not episodes.exists():
            unpacked.rename(episodes)
    return episodes


def train_subset(count, skip=0):
    """Development scenes from the TRAIN split (never val): the first `count` scenes that have both semantic
    annotations and ObjectNav train episodes, after the first `skip` such scenes (archive order, so `skip` 40 gives
    the next 40 scenes after the first pilot batch), streamed from the train archives, extracted under
    hm3d_v0.2/train/, stopping as soon as those scenes are complete. Fetches the episodes and the semantic configs
    first."""
    auth = (os.environ.pop("MATTERPORT_TOKEN_ID", ""), os.environ.pop("MATTERPORT_TOKEN_SECRET", ""))
    if not all(auth):
        raise SystemExit("MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET not set")
    scenes = ROOT / "scene_datasets/hm3d_v0.2"
    target = scenes / "train"
    target.mkdir(parents=True, exist_ok=True)
    episodes = episodes_and_configs(auth, scenes, ROOT / "downloads")
    with_episodes = {p.name[:-len(".json.gz")] for p in (episodes / "train/content").glob("*.json.gz")}
    print("TRAIN SCENES WITH EPISODES", len(with_episodes), flush=True)

    def stream(name, keep, dest, pick=None):
        chosen = []
        with requests.get(MATTERPORT + name, auth=auth, stream=True, timeout=120) as r:
            r.raise_for_status()
            with tarfile.open(fileobj=r.raw, mode="r|") as tar:
                for member in tar:
                    parts = member.name.lstrip("./").split("/")
                    top = parts[0] if parts else ""
                    if (pick is not None and top not in chosen and len(parts) > 1 and top[:5].isdigit()
                            and top.split("-", 1)[-1] in with_episodes):
                        if len(chosen) >= pick:
                            break
                        chosen.append(top)
                    if keep(top, chosen):
                        tar.extract(member, dest, filter="data")
        return chosen

    stream("hm3d-train-semantic-configs-v0.2.tar", lambda top, chosen: True, scenes)
    chosen = stream("hm3d-train-semantic-annots-v0.2.tar", lambda top, chosen: top in chosen[skip:], target,
                    pick=skip + count)[skip:]
    print("TRAIN SCENES", len(chosen), " ".join(chosen), flush=True)
    if not chosen:
        raise SystemExit("TRAIN SUBSET: no annotated train scene with ObjectNav episodes found in the archive")
    wanted = set(chosen)
    seen = set()

    def keep_habitat(top, _):
        if top in wanted:
            seen.add(top)
            return True
        return False

    with requests.get(MATTERPORT + "hm3d-train-habitat-v0.2.tar", auth=auth, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tarfile.open(fileobj=r.raw, mode="r|") as tar:
            for member in tar:
                top = member.name.lstrip("./").split("/")[0]
                if seen == wanted and top not in wanted:
                    break                      # archives are sorted by scene: all chosen scenes are complete
                if keep_habitat(top, None):
                    tar.extract(member, target, filter="data")
    del auth
    print("TRAIN SUBSET READY", len(list(target.glob("*/*.basis.glb"))), "meshes", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--train-subset":
        train_subset(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        main()
