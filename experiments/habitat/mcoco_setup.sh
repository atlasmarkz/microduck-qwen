#!/usr/bin/env bash
# MCoCoNav (Shen et al., AAAI 2025; https://github.com/FrankZxShen/MCoCoNav, no licence: fetched here, never copied into
# this repository), run with its own code and perception; only its VLM, GLM-4V-9B, is replaced by the local
# Qwen3-VL-4B server (qwen_openai_server.py speaks its answer-probability protocol). Run after conav_setup.sh:
#
#   bash experiments/habitat/conav_setup.sh && bash experiments/habitat/mcoco_setup.sh
#
# - Env `mcoco`: a copy of conav_setup.sh's `conav` env (Python 3.8, habitat-sim 0.2.2, torch 2.0.1 + cu118, which is
#   what MCoCoNav's README tests: habitat-sim / -lab challenge-2022, torch 2.0.1, torchvision 0.15.2). A copy, because
#   MCoCoNav needs YOLOv10's fork of `ultralytics` where Co-NavGPT2 has the pip `ultralytics`, and because nothing
#   installed here may change the Co-NavGPT env. Every call goes through $PY (the copied scripts' shebangs still name
#   the old prefix).
# - habitat-lab v0.2.2 with MCoCoNav's multi-robot `habitat` overlay, in a second worktree (/content/habitat-lab-mcoco),
#   installed in `mcoco` only.
# - /content/MCoCoNav at a pinned commit, patched by mcoco_patch.py (episode records, VLM call count, dump cleanup).
# - Perception as in the paper: detectron2 Mask R-CNN R50-FPN 3x (COCO weights from the detectron2 model zoo, fetched by
#   detectron2 on first use), RedNet (the authors' checkpoint, Google Drive link in their README), YOLOv10m
#   (THU-MIG/yolov10 at a pinned commit; weights jameslahm/yolov10m from the Hugging Face hub at run time).
# - data/matterport_category_mappings.tsv from L3MVN (pinned commit; MCoCoNav reads it but does not ship it).
# MCoCoNav's requirements.txt pins scikit-learn 1.4.2 / scikit-image 0.23.1, which need Python >= 3.9 / 3.10; the latest
# releases for Python 3.8 are installed instead (map utilities only).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
MCOCO_COMMIT=1227f657a85b2bada20587936e2a59e2d5a9a506
YOLOV10_COMMIT=453c6e38a51e9d1d5a2aa5fb7f1014a711913397
DETECTRON2_COMMIT=247691a1c292654867deb35cabb27f18d75a1363
L3MVN_COMMIT=204250c26060f32e3fb4a3dbba196d2e97fcfc82
REDNET_GDRIVE_ID=1U0dS44DIPZ22nTjw0RfO431zV-lMPcvv
SRC=/content/mamba/envs/conav
ENV=/content/mamba/envs/mcoco
PY=$ENV/bin/python
$SRC/bin/python -c "import habitat_sim; assert habitat_sim.__version__ == '0.2.2'" || { echo "run conav_setup.sh first"; exit 1; }
SRC_ULTRA=$($SRC/bin/python -m pip show ultralytics 2>/dev/null | awk '/^Version:/{print $2}')
echo "conav env before: ultralytics $SRC_ULTRA"
if ! $PY -c "import detectron2, ultralytics; assert hasattr(ultralytics, 'YOLOv10')" 2>/dev/null; then
  rm -rf "$ENV" && cp -a "$SRC" "$ENV"
fi

[ -d /content/MCoCoNav ] || git clone -q https://github.com/FrankZxShen/MCoCoNav.git /content/MCoCoNav
git -C /content/MCoCoNav checkout -q -f "$MCOCO_COMMIT"

[ -d /content/habitat-lab-mcoco ] || git -C /content/habitat-lab worktree add -q -f /content/habitat-lab-mcoco tags/v0.2.2
git -C /content/habitat-lab-mcoco checkout -q -f tags/v0.2.2
cp -r /content/MCoCoNav/multi-robot-setting/habitat/. /content/habitat-lab-mcoco/habitat/
sed -i 's/)\.squeeze(1)\[:, ::-1\]/).reshape(-1, 3)[:, ::-1]/' /content/habitat-lab-mcoco/habitat/utils/visualizations/maps.py
$PY -m pip install -q -e /content/habitat-lab-mcoco

# YOLOv10's ultralytics fork replaces the pip one in this env; MCoCoNav imports it as detect.ultralytics
[ -d /content/yolov10 ] || git clone -q https://github.com/THU-MIG/yolov10.git /content/yolov10
git -C /content/yolov10 checkout -q -f "$YOLOV10_COMMIT"
# diagnostics (a Kaggle run lost the conav env's ultralytics during this step): where each env resolves
$PY -c "import sys; print('mcoco env prefix', sys.prefix)"; $SRC/bin/python -c "import sys; print('conav env prefix', sys.prefix)"
$PY -m pip show ultralytics 2>/dev/null | grep -i '^location' || true
$PY -m pip uninstall -y ultralytics || true
$SRC/bin/python -c "import ultralytics" 2>/dev/null && echo "conav env ultralytics kept" || echo "conav env ultralytics LOST after the mcoco uninstall"
$PY -m pip install -q --no-deps -e /content/yolov10
ln -sfn /content/yolov10/ultralytics /content/MCoCoNav/detect/ultralytics
touch /content/MCoCoNav/detect/__init__.py
$PY -m pip install -q "thop>=0.1.1" py-cpuinfo psutil "pandas>=1.1.4" "seaborn>=0.11.0" "huggingface-hub<0.25" \
  "safetensors<0.5" scikit-learn scikit-fmm==2023.4.2 ifcfg tensorboard "gdown==5.2.0"

# detectron2 from source, its C++ ops built for CPU: torch here is cu118 and the VM's nvcc is CUDA 12, which torch's
# extension builder refuses. Mask R-CNN's GPU path uses torchvision's ROIAlign / NMS, not these ops.
if ! $PY -c "import detectron2" 2>/dev/null; then
  CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 $PY -m pip install -q --no-build-isolation \
    "git+https://github.com/facebookresearch/detectron2.git@$DETECTRON2_COMMIT"
fi

mkdir -p /content/MCoCoNav/RedNet/model
ck=/content/MCoCoNav/RedNet/model/rednet_semmap_mp3d_40.pth
[ -s "$ck" ] || $PY -m gdown -q "$REDNET_GDRIVE_ID" -O "$ck"
ls -la "$ck"

cd /content/MCoCoNav
# MCoCoNav writes and reads img/legend.png (utils/visualization.py, agents/*.py); the folder is not in its repository
mkdir -p data/datasets img
ln -sfn /content/data/scene_datasets data/scene_datasets
ln -sfn /content/data/datasets/objectnav/hm3d/v2 data/datasets/objectnav_hm3d_v2
[ -s data/matterport_category_mappings.tsv ] || curl -sfL \
  "https://raw.githubusercontent.com/ybgdgh/L3MVN/$L3MVN_COMMIT/data/matterport_category_mappings.tsv" \
  -o data/matterport_category_mappings.tsv
$PY "$HERE/mcoco_patch.py" /content/MCoCoNav

# Weights MCoCoNav would fetch at start-up, fetched here with retries into the same caches: a Kaggle run (mcoco100a-1,
# 2026-12-08) died at main.py's YOLOv10.from_pretrained on a 10 s read timeout from the Hugging Face CDN, after the
# whole setup. mcoco_run.sh then runs main.py with HF_HUB_OFFLINE=1, so the run reads only these cached files.
fetched=""
for try in 1 2 3 4 5; do
  if HF_HUB_DOWNLOAD_TIMEOUT=60 $PY - <<'EOF'
from huggingface_hub import snapshot_download
from detectron2 import model_zoo
from detectron2.utils.file_io import PathManager
print("yolov10m", snapshot_download("jameslahm/yolov10m"))
url = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
print("mask r-cnn", PathManager.get_local_path(url))
EOF
  then fetched=1; break; fi
  echo "weights fetch failed (try $try), retrying"; sleep $((try * 20))
done
[ -n "$fetched" ] || { echo "WEIGHTS FETCH FAILED"; exit 1; }

$PY - <<'EOF'
import habitat, habitat_sim, torch, detectron2
from detect.ultralytics import YOLOv10
assert "habitat-lab-mcoco" in habitat.__file__, habitat.__file__
print("MCoCoNav env | habitat", habitat.__file__, "| habitat-sim", habitat_sim.__version__, "| torch", torch.__version__,
      "| detectron2", detectron2.__version__, "| cuda", torch.cuda.is_available())
EOF
# The conav env must stay as Co-NavGPT2 had it. MCoCoNav runs never use it (mcoco env + the system Python's Qwen
# server), so this is a warning, not a failure; checked from / so that no working directory shadows a package.
(cd / && $SRC/bin/python -c "import habitat, ultralytics; assert 'habitat-lab-mcoco' not in habitat.__file__; assert not hasattr(ultralytics, 'YOLOv10'); print('conav env unchanged:', habitat.__file__, ultralytics.__version__)")   || echo "WARNING: conav env check failed (ultralytics before: $SRC_ULTRA); MCoCoNav runs do not use that env"
(cd / && $PY -c "import ultralytics; assert hasattr(ultralytics, 'YOLOv10'), ultralytics.__file__; print('mcoco env ultralytics:', ultralytics.__file__)")
echo "MCOCO SETUP DONE"
