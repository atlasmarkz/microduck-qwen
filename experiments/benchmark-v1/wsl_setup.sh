#!/usr/bin/env bash
# Prepare the local WSL2 Ubuntu (root) for experiments/benchmark-v1, mirroring colab_setup.py: same paths
# (/content/microduck-qwen), same Python (3.13), same pinned commit, adapter hash and data split files.
#
#   wsl -d Ubuntu -u root -- bash /mnt/e/Code/microduck-qwen/experiments/benchmark-v1/wsl_setup.sh COMMIT SPLITS_TAR
#
# COMMIT: git commit to check out. SPLITS_TAR: path (inside WSL) of the uploaded split files (manifest + jsonl).
# The 8.3 GB Qwen3-VL-4B snapshot is copied from the Windows checkout instead of downloaded again.
set -eu
commit=${1:?commit}; splits=${2:?splits tar}
win=/mnt/e/Code/microduck-qwen
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq -y install git curl ca-certificates libegl1 libgl1 libglx-mesa0 libegl-mesa0 mesa-utils fonts-wqy-zenhei > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null
export PATH=$HOME/.local/bin:$PATH
mkdir -p /content
[ -d /content/microduck-qwen ] || git clone -q https://github.com/atlasmarkz/microduck-qwen.git /content/microduck-qwen
git -C /content/microduck-qwen fetch -q origin
git -C /content/microduck-qwen checkout -q "$commit"
cp -f "$splits" /content/splits.tar
cd /content/microduck-qwen
[ -x .venv/bin/python ] || uv venv -q --seed --python 3.13 .venv
snap=.cache/vlm-torch-hub/models--Qwen--Qwen3-VL-4B-Instruct
if [ ! -d "$snap" ]; then mkdir -p .cache/vlm-torch-hub; cp -r "$win/$snap" "$snap"; fi
# colab_setup.py keeps the runtime's own torch/torchvision; pin the Colab runtime's versions so both platforms match.
.venv/bin/python -m pip install -q "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
BENCH_COMMIT=$commit .venv/bin/python -u experiments/benchmark-v1/colab_setup.py
.venv/bin/python -m pip install -q "numpy==2.4.6" "pillow==11.3.0"
# GPU rendering in WSL2: headless EGL through Mesa's D3D12 driver (otherwise EGL falls back to llvmpipe).
echo "run with: EGL_PLATFORM=surfaceless GALLIUM_DRIVER=d3d12 MUJOCO_GL=egl"
echo "WSL SETUP DONE $(git rev-parse --short HEAD) $(.venv/bin/python --version)"
