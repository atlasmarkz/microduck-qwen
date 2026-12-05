#!/usr/bin/env bash
# Habitat stage on the Co-NavGPT2 codebase (Yu et al.; https://github.com/ybgdgh/Co-NavGPT2, no licence: fetched here,
# never copied into this repository). Colab GPU runtime:
#
#   bash experiments/habitat/conav_setup.sh > /content/conav-setup.log 2>&1
#
# - Python 3.8 env (micromamba) with habitat-sim 0.2.2 (official conda package, headless, Bullet), habitat-lab v0.2.2
#   with Co-NavGPT2's multi-robot `habitat` package copied over it (its README says v0.2.1, but its tasks/nav/nav.py
#   needs Episode._reset_shortest_path_cache_hook, which only v0.2.2 / challenge-2022 has; MCoCoNav uses that tag too), torch 2.0.1 + cu118, Co-NavGPT2's requirements.
# - Co-NavGPT2 at a pinned commit in /content/Co-NavGPT2, with three install-time patches (sed, below): no cv2 windows
#   on a headless VM, and the VLM model name / endpoint from the environment (OPENAI_BASE_URL, CONAV_VLM_MODEL) so the
#   local Qwen3-VL-4B server (experiments/habitat/qwen_openai_server.py) replaces GPT-4o.
# - data/ links to the HM3D v0.2 data downloaded by hm3d_download.py (/content/data).
set -eu
CONAV_COMMIT=891ba09959278b666ef01a7f8b6c64f8fe8436cc
export MAMBA_ROOT_PREFIX=/content/mamba
MM=/content/micromamba/bin/micromamba
if [ -f /usr/lib64-nvidia/libEGL_nvidia.so.0 ] && ! ls /usr/share/glvnd/egl_vendor.d/*nvidia* > /dev/null 2>&1; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
if [ ! -x "$MM" ]; then
  mkdir -p /content/micromamba
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content/micromamba bin/micromamba
fi
if ! /content/mamba/envs/conav/bin/python -c "import habitat_sim; assert habitat_sim.__version__ == '0.2.2'" 2>/dev/null; then
  rm -rf /content/mamba/envs/conav
  $MM create -y -n conav -c conda-forge -c aihabitat python=3.8 "habitat-sim=0.2.2" withbullet headless
fi
PY=/content/mamba/envs/conav/bin/python
$PY -m pip install -q torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
[ -d /content/habitat-lab ] || git clone -q https://github.com/facebookresearch/habitat-lab.git /content/habitat-lab
git -C /content/habitat-lab checkout -q -f tags/v0.2.2
[ -d /content/Co-NavGPT2 ] || git clone -q https://github.com/ybgdgh/Co-NavGPT2.git /content/Co-NavGPT2
git -C /content/Co-NavGPT2 checkout -q "$CONAV_COMMIT"
cp -r /content/Co-NavGPT2/multi-robot-setting/habitat/. /content/habitat-lab/habitat/
# habitat-lab v0.2.2 (MIT) squeezes cv2.applyColorMap's output on an axis newer OpenCV no longer has: make it shape-free.
sed -i 's/)\.squeeze(1)\[:, ::-1\]/).reshape(-1, 3)[:, ::-1]/' /content/habitat-lab/habitat/utils/visualizations/maps.py
grep -n -A2 "COLORMAP_JET" /content/habitat-lab/habitat/utils/visualizations/maps.py | head -6
$PY -m pip install -q -e /content/habitat-lab
$PY -m pip install -q -r /content/Co-NavGPT2/requirements.txt
cd /content/Co-NavGPT2
# Patches (install time only): headless VM, local VLM endpoint/model.
sed -i 's/^\(\s*\)cv2.imshow(/\1pass  # cv2.imshow(/; s/^\(\s*\)cv2.waitKey(1)/\1pass  # cv2.waitKey(1)/' utils/chat_utils.py
sed -i "s/model='gpt-4o'/model=__import__('os').environ.get('CONAV_VLM_MODEL', 'gpt-4o')/" utils/chat_utils.py
# Frontier IDs on the candidate maps are drawn with arial.ttf (not on Linux): Liberation Sans is metric-compatible.
apt-get -qq update > /dev/null && apt-get -qq -y install fonts-liberation > /dev/null
cp -f /usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf /content/Co-NavGPT2/arial.ttf
mkdir -p data/datasets
ln -sfn /content/data/scene_datasets data/scene_datasets
ln -sfn /content/data/datasets/objectnav/hm3d/v2 data/datasets/objectnav_hm3d_v2
$PY - <<'EOF'
import habitat_sim, habitat, torch
print("habitat-sim", habitat_sim.__version__, "| habitat-lab", habitat.__version__, "| torch", torch.__version__,
      "| cuda", torch.cuda.is_available())
EOF
echo "CONAV SETUP DONE"
