#!/usr/bin/env bash
# Habitat environment on a Colab GPU runtime: habitat-sim (official conda package, headless, with Bullet) and
# habitat-lab in their own Python (micromamba), separate from the runtime's Python.
#
#   bash experiments/habitat/hab_setup.sh > /content/hab-setup.log 2>&1
#
# Env: HABITAT_SIM_VERSION (default 0.3.3), PYVER (default 3.9). The agent (Qwen, detector) runs in the runtime Python
# and talks to the simulator process in this environment over a socket.
set -eu
SIM=${HABITAT_SIM_VERSION:-0.3.3}
PYVER=${PYVER:-3.9}   # habitat-sim 0.3.3 conda builds (headless, withbullet) exist for Python 3.9 only
export MAMBA_ROOT_PREFIX=/content/mamba
MM=/content/micromamba/bin/micromamba
# Colab registers only Mesa's EGL vendor; habitat-sim's windowless EGL context needs the NVIDIA one to find the GPU.
if [ -f /usr/lib64-nvidia/libEGL_nvidia.so.0 ] && ! ls /usr/share/glvnd/egl_vendor.d/*nvidia* > /dev/null 2>&1; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}'     > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
if [ ! -x "$MM" ]; then
  mkdir -p /content/micromamba
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content/micromamba bin/micromamba
fi
echo "available habitat-sim: $($MM search -c aihabitat habitat-sim 2>/dev/null | grep -E '^ *habitat-sim' | awk '{print $2}' | sort -u | tr '\n' ' ')"
if [ ! -x /content/mamba/envs/hab/bin/python ]; then
  $MM create -y -q -n hab -c conda-forge -c aihabitat "python=$PYVER" "habitat-sim=$SIM" withbullet headless
fi
PY=/content/mamba/envs/hab/bin/python
# habitat-lab is not on PyPI under the plain version; install the tagged source, then restore habitat-sim's pinned Pillow.
$PY -m pip install -q "git+https://github.com/facebookresearch/habitat-lab.git@v$SIM#subdirectory=habitat-lab"
$PY -m pip install -q "pillow==10.4.0"
$PY - <<'EOF'
import importlib.metadata as m, habitat_sim
print("habitat-sim", habitat_sim.__version__, "| habitat-lab", m.version("habitat-lab"), "| cuda", habitat_sim.cuda_enabled)
import habitat, os
root = os.path.dirname(habitat.__file__)
for dirpath, _, files in os.walk(os.path.join(root, "config")):
    for f in files:
        if "objectnav" in f and "hm3d" in f:
            print("config", os.path.relpath(os.path.join(dirpath, f), root))
EOF
echo "HAB SETUP DONE"
