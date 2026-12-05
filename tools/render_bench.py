"""Time one RGB-D camera frame and one 20 ms physics tick of a benchmark world, per platform.

    python tools/render_bench.py SEED ROWS COLS DUCKS

Builds the same world as sim_native (scene from vision_world, ducks under upstream prefixes) and reports the median
and 95th-percentile time of a camera frame (RGB + depth, 640 x 360) and of world.step(4), plus the GL renderer.
"""

import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/upstream/microduck_rl-develop/src"))
os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
seed, rows, cols, ducks = (int(v) for v in sys.argv[1:5])

from microduck_qwen.vision_world import make_world  # noqa: E402

scene = make_world(seed, (rows, cols), 1.0)
path = Path(tempfile.mkdtemp()) / "scene.json"
path.write_text(json.dumps(scene), encoding="utf-8")
os.environ["MICRODUCK_VISION_SCENE"] = str(path)
from microduck_qwen.sim_body import configure_body  # noqa: E402

server = configure_body()
world = server.World(server.DEFAULT_SCENE, ducks)
bodies = [server.Body(world, i) for i in range(ducks)]
cameras = [server.Camera(world.model, b.prefix + "vision_camera") for b in bodies]
import mujoco  # noqa: E402
from OpenGL import GL  # noqa: E402

mujoco.mj_forward(world.model, world.data)
render, physics = [], []
for k in range(60):
    t = time.perf_counter()
    for cam in cameras:
        cam.render(world)
    render.append(time.perf_counter() - t)
    t = time.perf_counter()
    world.step(4)
    physics.append(time.perf_counter() - t)
try:
    renderer = GL.glGetString(GL.GL_RENDERER).decode()
except Exception as error:  # the context may not be current outside the renderer
    renderer = f"(unavailable: {type(error).__name__})"


def stats(xs):
    xs = sorted(xs[5:])
    return f"median {1000 * statistics.median(xs):.1f} ms, p95 {1000 * xs[int(0.95 * len(xs))]:.1f} ms"


print(f"world {rows}x{cols} ducks {ducks} | GL {renderer}")
print(f"camera frame (all ducks): {stats(render)} | physics tick (20 ms of sim): {stats(physics)}")
