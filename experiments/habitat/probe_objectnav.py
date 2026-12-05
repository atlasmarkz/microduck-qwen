"""First check of HM3D ObjectNav v2 in habitat-lab (runs in the habitat Python 3.9 env, cwd /content).

Prints the task parameters exactly as habitat-lab's benchmark config sets them (success distance, step limit, sensors,
embodiment, actions), the val split size, then steps one episode with a fixed action pattern and times it.
"""

import glob
import json
import os
import time

import habitat
from habitat.config.default import get_config
from omegaconf import OmegaConf

DATA = os.environ.get("HABITAT_DATA", "/content/data")
for p in sorted(glob.glob(f"{DATA}/scene_datasets/hm3d_v0.2/*"))[:8]:
    print("scene_datasets entry:", os.path.relpath(p, DATA))
configs = glob.glob(f"{DATA}/scene_datasets/hm3d_v0.2/**/*.scene_dataset_config.json", recursive=True)
print("scene dataset configs:", [os.path.relpath(c, DATA) for c in configs])

config = get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml")
OmegaConf.set_readonly(config, False)
ds = config.habitat.dataset
print("config data_path:", ds.data_path, "| scenes_dir:", ds.scenes_dir, "| split:", ds.split)
print("config scene_dataset:", config.habitat.simulator.scene_dataset)
ds.data_path = f"{DATA}/datasets/objectnav/hm3d/v2/{{split}}/{{split}}.json.gz"
ds.scenes_dir = f"{DATA}/scene_datasets"
ds.split = "val"
val_config = [c for c in configs if "val" in os.path.basename(c)] or configs
config.habitat.simulator.scene_dataset = val_config[0]
task = config.habitat.task
print("success_distance:", task.measurements.success.success_distance,
      "| max_episode_steps:", config.habitat.environment.max_episode_steps)
print("actions:", list(task.actions.keys()))
sim = config.habitat.simulator
print("forward_step_size:", sim.forward_step_size, "| turn_angle:", sim.turn_angle)
agent = sim.agents.main_agent
print("agent height/radius:", agent.height, agent.radius)
for name, s in agent.sim_sensors.items():
    print("sensor", name, s.width, "x", s.height, "hfov", s.get("hfov"), "pos", list(s.position))
print("lab sensors:", list(task.lab_sensors.keys()))

env = habitat.Env(config=config)  # needs the NVIDIA EGL vendor (hab_setup.sh)
print("val episodes:", len(env.episodes), "| scenes:", len({e.scene_id for e in env.episodes}))
cats = {}
for e in env.episodes:
    cats[e.object_category] = cats.get(e.object_category, 0) + 1
print("categories:", json.dumps(cats))
t0 = time.time()
obs = env.reset()
t_reset = time.time() - t0
print("episode:", env.current_episode.episode_id, env.current_episode.object_category,
      "| obs:", {k: getattr(v, "shape", v) for k, v in obs.items()})
pattern = ["move_forward"] * 3 + ["turn_left"] * 2
steps, t0 = 0, time.time()
while not env.episode_over and steps < 200:
    obs = env.step(pattern[steps % len(pattern)])
    steps += 1
dt = time.time() - t0
print(f"reset {t_reset:.2f} s, {steps} steps in {dt:.2f} s ({steps / dt:.1f} steps/s)")
print("metrics:", {k: v for k, v in env.get_metrics().items() if not isinstance(v, dict)})
env.close()
print("PROBE DONE")
