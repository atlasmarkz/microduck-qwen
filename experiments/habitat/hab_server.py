"""Habitat ObjectNav simulator server (runs in the habitat Python 3.9 env; the agent runs in another Python).

    /content/mamba/envs/hab/bin/python hab_server.py --split val --port 7950 [--data /content/data]

Task parameters come unchanged from habitat-lab's benchmark config `benchmark/nav/objectnav/objectnav_hm3d.yaml`
(success 0.1 m, 500 steps, forward 0.25 m, turn 30 deg, look up/down 30 deg, agent 0.88 m / 0.18 m, RGB-D 640 x 480,
HFOV 79 deg, GPS + compass); only the dataset path points at HM3D v2 (ObjectNav v2 episodes, HM3D v0.2 scenes).

Protocol: multiprocessing.connection (pickled dicts of builtin types only, so the two Python versions interoperate).
  {"op": "info"}                       -> {"episodes": n, "config": {...}}
  {"op": "reset", "index": i}          -> observation of episode i (dataset order)
  {"op": "step", "action": "move_forward" | "turn_left" | "turn_right" | "look_up" | "look_down" | "stop"}
                                       -> observation (+ "done")
  {"op": "metrics"}                    -> habitat metrics of the current episode
  {"op": "close"}
Observations: rgb (uint8 H x W x 3) and depth (float32 H x W, metres) as raw bytes with their shape, gps, compass,
the goal category, episode id, scene id and the number of steps taken.
"""

import argparse
import glob
import os
from multiprocessing.connection import Listener

import numpy as np

import habitat
from habitat.config.default import get_config
from omegaconf import OmegaConf


def build_config(data, split, scenes=None):
    config = get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml")
    OmegaConf.set_readonly(config, False)
    config.habitat.dataset.data_path = f"{data}/datasets/objectnav/hm3d/v2/{{split}}/{{split}}.json.gz"
    config.habitat.dataset.scenes_dir = f"{data}/scene_datasets"
    config.habitat.dataset.split = split
    scene_split = "val" if split.startswith("val") else split      # val_mini episodes use val scenes
    configs = glob.glob(f"{data}/scene_datasets/hm3d_v0.2/hm3d_annotated_{scene_split}_basis.scene_dataset_config.json")
    config.habitat.simulator.scene_dataset = configs[0]
    config.habitat.environment.iterator_options.shuffle = False
    if scenes:
        config.habitat.dataset.content_scenes = scenes    # e.g. the train-split development scenes on disk
    return config


def depth_metres(depth, sensor):
    d = depth[..., 0].astype(np.float32)
    if sensor.normalize_depth:
        d = sensor.min_depth + d * (sensor.max_depth - sensor.min_depth)
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--port", type=int, default=7950)
    parser.add_argument("--data", default=os.environ.get("HABITAT_DATA", "/content/data"))
    parser.add_argument("--scenes", default="", help="comma-separated scene names (content_scenes); default all")
    args = parser.parse_args()
    config = build_config(args.data, args.split, [s for s in args.scenes.split(",") if s] or None)
    env = habitat.Env(config=config)
    episodes = list(env.episodes)
    sim = config.habitat.simulator
    depth_sensor = sim.agents.main_agent.sim_sensors.depth_sensor
    rgb_sensor = sim.agents.main_agent.sim_sensors.rgb_sensor
    info = {"episodes": len(episodes), "config": {
        "success_distance": config.habitat.task.measurements.success.success_distance,
        "max_episode_steps": config.habitat.environment.max_episode_steps,
        "forward_step_size": sim.forward_step_size, "turn_angle": sim.turn_angle, "tilt_angle": sim.get("tilt_angle"),
        "agent_height": sim.agents.main_agent.height, "agent_radius": sim.agents.main_agent.radius,
        "width": rgb_sensor.width, "height": rgb_sensor.height, "hfov": rgb_sensor.hfov,
        "camera_height": list(rgb_sensor.position)[1], "min_depth": depth_sensor.min_depth,
        "max_depth": depth_sensor.max_depth, "dataset": config.habitat.dataset.data_path,
        "scene_dataset": sim.scene_dataset}}
    steps = 0

    def packet(obs, done=False):
        rgb = obs["rgb"]
        depth = depth_metres(obs["depth"], depth_sensor)
        episode = env.current_episode
        return {"rgb": rgb.tobytes(), "rgb_shape": list(rgb.shape), "depth": depth.tobytes(),
                "depth_shape": list(depth.shape), "gps": [float(v) for v in obs["gps"]],
                "compass": float(obs["compass"][0]), "goal": episode.object_category,
                "episode_id": str(episode.episode_id), "scene_id": os.path.basename(episode.scene_id),
                "steps": steps, "done": bool(done or env.episode_over)}

    print(f"HAB SERVER READY port {args.port} episodes {len(episodes)}", flush=True)
    with Listener(("127.0.0.1", args.port), authkey=b"microduck-habitat") as listener:
        while True:
            with listener.accept() as conn:
                try:
                    while True:
                        request = conn.recv()
                        op = request["op"]
                        if op == "info":
                            conn.send(info)
                        elif op == "reset":
                            env.episode_iterator = iter([episodes[int(request["index"])]])
                            steps = 0
                            conn.send(packet(env.reset()))
                        elif op == "step":
                            obs = env.step(request["action"])
                            steps += 1
                            conn.send(packet(obs))
                        elif op == "metrics":
                            conn.send({k: (float(v) if isinstance(v, (int, float, np.floating)) else None)
                                       for k, v in env.get_metrics().items() if not isinstance(v, dict)})
                        elif op == "close":
                            conn.send({"ok": True})
                            env.close()
                            return
                except EOFError:
                    continue


if __name__ == "__main__":
    main()
