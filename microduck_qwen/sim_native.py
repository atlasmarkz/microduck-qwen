"""Native MuJoCo viewer with the official ONNX gait and BAM motors; no robotd."""

import argparse
import json
import math
import os
from pathlib import Path
import socketserver
import sys
import threading
import time

from . import ROOT

POLICY_REVISION = "665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448"
DEFAULT_RL = ROOT / "runs/upstream/microduck_rl-develop"
DEFAULT_POLICY = ROOT / ".cache/hub/models--pollen-robotics--microduck-policies/snapshots" / POLICY_REVISION / "alpha_walking.onnx"


class Commands:
    def __init__(self):
        self.lock = threading.Lock()
        self.value = (0.0, 0.0, 0.0)
        self.updated = 0.0

    def set(self, params):
        if not isinstance(params, dict) or set(params) - {"vx", "vy", "vyaw"}:
            raise ValueError("Expected vx, vy, vyaw")
        values = tuple(params.get(k, 0.0) for k in ("vx", "vy", "vyaw"))
        if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > limit
               for v, limit in zip(values, (0.4, 0.0, 1.5))):
            raise ValueError("Velocity command outside simulation limits")
        with self.lock:
            self.value, self.updated = values, time.monotonic()

    def get(self):
        with self.lock:
            return self.value if time.monotonic() - self.updated < 0.5 else (0.0, 0.0, 0.0)


class ControlHandler(socketserver.StreamRequestHandler):
    def handle(self):
        while raw := self.rfile.readline(8193):
            request = {}
            try:
                if len(raw) > 8192:
                    raise ValueError("RPC frame too large")
                request = json.loads(raw)
                if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                    raise ValueError("Expected JSON-RPC 2.0")
                if request.get("method") == "robot.move":
                    self.server.commands.set(request.get("params", {}))
                elif request.get("method") == "robot.stop":
                    self.server.commands.set({})
                else:
                    raise ValueError("Only robot.move and robot.stop are supported")
                answer = {"jsonrpc": "2.0", "id": request.get("id"), "result": {"ok": True}}
            except (ValueError, TypeError) as error:
                self.server.commands.set({})
                answer = {"error": str(error)}
            if not isinstance(request, dict) or "id" in request or "error" in answer:
                self.wfile.write((json.dumps(answer) + "\n").encode())
                self.wfile.flush()


class Gait:
    def __init__(self, world, body, policy, commands, server):
        import numpy as np
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy), sess_options=options, providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = [world.model.actuator(i).name.removeprefix(body.prefix) for i in body.actuators]
        if metadata.get("joint_names", "").split(",") != names or self.session.get_inputs()[0].shape != [1, 61]:
            raise ValueError("Policy joint order or 61D observation contract does not match model")
        if (metadata.get("observation_names") != "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command"
                or float(metadata.get("action_scale", "nan")) != 1.0):
            raise ValueError("Policy observation order or action scale does not match this runner")
        self.world, self.body, self.commands, self.server = world, body, commands, server
        self.home = np.array([server.HOME_POSE[i] for i in body.to_wire], dtype=np.float32)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.gyro = world.model.sensor(body.prefix + "imu_ang_vel").adr[0]

    def update(self):
        import numpy as np

        world, body, data = self.world, self.body, self.world.data
        with world.lock:
            gravity = self.server.gravity_in_trunk(data.qpos[body.trunk + 3:body.trunk + 7])
            if data.qpos[body.trunk + 2] < 0.085 or gravity[2] > -0.65:
                raise RuntimeError("Robot fell or became unstable; restart the simulator")
            command = np.zeros(13, dtype=np.float32)
            command[:3] = self.commands.get()
            obs = np.concatenate((data.sensordata[self.gyro:self.gyro + 3], gravity,
                data.qpos[body.qpos_adr] - self.home, data.qvel[body.qvel_adr], self.last_action, command)).astype(np.float32)
            if obs.shape != (61,) or not np.isfinite(obs).all():
                raise RuntimeError("Invalid policy observation")
            action = self.session.run(None, {self.session.get_inputs()[0].name: obs[None]})[0][0]
            if action.shape != (14,) or not np.isfinite(action).all():
                raise RuntimeError("Invalid policy action")
            self.last_action = action.copy()
            body.bam.q_target[:] = self.home + action


# A side-by-side row across the heading first (no duck starts behind a teammate), then a second row behind it.
SPAWN_OFFSETS = ((0.0, 0.0), (0.0, -0.45), (0.0, 0.45), (0.0, -0.9), (0.0, 0.9),
                 (-0.45, -0.45), (-0.45, 0.45), (-0.45, -0.9), (-0.45, 0.9))
SPAWN_CLEARANCE_M = 0.35


def spawn_slots(scene, count):
    """Start positions of `count` ducks: duck 0 at the single-agent start (the origin), the others at the first
    offsets that stay inside the start room and clear of every ball, pillar and wall. Same heading for all."""
    if scene is None or count == 1:
        return [(0.0, 0.0)][:count]
    room = scene.get("room_size", 0.0)
    x0, _, y0, _ = scene["bounds"]
    r, c = scene.get("start_room", [0, 0])  # vision_world: row along y, column along x
    lo_x, lo_y = x0 + c * room, y0 + r * room

    def clear(x, y):
        if room and not (lo_x + 0.3 <= x <= lo_x + room - 0.3 and lo_y + 0.3 <= y <= lo_y + room - 0.3):
            return False
        for o in list(scene["objects"].values()) + scene.get("obstacles", []):
            if math.hypot(x - o["x"], y - o["y"]) < SPAWN_CLEARANCE_M + o["radius"]:
                return False
        for w in scene.get("walls", []):
            dx, dy = w["x2"] - w["x1"], w["y2"] - w["y1"]
            t = max(0.0, min(1.0, ((x - w["x1"]) * dx + (y - w["y1"]) * dy) / (dx * dx + dy * dy or 1)))
            if math.hypot(x - (w["x1"] + t * dx), y - (w["y1"] + t * dy)) < SPAWN_CLEARANCE_M:
                return False
        return True

    slots = [(0.0, 0.0)] + [(x, y) for x, y in SPAWN_OFFSETS[1:] if clear(x, y)]
    if len(slots) < count:
        raise RuntimeError(f"only {len(slots)} clear start slots for {count} ducks")
    return slots[:count]


class Spectator:
    """Audience-only chase camera behind and above the duck; its frames never reach the agent."""

    def __init__(self, world, body, width=640, height=360):
        import mujoco

        self.world, self.body = world, body
        self.renderer = mujoco.Renderer(world.model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        # 48 degrees down from 1.1 m keeps the 0.40 m walls from hiding the duck when it backs onto one.
        self.camera.distance, self.camera.elevation = 1.1, -48
        self.azimuth = None
        self.lock = threading.Lock()
        self.latest = None
        self.camera_jpeg, self.camera_stamp = None, None

    def render(self):
        import base64
        import io

        from PIL import Image

        with self.world.lock:
            data, trunk = self.world.data, self.body.trunk
            x, y = float(data.qpos[trunk]), float(data.qpos[trunk + 1])
            w, qx, qy, qz = data.qpos[trunk + 3:trunk + 7]
            yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
            # Ease toward the heading so turning in place does not whip the view around.
            self.azimuth = yaw if self.azimuth is None else self.azimuth + 0.35 * ((yaw - self.azimuth + 180) % 360 - 180)
            self.camera.lookat[:] = [x, y, 0.08]
            self.camera.azimuth = self.azimuth
            self.renderer.update_scene(data, camera=self.camera)
            stamp = time.time_ns()
        buffer = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(buffer, format="JPEG", quality=80)
        packet = {"wall_ns": stamp, "jpeg_b64": base64.b64encode(buffer.getvalue()).decode()}
        robot = self.body.camera.packet() if self.body.camera is not None and self.body.camera.latest else None
        if robot is not None and robot["wall_ns"] != self.camera_stamp:
            # Re-encode the agent's latest RGB once per new frame, so the audience view does not
            # have to fetch the full RGB-D packet (about 1 MB with depth) to show it.
            import zlib

            import numpy as np

            rgb = np.frombuffer(zlib.decompress(base64.b64decode(robot["rgb_zlib"])), dtype=np.uint8)
            frame = io.BytesIO()
            Image.fromarray(rgb.reshape(robot["height"], robot["width"], 3)).save(frame, format="JPEG", quality=80)
            self.camera_jpeg, self.camera_stamp = base64.b64encode(frame.getvalue()).decode(), robot["wall_ns"]
        if self.camera_jpeg is not None:
            packet.update(camera_jpeg_b64=self.camera_jpeg, camera_wall_ns=self.camera_stamp)
        with self.lock:
            self.latest = packet

    def packet(self):
        with self.lock:
            if self.latest is None:
                raise RuntimeError("spectator frame not ready")
            return dict(self.latest)

    def close(self):
        self.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--rl", type=Path, default=DEFAULT_RL)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--port", type=int, default=7821)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--collect-gt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--occlusion", choices=["none", "partial", "full", "absent"], default="none")
    parser.add_argument("--clutter", action="store_true", help="duplicate ball colors and add side pillars")
    parser.add_argument("--varied-colors", action="store_true", help="draw ball colours from red/blue/green/yellow instead of a fixed trio")
    parser.add_argument("--yellow-course", action="store_true", help="two/three yellow obstacles with room to pass and return")
    parser.add_argument("--world", type=int, nargs=2, metavar=("ROWS", "COLS"), help="multi-room world of ROWS x COLS rooms")
    parser.add_argument("--density", type=float, default=1.0, help="world clutter density 0..4")
    parser.add_argument("--ducks", type=int, default=1, choices=(1, 2, 3, 4),
                        help="MicroDucks in one shared world; duck i serves --port + i and --control-port + i")
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/simulator.json")
    parser.add_argument("--seconds", type=float, default=0, help="bounded smoke run; 0 keeps running")
    parser.add_argument("--async-physics", action="store_true",
                        help="step gait and physics on a real-time worker so slow (software) rendering cannot pause them")
    parser.add_argument("--spectator", action="store_true",
                        help="also render an audience-only third-person chase view, served as op 'spectator'")
    args = parser.parse_args()
    if args.yellow_course and (not args.vision or args.clutter or args.occlusion != "none"):
        parser.error("--yellow-course requires --vision and no ball occlusion/clutter flags")
    if args.world and (not args.vision or args.clutter or args.yellow_course or args.occlusion != "none" or args.varied_colors):
        parser.error("--world requires --vision and excludes the other scene profiles")
    args.control_port = args.control_port or args.port + 10
    if args.collect_gt and not args.vision:
        parser.error("--collect-gt requires --vision")
    if not args.rl.is_dir() or not args.policy.is_file():
        parser.error("Missing upstream source or policy; see README Windows simulation setup")
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and nonnegative")
    import mujoco
    import numpy as np
    from .sim_body import configure_body

    sys.path.insert(0, str(args.rl / "src"))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    scene_path = None
    if args.vision:
        from .vision_scene import make_scene
        from .vision_world import make_world

        scene_path = args.manifest.with_suffix(".scene.json")
        scene = (make_world(args.seed, tuple(args.world), args.density) if args.world else
                 make_scene(args.seed, args.occlusion, args.clutter, args.yellow_course, args.varied_colors))
        scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
        os.environ["MICRODUCK_VISION_SCENE"] = str(scene_path.resolve())
        if args.collect_gt:
            os.environ["MICRODUCK_COLLECT_GT"] = "1"
        else:
            os.environ.pop("MICRODUCK_COLLECT_GT", None)
    server = configure_body()
    world = server.World(server.DEFAULT_SCENE, args.ducks)
    slots = spawn_slots(scene if args.vision else None, args.ducks)
    bodies, gaits, commands_list = [], [], []
    for index, (x, y) in enumerate(slots):
        duck = server.Body(world, index)
        duck.place(None, server.HOME_TRUNK_Z, y)
        world.data.qpos[duck.trunk] = x  # Body.place sets only y; every duck faces +x like the single-agent start
        duck.remember()
        world.bodies.append(duck)
        bodies.append(duck)
    mujoco.mj_forward(world.model, world.data)
    for duck in bodies:
        duck_commands = Commands()
        commands_list.append(duck_commands)
        gaits.append(Gait(world, duck, args.policy, duck_commands, server))
        if args.vision:
            duck.camera = server.Camera(world.model, duck.prefix + "vision_camera")
    body, commands, gait = bodies[0], commands_list[0], gaits[0]  # duck 0 keeps the single-duck names
    spectator = Spectator(world, body) if args.spectator else None
    if spectator is not None:
        inner_dispatch = server.Handler.dispatch

        def dispatch(handler, robot, request):
            if request.get("op") == "spectator":
                return spectator.packet()
            return inner_dispatch(handler, robot, request)

        server.Handler.dispatch = dispatch
    next_spectator = 0.0
    servers, viewer = [], None
    manifest = args.manifest
    ready = False
    try:
        # Duck i: observer port --port + i, control port --control-port + i (duck 0 keeps the single-duck ports).
        for index, (duck, duck_commands) in enumerate(zip(bodies, commands_list)):
            observer_server = server.Server(("127.0.0.1", args.port + index), server.Handler)
            observer_server.body = duck
            servers.append(observer_server)
            control_server = server.Server(("127.0.0.1", args.control_port + index), ControlHandler)
            control_server.commands = duck_commands
            servers.append(control_server)
        if args.viewer:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(world.model, world.data)
            with viewer.lock():
                viewer.cam.lookat[:] = [0.5, 0.0, 0.12]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.4, 135, -25
                if args.world:  # frame the whole multi-room floor plan from above
                    bounds = json.loads(scene_path.read_text(encoding="utf-8"))["bounds"]
                    viewer.cam.lookat[:] = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0.0]
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.6 * max(bounds[1] - bounds[0], bounds[3] - bounds[2]), 90, -70
        for listener in servers:
            threading.Thread(target=listener.serve_forever, daemon=True).start()
        for duck in bodies:
            duck.set_torque(True)
        started = time.monotonic()
        tick = started
        next_image = 0.0
        stopped, errors, physics = threading.Event(), [], None
        camera_stats = {"frames": 0, "max_render_s": 0.0, "total_render_s": 0.0}
        next_report = started + 10
        if args.async_physics:
            def step_physics():
                # Same 50 Hz control tick as the synchronous loop; OpenGL stays on the main thread.
                deadline = time.monotonic()
                try:
                    while not stopped.is_set():
                        for duck_gait in gaits:
                            duck_gait.update()
                        world.step(4)
                        deadline += 0.02
                        slack = deadline - time.monotonic()
                        if slack > 0:
                            stopped.wait(slack)
                        elif slack < -0.25:
                            deadline = time.monotonic()  # behind real time: do not burst-catch-up
                except BaseException as error:
                    errors.append(error)
                    stopped.set()

            physics = threading.Thread(target=step_physics, name="physics", daemon=True)
            physics.start()
        while args.seconds == 0 or time.monotonic() - started < args.seconds:
            if viewer is not None and not viewer.is_running():
                break
            if physics is None:
                for duck_gait in gaits:
                    duck_gait.update()
                world.step(4)
            elif errors:
                raise errors[0]
            if body.camera is not None and time.monotonic() >= next_image:
                render_started = time.monotonic()
                for duck in bodies:
                    duck.camera.render(world)
                # 0.2 s gap (5 Hz) as in the experiments; demo mode (--spectator) on a fast GPU
                # renders the robot camera at 10 Hz. Software GL keeps the 0.2 s gap.
                fast = spectator is not None and time.monotonic() - render_started < 0.05
                next_image = time.monotonic() + (0.1 if fast else 0.2)
                if physics is not None:
                    render_s = time.monotonic() - render_started
                    camera_stats["frames"] += 1
                    camera_stats["max_render_s"] = max(camera_stats["max_render_s"], render_s)
                    camera_stats["total_render_s"] += render_s
                    if time.monotonic() >= next_report:
                        # Host diagnostics for slow (e.g. Colab software-GL) runs; physics should track wall time.
                        print(json.dumps({"wall_s": round(time.monotonic() - started, 1),
                                          "sim_time": round(float(world.data.time), 1), **camera_stats}), flush=True)
                        next_report = time.monotonic() + 10
            if spectator is not None and time.monotonic() >= next_spectator:
                spectator_started = time.monotonic()
                spectator.render()
                # Up to 15 Hz on a GPU so the chase view reads as motion; on software GL back off
                # to half duty so the agent's own camera keeps its cadence.
                next_spectator = time.monotonic() + max(1 / 15, 2 * (time.monotonic() - spectator_started))
            if viewer is not None:
                viewer.sync()
            if not ready and world.data.time >= 4.0:
                duck_entries = []
                for index, duck in enumerate(bodies):
                    duck_sensor = duck.sensors()
                    if duck_sensor["trunk_z"] < 0.095 or duck_sensor["imu"]["gravity"][2] > -0.9:
                        raise RuntimeError(f"Robot {index} did not stabilize")
                    qw, qx, qy, qz = duck_sensor["imu"]["quat"]
                    duck_entries.append({"index": index, "port": args.port + index,
                                         "socket": ["127.0.0.1", args.control_port + index],
                                         "home_pose": {"x": duck_sensor["trunk"][0], "y": duck_sensor["trunk"][1],
                                                       "yaw": math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))}})
                sensor = body.sensors()
                manifest.parent.mkdir(exist_ok=True)
                w, x, y, z = sensor["imu"]["quat"]
                manifest.write_text(json.dumps({"backend": "native-onnx-bam", "port": args.port,
                    "socket": ["127.0.0.1", args.control_port], "viewer": args.viewer,
                    "vision": args.vision, "seed": args.seed, "occlusion": args.occlusion,
                    "clutter": args.clutter,
                    "varied_colors": args.varied_colors,
                    "yellow_course": args.yellow_course,
                    "world": args.world,
                    "scene_file": str(scene_path.resolve()) if scene_path else None,
                    "collection_ground_truth": args.collect_gt,
                    "policy": args.policy.resolve().relative_to(ROOT).as_posix(),
                    "home_pose": {"x": sensor["trunk"][0], "y": sensor["trunk"][1],
                        "yaw": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))},
                    "ducks": duck_entries,
                    "note": "Simulation-only TCP controller; official ONNX gait and BAM motors; no robotd."}, indent=2) + "\n", encoding="utf-8")
                ready = True
                print("READY: native MuJoCo simulation; run CLI commands in a second terminal.", flush=True)
            if physics is None:
                tick += 0.02
                time.sleep(max(0.0, tick - time.monotonic()))
            elif stopped.wait(0.02):
                raise errors[0] if errors else RuntimeError("physics worker stopped")
        print(json.dumps({"ready": ready, "sim_time": world.data.time, "trunk": body.sensors()["trunk"]}), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stopped.set()
        if physics is not None:
            physics.join(timeout=2)
        for duck_commands in commands_list:
            duck_commands.set({})
        if viewer is not None:
            viewer.close()
        for duck in bodies:
            if duck.camera is not None:
                duck.camera.renderer.close()
        if spectator is not None:
            spectator.close()
        for listener in servers:
            listener.server_close()
        if ready:
            manifest.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
