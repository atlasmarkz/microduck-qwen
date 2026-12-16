"""Replay a recorded multi-MicroDuck team episode as a GIF, from the poses it logged (nothing is re-run).

    python -m microduck_qwen.team_replay runs/multi-dev/select/cost_utility-k2/seed-125004 --output assets/x.gif

Every duck's trunk pose and joint angles are logged at ~10 Hz during the run (`<duck>-states.jsonl`); this rebuilds
the same MuJoCo world from the episode's scene file, puts every duck in its logged pose frame by frame and renders a
chase view per duck next to a top-down map with the ducks' tracks, the target ball and each duck's current skill.
What the GIF shows is therefore exactly the evaluated episode.
"""

import argparse
import bisect
import json
import math
import os
from pathlib import Path
import sys

from . import ROOT

TRAIL = [(242, 140, 40), (40, 170, 230), (210, 70, 170), (60, 180, 90)]
SKILL = {"explore": "explore", "approach": "approach", "return_home": "return", "stop": "STOP", "done": "DONE",
         "search": "search", "move": "move", "turn": "turn"}


def load_states(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["t"] for r in rows], rows


def at(times, rows, t):
    return rows[max(bisect.bisect_right(times, t) - 1, 0)]


def yaw_of(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def decisions(path):
    episode = json.loads(path.read_text(encoding="utf-8"))
    return [(s.get("decided_sim_time") or s["sim_time"], s["prediction"]["action"]) for s in episode["steps"]]


def skill_at(steps, t):
    current = None
    for when, action in steps:
        if when <= t:
            current = action
    if current is None:
        return "thinking"
    text = SKILL.get(current.get("action"), current.get("action"))
    return f"{text} {current['color']}" if current.get("color") and current.get("action") in ("explore", "approach") else text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episode", type=Path, help="a seed-<N> directory written by team_run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=6.0, help="playback speed-up")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--label", default="", help="method name shown in the header")
    parser.add_argument("--colors", type=int, default=128)
    parser.add_argument("--result", default="", help="scored outcome shown on the last frame, e.g. 'success, SPL 0.75'")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    scene_path = args.episode / "simulator-0.scene.json"
    os.environ["MICRODUCK_VISION_SCENE"] = str(scene_path.resolve())
    os.environ.pop("MICRODUCK_COLLECT_GT", None)
    sys.path.insert(0, str(ROOT / "runs/upstream/microduck_rl-develop/src"))
    import mujoco
    from PIL import Image, ImageDraw

    from .demo_gif import load_font
    from .sim_body import configure_body

    team_dir = args.episode / "team"
    team = json.loads((team_dir / "team.json").read_text(encoding="utf-8"))
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    ducks = int(team["ducks"])
    server = configure_body()
    world = server.World(server.DEFAULT_SCENE, ducks)
    bodies = [server.Body(world, i) for i in range(ducks)]
    states = [load_states(team_dir / f"duck-{i}-states.jsonl") for i in range(ducks)]
    steps = [decisions(team_dir / f"duck-{i}" / "episode.json") for i in range(ducks)]
    declaration = team.get("declaration") or {}
    errors = team.get("duck_errors") or [None] * ducks
    start = min(times[0] for times, _ in states)
    end = max(times[-1] for times, _ in states)

    panel_w, panel_h, map_px, header = 400, 225, 2 * 225, 58
    model = world.model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, panel_w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, panel_h)
    renderer = mujoco.Renderer(model, height=panel_h, width=panel_w)
    cameras, azimuth = [], [None] * ducks
    for _ in range(ducks):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance, camera.elevation = 1.3, -45
        cameras.append(camera)

    x0, x1, y0, y1 = scene["bounds"]
    pad = 12

    def to_px(x, y):  # top-down: +x right, +y up
        s = (map_px - 2 * pad) / max(x1 - x0, y1 - y0)
        return pad + (x - x0) * s, map_px - pad - (y - y0) * s

    target = next((o for o in scene["objects"].values() if o.get("color") == team["color"]), None)
    base = Image.new("RGB", (map_px, map_px), (246, 246, 242))
    draw = ImageDraw.Draw(base)
    for wall in scene.get("walls", []):
        draw.line([to_px(wall["x1"], wall["y1"]), to_px(wall["x2"], wall["y2"])], fill=(70, 70, 80), width=4)
    for obj in scene.get("obstacles", []):
        cx, cy = to_px(obj["x"], obj["y"])
        r = max(obj["radius"] * (map_px - 2 * pad) / max(x1 - x0, y1 - y0), 2)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 170, 110))
    for obj in scene["objects"].values():
        cx, cy = to_px(obj["x"], obj["y"])
        rgb = tuple(int(255 * c) for c in obj.get("rgba", [0.5, 0.5, 0.5, 1])[:3])
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=rgb, outline=(30, 30, 30))
    if target is not None:
        cx, cy = to_px(target["x"], target["y"])
        draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], outline=(220, 30, 30), width=2)

    # The map's few small marks (balls, tracks, target ring) lose their colours in an adaptive palette: reserve them.
    reserved = {(220, 30, 30), (200, 170, 110), *TRAIL[:ducks]}
    reserved |= {tuple(int(255 * c) for c in o.get("rgba", [0.5, 0.5, 0.5, 1])[:3]) for o in scene["objects"].values()}

    def to_palette(canvas):
        count = args.colors - len(reserved)
        flat = canvas.quantize(colors=count).getpalette()[:3 * count]
        flat += [c for rgb in sorted(reserved) for c in rgb]
        holder = Image.new("P", (1, 1))
        holder.putpalette(flat + flat[:3] * (256 - len(flat) // 3))
        return canvas.quantize(palette=holder, dither=Image.Dither.NONE)

    font, small, bold = load_font(15), load_font(13), load_font(17, bold=True)
    width = panel_w + map_px
    height = header + max(map_px, panel_h * ducks)
    frames, stamps, t = [], [], start
    tracks = [[] for _ in range(ducks)]
    while t <= end + 1e-9:
        poses = [at(times, rows, t) for times, rows in states]
        for body, pose in zip(bodies, poses):
            world.data.qpos[body.trunk:body.trunk + 3] = pose["xyz"]
            world.data.qpos[body.trunk + 3:body.trunk + 7] = pose["quat"]
            for slot, wire in enumerate(body.to_wire):
                world.data.qpos[body.qpos_adr[slot]] = pose["joints"][wire]
        mujoco.mj_forward(model, world.data)
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        for i, pose in enumerate(poses):
            yaw = math.degrees(yaw_of(pose["quat"]))
            azimuth[i] = yaw if azimuth[i] is None else azimuth[i] + 0.35 * ((yaw - azimuth[i] + 180) % 360 - 180)
            cameras[i].lookat[:] = [pose["xyz"][0], pose["xyz"][1], 0.08]
            cameras[i].azimuth = azimuth[i]
            renderer.update_scene(world.data, camera=cameras[i])
            view = Image.fromarray(renderer.render())
            ImageDraw.Draw(view).rectangle([0, 0, panel_w - 1, panel_h - 1], outline=TRAIL[i], width=4)
            label = ImageDraw.Draw(view)
            last = t + args.speed / args.fps > end
            text = f"duck {i}: {skill_at(steps[i], math.inf if last else t)}"
            if t > states[i][0][-1] + 0.5 and declaration.get("duck") != i:
                reason = (errors[i] or "").replace("skill failed: ", "")
                text = f"duck {i}: idle ({reason})" if reason else f"duck {i}: cancelled (teammate declared)"
            label.rectangle([6, 6, 12 + 8 * len(text), 28], fill=(255, 255, 255))
            label.text((10, 8), text, fill=TRAIL[i], font=small)
            canvas.paste(view, (0, header + i * panel_h))
            tracks[i].append(to_px(*pose["xyz"][:2]))
        top = base.copy()
        tdraw = ImageDraw.Draw(top)
        for i, pose in enumerate(poses):
            if len(tracks[i]) > 1:
                tdraw.line(tracks[i], fill=TRAIL[i], width=3)
            cx, cy = tracks[i][-1]
            yaw = yaw_of(pose["quat"])
            tdraw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=TRAIL[i], outline=(20, 20, 20))
            tdraw.line([cx, cy, cx + 12 * math.cos(yaw), cy - 12 * math.sin(yaw)], fill=(20, 20, 20), width=2)
        canvas.paste(top, (panel_w, header))
        hdraw = ImageDraw.Draw(canvas)
        layout = args.episode.name.split("-")[-1]
        split = "held-out" if int(layout) >= 130000 else "dev"  # PROTOCOL-MULTI.md section 4
        title = f"{args.label or team['arm']}  ·  {ducks} MicroDuck{'s' if ducks > 1 else ''}  ·  {split} layout {layout}"
        hdraw.text((10, 6), title, fill=(20, 20, 30), font=bold)
        hdraw.text((10, 32), f"“{team['instruction']}”   target: {team['color']} ball (red ring)", fill=(60, 60, 70), font=font)
        hdraw.text((width - 150, 8), f"sim {t - start:5.1f} s  ×{args.speed:g}", fill=(60, 60, 70), font=font)
        if t + args.speed / args.fps > end and args.result:
            if declaration:
                banner = f"duck {declaration.get('duck')} declares {declaration.get('action')}: {args.result}"
            else:
                banner = f"no duck declared arrival: {args.result}"
            hdraw.rectangle([panel_w + 10, header + 8, panel_w + 20 + 9 * len(banner), header + 34], fill=(255, 255, 255),
                            outline=(30, 30, 30))
            hdraw.text((panel_w + 16, header + 11), banner, fill=(20, 20, 30), font=font)
        frames.append(to_palette(canvas))
        stamps.append(t)
        t += args.speed / args.fps
    duration = int(1000 / args.fps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=[duration] * (len(frames) - 1) + [2500],
                   loop=0, optimize=True)
    print(f"GIF {args.output} {len(frames)} frames, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
