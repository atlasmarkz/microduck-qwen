"""Cloud worker for the Habitat runs (Kaggle and Modal), started with a job by kaggle_launch.py (a private Kaggle script
kernel, GPU T4 x2, internet on) or modal_launch.py (a Modal T4 function). Everything is installed per session exactly
as on Colab (same scripts, same pins).

JOB (written in by kaggle_launch.py):
  name        output folder under out_root
  platform    "kaggle" | "modal" (recorded in every episode record)
  out_root    /kaggle/working (Kaggle's saved outputs) or the Modal volume mount
  commit      microduck-qwen commit whose files are bundled into the kernel (BUNDLE; the repository is private, so the
              kernel needs no GitHub credentials)
  mode        "probe": hardware, EGL + habitat-sim rendering on a public test scene, the Qwen server's chat and
              /v1/score endpoints (no HM3D, no secrets);
              "run": conav_par.sh over HM3D v0.2 val (downloaded with the user's Matterport token, read from this
              kernel's Kaggle Secrets MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET and passed only to the download
              process; never printed). On Modal the same two values arrive as environment variables from the user's
              Modal secret and are removed from the environment before anything else starts
              "detprobe": the detector-only probe on train scenes (detector_probe.py; no navigation, no Qwen server)
  run         {"split", "agents", "P", "planner", "scenes": [...], "max_episodes", "env": {...}}
  deadline_h  a run is stopped this many hours after the session starts, so finished episodes are saved inside
              Kaggle's session limit (episodes.jsonl is appended per episode)

Agent-side packages are pinned to the Colab VM's versions (COLAB below), so Qwen sees identical inputs; the GPU is a
T4 as on Colab. Each platform is admitted only after its outcomes match Colab's on the same episodes.
"""

import base64
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request

JOB = {}  # written by kaggle_launch.py
# base64 tar.gz of the needed paths at JOB["commit"] (the repository is private)
BUNDLE = ""  # written by kaggle_launch.py

START = time.time()
# Modal: the token arrives in the environment (the user's Modal secret); take it out before any child process starts
TOKEN = {k: os.environ.pop(k) for k in ("MATTERPORT_TOKEN_ID", "MATTERPORT_TOKEN_SECRET") if k in os.environ}
PLATFORM = JOB.get("platform", "kaggle")
WORK = JOB.get("out_root", "/kaggle/working") + "/" + JOB["name"]
REPO = "/content/microduck-qwen"
# the Colab VM's agent-side versions (2026-12-06, conav-h; torch from the PyTorch index matching the driver)
COLAB = {"torch": "2.14.1", "torchvision": "0.29.1", "accelerate": "1.16.0", "huggingface-hub": "1.33.0",
         "numpy": "2.4.6", "pillow": "11.3.0"}
os.makedirs(WORK, exist_ok=True)
summary = {"job": JOB, "phases": {}}
# a backbone check (vision_torch.MICRODUCK_QWEN_MODEL) must reach the setup's download and the Qwen server, not only
# the run phase that the job's run env goes to
QWEN = JOB.get("run", {}).get("env", {}).get("MICRODUCK_QWEN_MODEL")
if QWEN:
    os.environ["MICRODUCK_QWEN_MODEL"] = QWEN
summary["qwen_model"] = QWEN or "Qwen/Qwen3-VL-4B-Instruct (default)"


def log(*args):
    print(*args, flush=True)


def phase(name, t0):
    summary["phases"][name] = round(time.time() - t0)
    log(f"PHASE {name} {summary['phases'][name]} s")


def sh(cmd, logfile=None, check=True, env=None, timeout=None):
    if logfile:
        cmd = f"( {cmd} ) > {logfile} 2>&1"
    r = subprocess.run(["bash", "-c", cmd], capture_output=not logfile, text=True, env=env, timeout=timeout)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    if check and r.returncode:
        log(open(logfile).read()[-4000:] if logfile else out[-4000:])
        raise SystemExit(f"FAILED ({r.returncode}): {cmd[:200]}")
    return out


def hardware():
    for c in ["nproc", "free -g | head -2",
              "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader",
              "df -h / /kaggle/working /tmp /kaggle/temp 2>/dev/null", "python3 --version", "id -un",
              "ldconfig -p | grep -i -E 'lib(EGL|GLX|OpenGL)' | head",
              "ls /usr/share/glvnd/egl_vendor.d/ 2>/dev/null",
              "find / \\( -path /proc -o -path /sys -o -path /kaggle/input \\) -prune -o "
              "-name 'libEGL_nvidia.so*' -print 2>/dev/null | head -5"]:
        log("HW $", c)
        log(sh(c, check=False, timeout=180))
    summary["gpus"] = sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", check=False).splitlines()


def content_dir():
    """Co-NavGPT2's scripts and ours use /content (Colab): point it at the largest writable disk (not
    /kaggle/working, whose 20 GB are the saved outputs)."""
    if os.path.exists("/content"):
        return
    places = [p for p in ("/kaggle/temp", "/tmp", "/root", "/") if os.path.isdir(p) and os.access(p, os.W_OK)]
    best = max(places, key=lambda p: shutil.disk_usage(p).free)
    base = os.path.join(best, "conav-content")
    os.makedirs(base, exist_ok=True)
    os.symlink(base, "/content")
    log("CONTENT", base, shutil.disk_usage(base).free // 2**30, "GB free")


def egl_vendor():
    """habitat-sim renders through EGL: register NVIDIA's EGL library with glvnd when the image has none registered."""
    lib = sh("ldconfig -p | grep -o '/[^ ]*libEGL_nvidia.so.0' | head -1", check=False) or sh(
        "find /usr /lib /lib64 /opt /usr/local -name libEGL_nvidia.so.0 2>/dev/null | head -1", check=False)
    summary["egl_library"] = lib or None
    if not lib:
        log("EGL: no libEGL_nvidia.so.0 on this image (driver without the graphics capability?)")
        return
    d = "/usr/share/glvnd/egl_vendor.d"
    if not (os.path.isdir(d) and any("nvidia" in f for f in os.listdir(d))):
        os.makedirs(d, exist_ok=True)
        with open(d + "/10_nvidia.json", "w") as f:
            json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": lib}}, f)
    log("EGL vendor library", lib)


def agent_side():
    driver = int(sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1").split(".")[0])
    cu = "cu130" if driver >= 580 else "cu128"
    summary["torch_index"] = cu
    sh(f"python3 -m pip install -q torch=={COLAB['torch']} torchvision=={COLAB['torchvision']} "
       f"--index-url https://download.pytorch.org/whl/{cu}", f"{WORK}/pip-torch.log")
    rest = " ".join(f"{k}=={v}" for k, v in COLAB.items() if k not in ("torch", "torchvision"))
    sh(f"python3 -m pip install -q {rest}", f"{WORK}/pip-pins.log")
    sh(f"cd {REPO} && python3 -u experiments/habitat/agent_setup.py", f"{WORK}/agent-setup.log")
    versions = sh("python3 - <<'EOF'\nimport importlib.metadata as m, sys\nprint('python', sys.version.split()[0])\n"
                  "for p in ('torch','torchvision','transformers','accelerate','bitsandbytes','huggingface-hub',"
                  "'numpy','pillow'):\n    print(p, m.version(p))\nEOF")
    summary["versions"] = dict(line.split(" ", 1) for line in versions.splitlines())
    log("VERSIONS", summary["versions"])


def qwen_server():
    env = dict(os.environ)
    if len(summary.get("gpus", [])) >= 2:
        env["CUDA_VISIBLE_DEVICES"] = "1"   # Qwen on the second T4, the simulators on the first
    subprocess.Popen(["python3", "-u", "experiments/habitat/qwen_openai_server.py", "--port", "8000",
                      "--log", f"{WORK}/qwen-server.jsonl"], cwd=REPO, env=env,
                     stdout=open(f"{WORK}/qwen-server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(180):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    log(open(f"{WORK}/qwen-server.log").read()[-3000:])
    raise SystemExit("QWEN SERVER DID NOT START")


def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:8000/v1/" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    reply = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return reply, round(time.time() - t0, 2)


SIM_PROBE = r'''
import glob, sys, time
import numpy as np
import habitat_sim
scene = sorted(glob.glob("/content/testdata/scene_datasets/habitat-test-scenes/*.glb"))[0]
backend = habitat_sim.SimulatorConfiguration()
backend.scene_id, backend.gpu_device_id, backend.enable_physics = scene, 0, False
specs = []
for uuid, kind in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
    s = habitat_sim.CameraSensorSpec()
    s.uuid, s.sensor_type, s.resolution, s.position = uuid, kind, [480, 640], [0.0, 0.88, 0.0]
    specs.append(s)
sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))
obs = sim.get_sensor_observations()
t0 = time.time()
for i in range(200):
    obs = sim.step("turn_left" if i % 20 else "move_forward")
fps = 200 / (time.time() - t0)
rgb = obs["rgb"][..., :3]
np.save(sys.argv[1], rgb)
print("SIM OK scene", scene.split("/")[-1], "fps %.1f" % fps, "rgb mean %.1f" % rgb.mean(),
      "depth mean %.2f" % float(obs["depth"].mean()))
'''


def probe():
    t0 = time.time()
    py = "/content/mamba/envs/conav/bin/python"
    sh(f"{py} -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path /content/testdata",
       f"{WORK}/testscenes.log")
    with open("/content/sim_probe.py", "w") as f:
        f.write(SIM_PROBE)
    out = sh(f"{py} /content/sim_probe.py /content/probe_rgb.npy", check=False, timeout=900)
    log(out[-3000:])
    summary["sim"] = next((line for line in out.splitlines() if line.startswith("SIM OK")), "FAILED: " + out[-500:])
    phase("sim_probe", t0)
    if not summary["sim"].startswith("SIM OK"):
        return
    t0 = time.time()
    qwen_server()
    phase("qwen_start", t0)
    import io
    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.load("/content/probe_rgb.npy")).save(buf, format="PNG")
    Image.fromarray(np.load("/content/probe_rgb.npy")).save(f"{WORK}/probe_rgb.png")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    image = {"type": "image_url", "image_url": {"url": url}}
    for goal in ("chair", "toilet"):
        reply, latency = post("score", {"messages": [{"role": "user", "content": [
            image, {"type": "text", "text": f"Is there a {goal} in this image? Answer Yes or No."}]}],
            "choices": ["Yes", "No"]})
        summary[f"score_{goal}"] = dict(reply, latency_s=latency)
        log("SCORE", goal, reply, latency, "s")
    reply, latency = post("chat/completions", {"messages": [{"role": "user", "content": [
        image, {"type": "text", "text": "Describe this image in one sentence."}]}], "max_tokens": 40})
    summary["chat"] = {"text": reply["choices"][0]["message"]["content"], "latency_s": latency}
    log("CHAT", summary["chat"])


def start_download():
    """HM3D v0.2 val, started before the environment setup so the two overlap (run mode)."""
    import glob
    files = glob.glob("/kaggle/input/**/token.env", recursive=True)
    if len(TOKEN) < 2 and files:
        # Kaggle: the user's own private dataset holding token.env (KEY=VALUE lines), attached by kaggle_launch.py;
        # Kaggle Secrets do not answer in API-pushed versions. Values are read here and passed only to the download.
        for line in open(files[0], encoding="utf-8"):
            k, _, v = line.strip().partition("=")
            if k in ("MATTERPORT_TOKEN_ID", "MATTERPORT_TOKEN_SECRET"):
                TOKEN[k] = v.strip()
    if len(TOKEN) == 2:   # Modal secret or the private dataset
        child = dict(os.environ, HABITAT_DATA="/content/data", **TOKEN)
    else:
        from kaggle_secrets import UserSecretsClient  # Kaggle's own client; the values stay in this process's memory
        try:
            client = UserSecretsClient()
            child = dict(os.environ, HABITAT_DATA="/content/data",
                         MATTERPORT_TOKEN_ID=client.get_secret("MATTERPORT_TOKEN_ID"),
                         MATTERPORT_TOKEN_SECRET=client.get_secret("MATTERPORT_TOKEN_SECRET"))
        except Exception as e:
            raise SystemExit(f"SECRETS MISSING ({type(e).__name__}): attach MATTERPORT_TOKEN_ID and "
                             "MATTERPORT_TOKEN_SECRET to this notebook (Add-ons > Secrets)")
    TOKEN.clear()
    sh("python3 -m pip install -q requests", f"{WORK}/pip-requests.log")   # before the agent-side installs
    r = JOB.get("run", {})
    if r.get("split") == "dev":
        # signal pilot (PILOT-SIGNALS.md): train-derived dev split, never val: the first `dev_scenes` annotated train
        # scenes with ObjectNav episodes, `dev_per_scene` episodes each (seed 0); `dev_skip` skips the first scenes
        # (a later batch), and `dev_exclude` (a scene list) makes the split fail if it repeats an earlier batch's scene
        excl = f"DEV_EXCLUDE={r['dev_exclude']} " if r.get("dev_exclude") else ""
        cmd = (f"python3 -u experiments/habitat/hm3d_download.py --train-subset {int(r.get('dev_scenes', 40))} "
               f"{int(r.get('dev_skip', 0))} && "
               f"{excl}python3 -u experiments/habitat/make_dev_split.py {int(r.get('dev_per_scene', 4))} 0")
    else:
        cmd = "python3 -u experiments/habitat/hm3d_download.py"
    dl = subprocess.Popen(["bash", "-c", cmd], cwd=REPO, env=child,
                          stdout=open(f"{WORK}/hm3d-download.log", "w"), stderr=subprocess.STDOUT)
    del child
    return dl


def run(dl):
    r = JOB["run"]
    t0 = time.time()
    if r["planner"] in ("vlm", "cover", "mcoconav"):
        qwen_server()
    if dl.wait():
        log(open(f"{WORK}/hm3d-download.log").read()[-3000:])
        raise SystemExit("HM3D DOWNLOAD FAILED")
    phase("data_and_qwen", t0)
    env = dict(os.environ, CONAV_PLATFORM=PLATFORM, CONAV_PLANNER=r["planner"],
               **{k: str(v) for k, v in r.get("env", {}).items()})
    if r.get("max_episodes"):
        env["CONAV_MAX_EPISODES"] = str(r["max_episodes"])
    out = f"{WORK}/run"
    cmd = (f"bash {REPO}/experiments/habitat/conav_par.sh {out} {r['agents']} {r['split']} {r['P']} "
           f"{' '.join(r.get('scenes', []))} > {WORK}/par.log 2>&1")
    t0 = time.time()
    p = subprocess.Popen(["bash", "-c", cmd], env=env, start_new_session=True)
    # the signal pilot scores its crops after the run on the same Qwen server: that time is kept free
    score = bool(r.get("env", {}).get("CONAV_DET"))
    deadline = START + 3600 * (float(JOB.get("deadline_h", 11.3)) - (float(r.get("score_h", 2.0)) if score else 0))
    while p.poll() is None:
        if time.time() > deadline:
            os.killpg(p.pid, signal.SIGTERM)
            summary["stopped_at_deadline"] = True
            log("DEADLINE: run stopped, finished episodes kept")
            break
        time.sleep(60)
        n = sum(sum(1 for _ in open(f)) for f in sh(f"ls {out}/part-*/episodes.jsonl 2>/dev/null",
                                                     check=False).split())
        if int(time.time() - t0) % 1800 < 60:
            log(f"RUN {n} episodes after {int(time.time() - t0)} s")
    phase("run", t0)
    eps = [json.loads(line) for f in sh(f"ls {out}/part-*/episodes.jsonl 2>/dev/null", check=False).split()
           for line in open(f)]
    if eps:
        summary["episodes"] = len(eps)
        summary["sr_0.2"] = sum(e["metrics"]["success"] for e in eps) / len(eps)
        summary["mean_wall_s"] = sum(e["wall_s"] for e in eps) / len(eps)
    summary["errors"] = sh(f"grep -il 'Traceback\\|out of memory\\|Killed' {out}/part-*.log", check=False) or None
    log("RUN DONE", {k: summary.get(k) for k in ("episodes", "sr_0.2", "mean_wall_s", "errors")})
    if score and eps:
        t0 = time.time()
        sh(f"python3 -u {REPO}/experiments/habitat/score_crops.py {out} "
           f"--deadline {START + 3600 * float(JOB.get('deadline_h', 11.3)) - 600:.0f}", f"{WORK}/score.log", check=False)
        log(sh(f"tail -3 {WORK}/score.log", check=False))
        phase("score", t0)
    if not eps:
        # a non-zero exit marks the Kaggle version as failed (outputs are still saved); mcoco100a-1 ran no episode
        # and was shown as COMPLETE
        raise SystemExit(f"RUN FAILED: no episode finished (see {summary['errors'] or WORK + '/par.log'})")


def detprobe(dl):
    t0 = time.time()
    if dl.wait():
        log(open(f"{WORK}/hm3d-download.log").read()[-3000:])
        raise SystemExit("HM3D DOWNLOAD FAILED")
    phase("data", t0)
    t0 = time.time()
    here = f"{REPO}/experiments/habitat"
    # from Co-NavGPT2's folder: the weights of the detector in use were fetched there by conav_setup.sh
    sh(f"cd /content/Co-NavGPT2 && HABITAT_DATA=/content/data /content/mamba/envs/conav/bin/python -u {here}/detector_probe.py "
       f"all {WORK}/probe", f"{WORK}/detprobe.log", timeout=max(60, START + 3600 * float(JOB.get("deadline_h", 11.3)) - time.time()))
    phase("probe", t0)
    log(open(f"{WORK}/probe/report.md").read())


def main():
    t0 = time.time()
    hardware()
    content_dir()
    egl_vendor()
    os.makedirs(REPO, exist_ok=True)
    with open("/content/bundle.tar.gz", "wb") as f:
        f.write(base64.b64decode(BUNDLE))
    sh(f"tar -xzf /content/bundle.tar.gz -C {REPO}")
    dl = start_download() if JOB["mode"] in ("run", "detprobe") else None
    # simulator env (micromamba, habitat-sim 0.2.2, Co-NavGPT2 patched) and the agent side in parallel
    sim_env = subprocess.Popen(["bash", "-c", f"bash {REPO}/experiments/habitat/conav_setup.sh > {WORK}/conav-setup.log 2>&1"])
    if JOB["mode"] != "detprobe":               # the probe needs neither Qwen nor its packages
        agent_side()
    if sim_env.wait():
        log(open(f"{WORK}/conav-setup.log").read()[-4000:])
        raise SystemExit("CONAV SETUP FAILED")
    log(sh(f"tail -3 {WORK}/conav-setup.log"))
    if JOB.get("run", {}).get("planner") == "mcoconav":   # MCoCoNav's own env and perception, built from the conav env
        sh(f"bash {REPO}/experiments/habitat/mcoco_setup.sh", logfile=f"{WORK}/mcoco-setup.log")
        log(sh(f"tail -4 {WORK}/mcoco-setup.log"))
    phase("setup", t0)
    {"probe": probe, "run": lambda: run(dl), "detprobe": lambda: detprobe(dl)}[JOB["mode"]]()


try:
    main()
finally:
    summary["total_s"] = round(time.time() - START)
    with open(f"{WORK}/summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    log("SUMMARY", json.dumps(summary, default=str)[:3000])
    subprocess.run(["pkill", "-f", "qwen_openai_server.py"])
