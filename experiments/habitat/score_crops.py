"""Signal pilot (experiments/PILOT-SIGNALS.md, section 4.3): VLM scores of every kept detection crop, after the run,
on the same local Qwen server (/v1/score: probabilities of the answer's first token over a closed set of choices).

    python3 experiments/habitat/score_crops.py RUN_DIR [--deadline EPOCH_S] [--url http://127.0.0.1:8000]

RUN_DIR holds part-*/detections/{detections.jsonl, <crop>_t.jpg, <crop>_c.jpg}. Per crop and crop kind (t: tight,
box + 20%; c: context, box + 100%) three prompts: yes/no, and the contrastive multiple choice in two balanced orders
(target at A, then at C, the other options rotated with it), so position bias cancels in the average. One line per
(crop, kind) in RUN_DIR/scores.jsonl; finished lines are skipped on a rerun. Tight crops go first, in a seeded random
order, so a run stopped at the deadline leaves an unbiased sample.
"""

import argparse
import base64
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAMES = {"chair": "chair", "sofa": "sofa", "bed": "bed", "plant": "potted plant", "toilet": "toilet",
         "tv_monitor": "TV or computer monitor"}
# fixed in the preregistration (PILOT-SIGNALS.md 4.3)
CONFUSERS = {"chair": ("sofa", "stool"), "sofa": ("bed", "armchair"), "bed": ("sofa", "table"),
             "plant": ("lamp", "picture"), "toilet": ("sink", "bathtub"), "tv_monitor": ("picture", "window")}
LETTERS = ["A", "B", "C", "D"]


def post(url, body, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5)


def ask(url, image_path, text, choices):
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                                        {"type": "text", "text": text}]}]
    r = post(url + "/v1/score", {"messages": msg, "choices": choices})
    return dict(zip(choices, r["probs"])), r["mass"]


def mcq(goal):
    """The two balanced orders: [target, confuser 1, confuser 2, none] and the same rotated by two places."""
    c1, c2 = CONFUSERS[goal]
    base = [("target", NAMES[goal]), ("c1", c1), ("c2", c2), ("none", "none of these")]
    return [base, base[2:] + base[:2]]


def score(url, item):
    part, crop, kind, goal = item
    path = Path(part) / "detections" / f"{crop}_{kind}.jpg"
    name = NAMES[goal]
    yes, mass_yn = ask(url, path, f"Is there a {name} in the centre of this image? Answer Yes or No.", ["Yes", "No"])
    out = {"part": Path(part).name, "crop": crop, "kind": kind, "goal": goal, "p_yes": round(yes["Yes"], 5),
           "mass_yn": round(mass_yn, 4)}
    avg = {"target": 0.0, "c1": 0.0, "c2": 0.0, "none": 0.0}
    for k, order in enumerate(mcq(goal)):
        text = ("What is the object in the centre of this image?\n" +
                "\n".join(f"{LETTERS[i]}) {label}" for i, (_, label) in enumerate(order)) +
                "\nAnswer with one letter.")
        p, mass = ask(url, path, text, LETTERS)
        probs = {role: p[LETTERS[i]] for i, (role, _) in enumerate(order)}
        out[f"order{k}"] = {r: round(v, 5) for r, v in probs.items()}
        out[f"mass_mcq{k}"] = round(mass, 4)
        for r in avg:
            avg[r] += probs[r] / 2
    out["p_target"] = round(avg["target"], 5)
    out["p_none"] = round(avg["none"], 5)
    out["margin"] = round(avg["target"] - max(avg["c1"], avg["c2"], avg["none"]), 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--deadline", type=float, default=0, help="epoch seconds; stop starting new crops after it")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run = Path(a.run_dir)
    out_path = run / "scores.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            done.add((r["part"], r["crop"], r["kind"]))
    crops = []
    for det in sorted(run.glob("part-*/detections/detections.jsonl")):
        part = det.parent.parent
        for line in det.open():
            r = json.loads(line)
            if r.get("crop"):
                crops.append((str(part), r["crop"], r["goal"]))
    rng = random.Random(0)
    rng.shuffle(crops)
    todo = [(p, c, kind, g) for kind in ("t", "c") for p, c, g in crops if (Path(p).name, c, kind) not in done]
    print(f"SCORE {len(crops)} crops, {len(todo)} (crop, kind) to score", flush=True)
    t0, n, errors = time.time(), 0, 0
    with out_path.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
        it = iter(todo)
        running = set()

        def submit():
            if a.deadline and time.time() > a.deadline:
                return False
            item = next(it, None)
            if item is None:
                return False
            running.add(pool.submit(score, a.url, item))
            return True

        for _ in range(a.workers * 2):
            submit()
        while running:
            fut = next(iter(running))
            running.discard(fut)
            try:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                n += 1
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print("SCORE ERROR", type(e).__name__, e, flush=True)
            submit()
            if n and n % 500 == 0:
                print(f"SCORE {n} done, {time.time() - t0:.0f} s", flush=True)
    print(f"SCORE DONE {n} scored, {errors} errors, {len(todo) - n - errors} left, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
