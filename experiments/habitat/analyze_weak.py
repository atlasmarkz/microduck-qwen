"""Gate 1 of experiments/PLAN-WEAK-EVIDENCE.md: rules A and B, from a CONAV_WEAK=1 run.

    python3 experiments/habitat/analyze_weak.py RUN_DIR [RUN_DIR ...] [--out report.md]

RUN_DIR holds part-*/episodes.jsonl and part-*/weak/frames.jsonl. Numpy only.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CUT = {"plant": 0.5}                # Co-NavGPT2's confidence cut; 0.85 for the other classes
MAX_STEPS = 498
IN_VIEW_PX = 640
MIN_TIMEOUTS, FOLDS, BOOT = 25, 5, 1000
CLUSTER_M, SECTOR_DEG, RING_M = 1.0, 30, 1.0
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
BARS = np.concatenate([-np.log(1 - np.arange(0.10, 0.96, 0.05)), np.arange(3.25, 8.1, 0.25)])


def is_true(box):
    return bool(box.get("is_goal")) or box.get("on_target", 0) >= 0.5


def load(dirs):
    episodes, frames = {}, defaultdict(list)
    for d in dirs:
        for f in sorted(Path(d).glob("part-*/episodes.jsonl")):
            for e in map(json.loads, open(f)):
                episodes[f"{e['scene']}/{e['episode_id']}"] = e
        for f in sorted(Path(d).glob("part-*/weak/frames.jsonl")):
            for x in map(json.loads, open(f)):
                frames[x["key"]].append(x)
    for v in frames.values():
        v.sort(key=lambda x: (x["step"], x["robot"]))
    return episodes, frames            # a killed run leaves frames of an episode without a record: they are not used


def outcome(e):
    return "success" if e["metrics"]["success"] else "timeout" if e["steps"] >= MAX_STEPS else "wrong stop"


def rule_a(episodes, frames):
    rows = []
    for k, e in episodes.items():
        cut = CUT.get(e["goal"], 0.85)
        boxes = [b for x in frames[k] for b in x["boxes"] if "c" in b]
        weak = [b for b in boxes if b["conf"] <= cut]
        rows.append({"key": k, "goal": e["goal"], "outcome": outcome(e), "sem": any(x["sem"] for x in frames[k]),
                     "in_view": any(x["goal_px"] >= IN_VIEW_PX for x in frames[k]),
                     "weak_true": any(is_true(b) for b in weak), "weak_false": any(not is_true(b) for b in weak),
                     "best_true": max((b["conf"] for b in boxes if is_true(b)), default=0.0)})
    return rows


def events(frames, w):
    """(score, candidate is true) after every box, candidates shared by the team (greedy, 1 m)."""
    cands, out = [], []
    for x in frames:
        for b in x["boxes"]:
            if "c" not in b:
                continue
            c = np.array(b["c"])
            near = min(cands, key=lambda h: np.linalg.norm(h["c"] - c), default=None)
            if near is None or np.linalg.norm(near["c"] - c) > CLUSTER_M:
                near = {"c": c, "n": 0, "true": 0, "views": {}}
                cands.append(near)
            near["c"] = (near["c"] * near["n"] + c) / (near["n"] + 1)
            near["n"] += 1
            near["true"] += is_true(b)
            dx, dz = x["pos"][0] - near["c"][0], x["pos"][2] - near["c"][2]
            view = (x["robot"], int(np.degrees(np.arctan2(dz, dx)) % 360 // SECTOR_DEG), int(np.hypot(dx, dz) // RING_M))
            near["views"][view] = max(near["views"].get(view, 0.0), -np.log(1 - min(b["conf"], 0.999)))
            m = sorted(near["views"].values(), reverse=True)
            out.append((m[0] + w * sum(m[1:]), near["true"] * 2 >= near["n"]))
    return out


def commit_table(ev):
    """For each bar: +1 the first candidate over it is true, 0 it is false or nothing passes."""
    s = np.array([a for a, _ in ev])
    lab = [t for _, t in ev]
    out = np.zeros(len(BARS))
    for i, bar in enumerate(BARS):
        hit = np.flatnonzero(s > bar) if len(s) else []
        out[i] = float(len(hit) > 0 and lab[hit[0]])
    return out


def rule_b(episodes, frames):
    keys = sorted(k for k in episodes if frames[k])
    goal = np.array([episodes[k]["goal"] for k in keys])
    scene = np.array([k.split("/")[0] for k in keys])
    tab = np.stack([[commit_table(events(frames[k], w)) for k in keys] for w in WEIGHTS])     # weight, episode, bar
    fold = {s: i % FOLDS for i, s in enumerate(np.random.default_rng(0).permutation(sorted(set(scene))))}
    fold = np.array([fold[s] for s in scene])
    res = {"threshold": np.zeros(len(keys)), "evidence": np.zeros(len(keys))}
    picked = []

    def fit(wi, train):                # one bar per class (the higher one on a tie), correct commits on the train folds
        bars, total = {}, 0.0
        for g in sorted(set(goal)):
            m = tab[wi][train & (goal == g)].sum(axis=0)
            bars[g] = len(BARS) - 1 - int(np.argmax(m[::-1]))
            total += m[bars[g]]
        return total, bars
    for f in range(FOLDS):
        train, test = fold != f, np.flatnonzero(fold == f)
        fits = [fit(wi, train) for wi in range(len(WEIGHTS))]
        best = max(range(len(WEIGHTS)), key=lambda wi: (fits[wi][0], -wi))     # the smaller weight on a tie
        picked.append(WEIGHTS[best])
        for name, wi in (("threshold", 0), ("evidence", best)):
            for i in test:
                res[name][i] = tab[wi][i][fits[wi][1][goal[i]]]
    d = res["evidence"] - res["threshold"]
    rng, scenes = np.random.default_rng(0), sorted(set(scene))
    by = {s: d[scene == s] for s in scenes}
    boot = [np.concatenate([by[s] for s in rng.choice(scenes, len(scenes))]).mean() for _ in range(BOOT)]
    return {"n": len(keys), "threshold": res["threshold"].mean(), "evidence": res["evidence"].mean(), "diff": d.mean(),
            "ci": np.percentile(boot, [2.5, 97.5]), "weights": picked}


def report(episodes, frames):
    rows = rule_a(episodes, frames)
    missing = sum(not frames[k] for k in episodes)
    errors = sum(e.get("weak_errors", 0) for e in episodes.values())
    out = ["# Gate 1 report (PLAN-WEAK-EVIDENCE.md)", "",
           f"Episodes {len(rows)}, without frames {missing}, logging errors {errors}, semantic boxes usable in "
           f"{sum(r['sem'] for r in rows)}.", "",
           "| Outcome | n | goal in view | true weak box | false weak box | median best true confidence |",
           "|---|---|---|---|---|---|"]
    for o in ("success", "wrong stop", "timeout"):
        r = [x for x in rows if x["outcome"] == o]
        if r:
            pct = lambda f: f"{100 * np.mean([x[f] for x in r]):.0f}%"      # noqa: E731
            out.append(f"| {o} | {len(r)} | {pct('in_view')} | {pct('weak_true')} | {pct('weak_false')} | "
                       f"{np.median([x['best_true'] for x in r]):.2f} |")
    t = [x for x in rows if x["outcome"] == "timeout"]
    if len(t) < MIN_TIMEOUTS:
        a = f"INSUFFICIENT ({len(t)} timeouts, {MIN_TIMEOUTS} needed)"
    else:
        s, v = np.mean([x["weak_true"] for x in t]), np.mean([x["in_view"] for x in t])
        a = ("PASS: the question stands" if s >= 0.4 else "between 20% and 40%: decide with the user" if s >= 0.2 else
             "FAIL: replace the detector" if v >= 0.4 else "FAIL: exploration is the question")
        a += f" (true weak box in {100 * s:.0f}% of timeouts, goal in view in {100 * v:.0f}%)"
    b = rule_b(episodes, frames)
    out += ["", f"**Rule A**: {a}", "",
            f"**Rule B**: {'PASS' if b['diff'] >= 0.03 else 'FAIL: a tuned threshold is enough'} (correct first commits, out of "
            f"fold, {b['n']} episodes: threshold {100 * b['threshold']:.1f}%, evidence {100 * b['evidence']:.1f}%, difference "
            f"{100 * b['diff']:+.1f} points, 95% {100 * b['ci'][0]:+.1f} to {100 * b['ci'][1]:+.1f}; w per fold {b['weights']})"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    text = report(*load(a.dirs))
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
