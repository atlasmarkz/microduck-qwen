"""Verdict of the detector-only probe (experiments/THEORY-TEAM-DECISION.md, last section). Numpy only.

    python3 experiments/habitat/analyze_detector.py PROBE_DIR

PROBE_DIR holds views.jsonl and scores/{S,L}-{prompt set}.npz (detector_probe.py). A goal view counts as missed when no box on a
goal object of its class scores above the cut. A view without any object of a class counts as a false alarm for
it when some box of that class scores above the cut. Cuts of a new prompt set are fitted per class on four fifths of the scenes so that it
raises no more false alarms than the current detector at its own cut, and applied to the other fifth.
"""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

CLASSES = ["chair", "bed", "plant", "toilet", "tv_monitor", "sofa"]     # Co-NavGPT2's order
CUTS = np.array([0.85, 0.85, 0.5, 0.85, 0.85, 0.85])
PILOT = Path(__file__).resolve().parent / "results/pilot-dev320/episodes.jsonl"
FOLDS, BOOT, GO = 5, 1000, 0.4
PICK_FALSE = 0.01                               # S compares prompt sets at 1% false alarms
MIN_VIEWS, MIN_OBJECTS = 50, 10                 # below this for a class with 10+ timeouts: no verdict


def timeout_counts():
    """Timeouts per class in the 320-episode pilot: the classes that time out weigh the most."""
    c = Counter(e["goal"] for e in map(json.loads, PILOT.read_text().splitlines()) if not e["metrics"]["success"] and e["steps"] >= 498)
    return np.array([c[k] for k in CLASSES], float)


def arrays(views):
    cls = np.array([-1 if v["cls"] is None else v["cls"] for v in views])
    neg = (np.array([v["goal_px"] for v in views]) == 0) & (np.array([v["look_px"] for v in views]) == 0)
    return cls, neg, np.array([v["scene"] for v in views])


def cut_for(false_scores, allowed):
    """Lowest cut with at most `allowed` scores above it."""
    s = np.sort(false_scores)[::-1]
    return float(s[allowed]) if allowed < len(s) else 0.0


def weighted_miss(miss, cls, weight):
    """Miss rate averaged over classes with the given weights (classes without views are left out)."""
    has = [c for c in range(len(CLASSES)) if weight[c] and (cls == c).any()]
    return float(np.average([miss[cls == c].mean() for c in has], weights=weight[has])) if has else np.nan


def pick_prompt(views, scores):
    """Prompt set with the lowest weighted miss rate at PICK_FALSE false alarms per class; the first one on a tie."""
    cls, neg, _ = arrays(views)
    w, out = timeout_counts(), {}
    for p, s in scores.items():
        cut = np.array([cut_for(s[neg[:, c], 1, c], int(PICK_FALSE * neg[:, c].sum())) for c in range(len(CLASSES))])
        out[p] = weighted_miss(np.array([k >= 0 and s[i, 0, k] <= cut[k] for i, k in enumerate(cls)]), cls, w)
    return min(out, key=out.get)


def compare(views, base, cand, weight):
    """Missed goal views of the current detector at its own cuts and of `cand` at equal false alarms (out of fold)."""
    cls, neg, scene = arrays(views)
    names = sorted(set(scene))
    fold = {s: i % FOLDS for i, s in enumerate(np.random.default_rng(0).permutation(names))}
    fold = np.array([fold[s] for s in scene])
    miss = np.zeros((2, len(views)), bool)
    false = np.zeros((2, len(views), len(CLASSES)), bool)
    for f in range(FOLDS):
        for c in range(len(CLASSES)):
            fit = neg[:, c] & (fold != f)
            cut = cut_for(cand[fit, 1, c], int((base[fit, 1, c] > CUTS[c]).sum()))
            test = fold == f
            for k, (s, t) in enumerate(((base, CUTS[c]), (cand, cut))):
                miss[k, test & (cls == c)] = s[test & (cls == c), 0, c] <= t
                false[k, test & neg[:, c], c] = s[test & neg[:, c], 1, c] > t
    both = [weighted_miss(m, cls, weight) for m in miss]
    # scene bootstrap on per-scene, per-class counts
    n = np.array([[((scene == s) & (cls == c)).sum() for c in range(len(CLASSES))] for s in names])
    m = np.array([[[miss[k][(scene == s) & (cls == c)].sum() for c in range(len(CLASSES))] for s in names] for k in (0, 1)])
    rng, cut_share = np.random.default_rng(0), []
    for _ in range(BOOT):
        d = rng.integers(len(names), size=len(names))
        total = n[d].sum(axis=0)
        ok = (total > 0) & (weight > 0)
        rate = [np.average(m[k][d].sum(axis=0)[ok] / total[ok], weights=weight[ok]) for k in (0, 1)]
        cut_share.append(1 - rate[1] / rate[0] if rate[0] else 0.0)
    return {"miss": miss, "false": false, "weighted": both, "cut": 1 - both[1] / both[0] if both[0] else 0.0,
            "ci": np.percentile(cut_share, [2.5, 97.5])}


def object_miss(views, miss, c):
    """Share of goal objects of class c missed in every one of their views."""
    seen = {}
    for v, x in zip(views, miss):
        if v["cls"] == c:
            seen[v["obj"]] = seen.get(v["obj"], True) and bool(x)
    return float(np.mean(list(seen.values()))) if seen else np.nan


def report(folder):
    folder = Path(folder)
    views = [json.loads(line) for line in (folder / "views.jsonl").read_text().splitlines()]
    scores = {f.stem: np.load(f)["s"] for f in sorted((folder / "scores").glob("*.npz"))}
    cls, neg, scene = arrays(views)
    w = timeout_counts()
    base = scores["L-current"]
    pct = lambda x: "-" if np.isnan(x) else f"{100 * x:.1f}%"        # noqa: E731
    rate = lambda x: float(np.mean(x)) if len(x) else np.nan         # noqa: E731
    objects = [len({v["obj"] for v in views if v["cls"] == c}) for c in range(len(CLASSES))]
    out = ["# Detector-only probe", "", f"{len(set(scene))} train scenes, {len(views)} views, {(cls >= 0).sum()} of them of a goal object "
           "1-5 m away with at least 640 visible pixels.", "", "## The detector in use, at its own cut (0.85, plants 0.5)", "",
           "| Class | views | objects | timeouts in pilot | missed views | 1-2 m | 2-3 m | 3-5 m | objects missed in every view | "
           "false-alarm views |", "|---|---|---|---|---|---|---|---|---|---|"]
    dist = np.array([v.get("dist", 0.0) for v in views])
    miss = np.array([k >= 0 and base[i, 0, k] <= CUTS[k] for i, k in enumerate(cls)])
    for c, k in enumerate(CLASSES):
        here = cls == c
        near = [pct(rate(miss[here & (dist >= a) & (dist < b)])) for a, b in ((0, 2), (2, 3), (3, 9))]
        out.append(f"| {k} | {here.sum()} | {objects[c]} | {w[c]:.0f} | {pct(rate(miss[here]))} | {' | '.join(near)} | "
                   f"{pct(object_miss(views, miss, c))} | {pct(rate(base[neg[:, c], 1, c] > CUTS[c]))} |")
    out += ["", "Lower cuts, same detector (missed views / false-alarm views):", "", "| Class | 0.85 | 0.5 | 0.3 | 0.1 |", "|---|---|---|---|---|"]
    for c, k in enumerate(CLASSES):
        cells = [f"{pct(rate(base[cls == c, 0, c] <= t))} / {pct(rate(base[neg[:, c], 1, c] > t))}" for t in (0.85, 0.5, 0.3, 0.1)]
        out.append(f"| {k} | {' | '.join(cells)} |")
    out += ["", "## Prompt sets", "", "S-rows are compared at 1% false alarms per class. L-rows: at no more false alarms than the detector in use.", "",
            "| Set | weighted missed views |", "|---|---|"]
    for name, s in scores.items():
        if name.startswith("S-"):
            cut = [cut_for(s[neg[:, c], 1, c], int(PICK_FALSE * neg[:, c].sum())) for c in range(len(CLASSES))]
            m = np.array([k >= 0 and s[i, 0, k] <= cut[k] for i, k in enumerate(cls)])
            out.append(f"| {name} | {pct(weighted_miss(m, cls, w))} |")
    out.append(f"| L-current | {pct(weighted_miss(miss, cls, w))} |")
    new = [name for name in scores if name.startswith("L-") and name != "L-current"]
    thin = [CLASSES[c] for c in range(len(CLASSES)) if w[c] >= 10 and ((cls == c).sum() < MIN_VIEWS or objects[c] < MIN_OBJECTS)]
    if not new:
        verdict = "STOP: no other prompt set beat the current one for S, so L was run with the current one only"
    else:
        r = compare(views, base, scores[new[0]], w)
        out += [f"| {new[0]} | {pct(r['weighted'][1])} |", "", f"{new[0]} per class (out of fold):", "",
                "| Class | missed views, current -> new | false-alarm views, current -> new |", "|---|---|---|"]
        for c, k in enumerate(CLASSES):
            a = " -> ".join(pct(rate(r["miss"][j][cls == c])) for j in (0, 1))
            b = " -> ".join(pct(rate(r["false"][j][neg[:, c], c])) for j in (0, 1))
            out.append(f"| {k} | {a} | {b} |")
        verdict = (("GO" if r["cut"] >= GO else "STOP") + f": {new[0]} removes {100 * r['cut']:.0f}% of the missed views (95% "
                   f"{100 * r['ci'][0]:.0f}% to {100 * r['ci'][1]:.0f}%; rule: at least {100 * GO:.0f}%)")
    if thin:
        verdict = f"NO VERDICT: too few views or objects of {', '.join(thin)} (was: {verdict})"
    return "\n".join(out + ["", f"**Verdict**: {verdict}", ""])


if __name__ == "__main__":
    print(report(sys.argv[1]))
