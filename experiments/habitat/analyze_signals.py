"""Signal pilot analysis (experiments/PILOT-SIGNALS.md, section 5): D1-D5 and the two preregistered decision rules.

    python3 experiments/habitat/analyze_signals.py RUN_DIR [RUN_DIR ...] [--out report.md]

Each RUN_DIR holds part-*/episodes.jsonl, part-*/detections/detections.jsonl and scores.jsonl (score_crops.py).
Numpy only. Uncertainty: scene-level bootstrap (1000 resamples). Anything fitted to labels is evaluated out of fold
by scene (5 folds). Deviations from the preregistration are printed in the report, never applied silently.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B = 1000
FOLDS = 5
MIN_TRUE, MIN_FALSE, MIN_STOP_FALSE = 60, 60, 20
CLUSTER_M = 1.0
VIEW_SIGNALS = ["conf", "p_yes_t", "p_target_t", "margin_t", "p_yes_c", "p_target_c", "margin_c"]


# --------------------------------------------------------------------------------------------- statistics (numpy only)
def ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    xs = x[order]
    i = 0
    while i < len(x):                       # average ranks over ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = ranks(score)
    return float((r[label].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    a, b = ranks(x[ok]), ranks(y[ok])
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def logistic_fit(X, y, l2=1.0, iters=50):
    """L2-regularised logistic regression by Newton's method (intercept unpenalised)."""
    X1 = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(X1.shape[1])
    P = np.eye(X1.shape[1]) * l2
    P[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        g = X1.T @ (p - y) + P @ w
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def boot_ci(stat, groups, rng, b=B):
    """Scene-level bootstrap: `stat(idx)` on resampled scenes; groups maps scene -> list of row indices."""
    scenes = list(groups)
    vals = []
    for _ in range(b):
        pick = rng.choice(len(scenes), len(scenes))
        idx = np.concatenate([groups[scenes[k]] for k in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > b // 2 else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------------------------ loading
def load(run_dirs):
    episodes, dets, scores = {}, [], {}
    for run in map(Path, run_dirs):
        for f in sorted(run.glob("part-*/episodes.jsonl")):
            for line in f.open():
                e = json.loads(line)
                episodes[(e["scene"], e["episode_id"])] = e
        for f in sorted(run.glob("part-*/detections/detections.jsonl")):
            part = f.parent.parent.name
            for line in f.open():
                d = json.loads(line)
                d["part"] = f"{run}/{part}"
                dets.append(d)
        sf = run / "scores.jsonl"
        if sf.exists():
            for line in sf.open():
                s = json.loads(line)
                scores[(f"{run}/{s['part']}", s["crop"], s["kind"])] = s
    return episodes, dets, scores


def cluster(points, radius):
    """Complete-linkage agglomerative clustering (horizontal + vertical distance as max-norm of the two)."""
    n = len(points)
    if n == 0:
        return []
    p = np.asarray(points)
    d = np.maximum(np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 2] - p[None, :, 2]),
                   np.abs(p[:, None, 1] - p[None, :, 1]))
    clusters = [[i] for i in range(n)]
    while True:
        best, pair = radius, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                link = d[np.ix_(clusters[a], clusters[b])].max()
                if link <= best:
                    best, pair = link, (a, b)
        if pair is None:
            break
        a, b = pair
        clusters[a] += clusters.pop(b)
    lab = np.empty(n, int)
    for k, c in enumerate(clusters):
        lab[c] = k
    return lab


def build_instances(episodes, dets, scores, notes):
    """Instances per episode (semantic object id; unmatched or fallback episodes: complete-linkage clusters) with
    label, per-view scores and per-instance signals."""
    by_ep = defaultdict(list)
    for d in dets:
        by_ep[(d["scene"], d["episode_id"])].append(d)
    inst = {}
    fallback_eps = 0
    for key, ds in by_ep.items():
        e = episodes.get(key)
        if e is None:
            continue
        sem_ok = bool((e.get("pilot") or {}).get("semantic_ok"))
        fallback_eps += not sem_ok
        loose = [d for d in ds if not (sem_ok and d.get("instance"))]
        lab = cluster([d["centroid"] for d in loose], CLUSTER_M)
        for d, k in zip(loose, lab):
            d["_inst"] = f"cl{k}"
        for d in ds:
            if sem_ok and d.get("instance"):
                d["_inst"] = d["instance"]
            ik = (key, d["_inst"])
            I = inst.setdefault(ik, {"scene": key[0], "episode": key, "goal": d["goal"], "dets": [], "views": [],
                                     "semantic": sem_ok and d.get("instance") is not None, "sem_ok": sem_ok,
                                     "cat": d.get("instance_cat")})
            I["dets"].append(d)
    for ik, I in inst.items():
        ds = I["dets"]
        if I["semantic"]:
            I["label"] = bool(ds[0].get("is_goal_instance"))
        elif not I["sem_ok"]:
            I["label"] = float(np.mean([d["on_target"] >= 0.5 for d in ds])) > 0.5      # preregistered fallback
        else:
            I["label"] = False        # no annotated object holds it: not the goal object
        I["on_target_label"] = float(np.mean([d["on_target"] >= 0.5 for d in ds])) > 0.5
        for d in ds:
            if d.get("crop"):
                v = {"robot": d["robot"], "step": d["step"], "bin": tuple(d["view_bin"]), "conf": d["conf"]}
                for kind in ("t", "c"):
                    s = scores.get((d["part"], d["crop"], kind))
                    for f in ("p_yes", "p_target", "margin"):
                        v[f"{f}_{kind}"] = s[f] if s else np.nan
                I["views"].append(v)
        I["robots"] = sorted({d["robot"] for d in ds})
        I["first_step"] = {r: min(d["step"] for d in ds if d["robot"] == r) for r in I["robots"]}
        sig = {"det_max_conf": max(d["conf"] for d in ds), "det_mean_conf": float(np.mean([d["conf"] for d in ds])),
               "det_count": float(len(ds)), "det_view_bins": float(len({(d["robot"], tuple(d["view_bin"])) for d in ds}))}
        for f in VIEW_SIGNALS[1:]:
            vals = np.array([v[f] for v in I["views"]], float)
            vals = vals[np.isfinite(vals)]
            sig[f"{f}_max"] = float(vals.max()) if len(vals) else np.nan
            sig[f"{f}_mean"] = float(vals.mean()) if len(vals) else np.nan
        ext = np.median([d["extent"] for d in ds], axis=0)
        sig["_extent_h"] = float(max(ext[0], ext[2]))
        sig["_extent_v"] = float(ext[1])
        sig["_bottom"] = float(np.median([d["bottom_above_floor"] for d in ds]))
        I["sig"] = sig
    notes.append(f"{fallback_eps} episode(s) without a usable semantic scene: labelled by goal view points "
                 "(preregistered fallback)")
    return inst


def geometry(inst, episodes):
    """Size consistency: |log extent - log typical| over the annotated goal objects of the category in OTHER scenes."""
    sizes = defaultdict(list)       # goal -> [(scene, horizontal, vertical)]
    for e in episodes.values():
        for s in (e.get("pilot") or {}).get("goal_sizes") or []:
            sizes[e["goal"]].append((e["scene"], max(s[0], s[2]), s[1]))
    for I in inst.values():
        ref = [(h, v) for sc, h, v in sizes[I["goal"]] if sc != I["scene"]]
        if not ref:
            I["sig"]["geom_size_dev"] = np.nan
            continue
        h, v = np.median(np.log(np.maximum(np.array(ref), 0.05)), axis=0)
        I["sig"]["geom_size_dev"] = -float(abs(np.log(max(I["sig"]["_extent_h"], 0.05)) - h) +
                                           abs(np.log(max(I["sig"]["_extent_v"], 0.05)) - v))


# ----------------------------------------------------------------------------------------------------------- analyses
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    notes, lines = [], []
    say = lines.append
    episodes, dets, scores = load(a.runs)
    inst = build_instances(episodes, dets, scores, notes)
    geometry(inst, episodes)
    keys = list(inst)
    y = np.array([inst[k]["label"] for k in keys])
    scenes = np.array([inst[k]["scene"] for k in keys])
    groups = defaultdict(list)
    for i, s in enumerate(scenes):
        groups[s].append(i)
    groups = {s: np.array(v) for s, v in groups.items()}
    names = [n for n in inst[keys[0]]["sig"] if not n.startswith("_")] if keys else []
    X = np.array([[inst[k]["sig"][n] for n in names] for k in keys], float)
    n_true, n_false = int(y.sum()), int((~y).sum())
    stops = []
    for key, e in episodes.items():
        for r in e.get("robots", []):
            st = r.get("stop")
            if st:
                stops.append((key, e, st))
    stop_false = sum(1 for key, e, st in stops if not e["metrics"].get("success"))
    say("# Signal pilot report (PILOT-SIGNALS.md)\n")
    say(f"Episodes {len(episodes)}, scenes {len({k[0] for k in episodes})}, detections {len(dets)}, "
        f"scored (crop, kind) {len(scores)}, instances {len(keys)} ({n_true} true, {n_false} false), "
        f"stops {len(stops)} ({stop_false} in failed episodes).\n")
    sufficient = n_true >= MIN_TRUE and n_false >= MIN_FALSE and stop_false >= MIN_STOP_FALSE
    if not sufficient:
        say(f"**Sample: insufficient** (needs >= {MIN_TRUE} true, >= {MIN_FALSE} false instances and >= "
            f"{MIN_STOP_FALSE} stop-triggering false candidates). Verdicts below are not decisions.\n")

    # D1 -----------------------------------------------------------------------------------------------------------
    say("## D1. Discrimination (instance-level AUROC, scene-bootstrap 95% CI)\n")
    say("| Signal | AUROC | 95% CI | n |\n|---|---|---|---|")
    single = {}
    for j, n in enumerate(names):
        col = X[:, j]
        v = auroc(col, y)
        single[n] = v
        ci = boot_ci(lambda idx: auroc(col[idx], y[idx]), groups, rng)
        say(f"| {n} | {v:.3f} | {ci[0]:.3f}-{ci[1]:.3f} | {int(np.isfinite(col).sum())} |")
    # out-of-fold combination by scene
    order = sorted(groups)
    rng_f = np.random.default_rng(0)
    rng_f.shuffle(order)
    fold_of = {s: i % FOLDS for i, s in enumerate(order)}
    fold = np.array([fold_of[s] for s in scenes])
    oof = np.full(len(y), np.nan)
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0)

        def prep(M):
            miss = ~np.isfinite(M)
            M = np.where(miss, med, M)
            return np.hstack([M, miss.astype(float)])
        Xtr, Xte = prep(X[tr]), prep(X[te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        w = logistic_fit((Xtr - mu) / sd, y[tr].astype(float))
        oof[te] = np.hstack([np.ones((te.sum(), 1)), (Xte - mu) / sd]) @ w
    comb = auroc(oof, y)
    ci = boot_ci(lambda idx: auroc(oof[idx], y[idx]), groups, rng)
    say(f"| **combined (logistic, out of fold)** | **{comb:.3f}** | {ci[0]:.3f}-{ci[1]:.3f} | {int(np.isfinite(oof).sum())} |\n")
    say("Per category (combined, out of fold):\n")
    for g in sorted({inst[k]["goal"] for k in keys}):
        m = np.array([inst[k]["goal"] == g for k in keys])
        say(f"- {g}: AUROC {auroc(oof[m], y[m]):.3f} ({int(y[m].sum())} true, {int((~y[m]).sum())} false)")
    if comb >= 0.80:
        r1 = "PASS: stop-time verification is worth building in this setting"
    elif comb < 0.70:
        r1 = "FAIL: the signals here cannot carry a verification method (change the perception or leave verification)"
    else:
        r1 = "BETWEEN 0.70 and 0.80: decide with the user"
    say(f"\n**Rule 1** (combined AUROC {comb:.3f}): {r1}{'' if sufficient else ' [sample insufficient]'}\n")

    # D2 -----------------------------------------------------------------------------------------------------------
    best = max((s for s in VIEW_SIGNALS[1:]), key=lambda s: np.nan_to_num(single.get(f"{s}_max", np.nan), nan=0))
    say(f"## D2. Error dependence (best per-view VLM signal: {best}; one random pair per instance)\n")
    pair_types = {"a_det_vs_vlm_same_view": [], "c_same_robot_distinct_bins": [], "d_different_robots": []}
    consecutive = []
    for i, k in enumerate(keys):
        I = inst[k]
        vs = [v for v in I["views"] if np.isfinite(v[best])]
        for v in vs:
            pair_types["a_det_vs_vlm_same_view"].append((i, v["conf"], v[best]))
        same = [(u, w) for ui, u in enumerate(vs) for w in vs[ui + 1:] if u["robot"] == w["robot"] and u["bin"] != w["bin"]]
        diff = [(u, w) for ui, u in enumerate(vs) for w in vs[ui + 1:] if u["robot"] != w["robot"]]
        for name, pairs in (("c_same_robot_distinct_bins", same), ("d_different_robots", diff)):
            if pairs:
                u, w = pairs[rng.integers(len(pairs))]
                if rng.random() < 0.5:
                    u, w = w, u
                pair_types[name].append((i, u[best], w[best]))
        ds = sorted(I["dets"], key=lambda d: (d["robot"], d["step"]))
        cons = [(u, w) for u, w in zip(ds, ds[1:]) if u["robot"] == w["robot"] and 0 < w["step"] - u["step"] <= 2]
        if cons:
            u, w = cons[rng.integers(len(cons))]
            consecutive.append((i, u["conf"], w["conf"]))
    say("| Pair type | label | Spearman rho | n pairs |\n|---|---|---|---|")
    rho = {}
    for name, rows in list(pair_types.items()) + [("b_same_robot_consecutive (detector conf)", consecutive)]:
        rows = np.array(rows, float).reshape(-1, 3)
        for lab in (True, False):
            m = y[rows[:, 0].astype(int)] == lab if len(rows) else np.array([], bool)
            r = spearman(rows[m, 1], rows[m, 2]) if m.any() else np.nan
            rho[(name, lab)] = (r, rows[m] if m.any() else rows[:0])
            say(f"| {name} | {'true' if lab else 'false'} | {r:.3f} | {int(m.sum())} |")
    r2 = []
    for lab in (True, False):
        rc, rows_c = rho[("c_same_robot_distinct_bins", lab)]
        rd, rows_d = rho[("d_different_robots", lab)]
        gc = {s: np.flatnonzero(scenes[rows_c[:, 0].astype(int)] == s) for s in groups}
        gd = {s: np.flatnonzero(scenes[rows_d[:, 0].astype(int)] == s) for s in groups}
        diffs = []
        for _ in range(B):
            pick = rng.choice(len(order), len(order))
            ic = np.concatenate([gc[order[p]] for p in pick])
            id_ = np.concatenate([gd[order[p]] for p in pick])
            v = spearman(rows_c[ic, 1], rows_c[ic, 2]) - spearman(rows_d[id_, 1], rows_d[id_, 2]) if len(ic) and len(id_) else np.nan
            if np.isfinite(v):
                diffs.append(v)
        lo, hi = (np.percentile(diffs, [2.5, 97.5]) if len(diffs) > B // 2 else (np.nan, np.nan))
        ok = np.isfinite(rc) and np.isfinite(rd) and rc - rd >= 0.2 and lo > 0
        r2.append(ok)
        say(f"\n{'true' if lab else 'false'} instances: rho(c) - rho(d) = {rc - rd:.3f} (95% CI {lo:.3f} to {hi:.3f})")
    say(f"\n**Rule 2**: {'PASS: a multi-robot verification claim is allowed' if all(r2) else 'FAIL: no multi-robot-verification claim from this setting'}"
        f"{'' if sufficient else ' [sample insufficient]'}\n")

    # D3 / D4 ------------------------------------------------------------------------------------------------------
    say("## D3. Anatomy of stops\n")
    by_key = {k: i for i, k in enumerate(keys)}
    rows = []
    say("| Episode | goal | success | robot | step | stop instance | its category | label | other robot saw it | combined score |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for key, e, st in stops:
        inst_id = st.get("instance")
        i = None
        if inst_id is not None and (key, inst_id) in by_key:
            i = by_key[(key, inst_id)]
        elif st.get("target") is not None:       # nearest instance to the stop target
            best_d, best_i = 1.0, None
            for (k2, iid), j in by_key.items():
                if k2 == key:
                    c = np.median([d["centroid"] for d in inst[(k2, iid)]["dets"]], axis=0)
                    dd = float(np.linalg.norm(c - np.array(st["target"])))
                    if dd < best_d:
                        best_d, best_i = dd, j
            i = best_i
        succ = bool(e["metrics"].get("success"))
        robot = [j for j, r in enumerate(e["robots"]) if r.get("stop") is st]
        other = (len(inst[keys[i]]["robots"]) > 1) if i is not None else None
        rows.append((succ, oof[i] if i is not None else np.nan, other))
        say(f"| {key[0]}/{key[1]} | {e['goal']} | {int(succ)} | {robot[0] if robot else '?'} | "
            f"{st['step']} | {inst_id} | {st.get('instance_cat')} | {y[i] if i is not None else '?'} | {other} | "
            f"{oof[i] if i is not None else float('nan'):.2f} |")
    rows = np.array([(s, sc, o if o is not None else np.nan) for s, sc, o in rows], float).reshape(-1, 3)
    say("\nOperating curve over stop-triggering candidates (out-of-fold combined score; reject below threshold):\n")
    say("| threshold quantile | wrong-stop candidates caught | successful-stop candidates lost |\n|---|---|---|")
    fin = np.isfinite(rows[:, 1])
    for q in (0.05, 0.1, 0.2, 0.3):
        if fin.sum() == 0:
            break
        t = np.quantile(rows[fin, 1], q)
        wrong, good = (rows[:, 0] == 0) & fin, (rows[:, 0] == 1) & fin
        say(f"| {q:.2f} | {np.mean(rows[wrong, 1] < t) if wrong.any() else float('nan'):.2f} ({int(wrong.sum())}) | "
            f"{np.mean(rows[good, 1] < t) if good.any() else float('nan'):.2f} ({int(good.sum())}) |")
    say("\n## D4. Overlap\n")
    both = np.array([len(inst[k]["robots"]) > 1 for k in keys])
    say(f"- instances seen by both robots: {both.mean() if len(both) else float('nan'):.2f} ({int(both.sum())}/{len(both)})")
    seen = rows[np.isfinite(rows[:, 2]), 2]
    say(f"- stop-triggering candidates seen by both robots: {seen.mean() if len(seen) else float('nan'):.2f} ({len(seen)})")
    for lab in (True, False):
        m = y == lab
        say(f"- {'true' if lab else 'false'} instances seen by both: {both[m].mean() if m.any() else float('nan'):.2f}")

    # D5 -----------------------------------------------------------------------------------------------------------
    say("\n## D5. Label check (semantic instance label vs view-point on_target label)\n")
    sem = [k for k in keys if inst[k]["semantic"]]
    agree = np.mean([inst[k]["label"] == inst[k]["on_target_label"] for k in sem]) if sem else float("nan")
    say(f"- instances with a semantic match: {len(sem)}/{len(keys)}; agreement with on_target: {agree:.2f}")
    dis = [k for k in sem if inst[k]["label"] != inst[k]["on_target_label"]]
    for k in dis[:30]:
        I = inst[k]
        say(f"  - {k[0][0]}/{k[0][1]} {I['goal']}: instance {k[1]} ({I['cat']}), semantic {I['label']}, "
            f"on_target {I['on_target_label']}, {len(I['dets'])} detections")
    goff = [e["pilot"].get("goal_offset_m") for e in episodes.values() if e.get("pilot") and e["pilot"].get("goal_offset_m") is not None]
    if goff:
        say(f"- goal position vs semantic box centre, median per episode: median {np.median(goff):.3f} m, max {np.max(goff):.3f} m")
    say("\n## Notes and deviations\n")
    for n in notes:
        say(f"- {n}")
    say("- Size consistency uses the annotated goal-object boxes of the other scenes in the run (PILOT-SIGNALS 4.4).")
    say("- D2 (b), consecutive frames, uses the detector confidence: VLM crops are kept once per viewpoint bin, so "
        "consecutive frames have no VLM score.")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
