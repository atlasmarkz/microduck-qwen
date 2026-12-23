"""Numbers behind experiments/THEORY-TEAM-DECISION.md, from committed records only (no GPU, a few seconds).

    python3 experiments/habitat/theory_numbers.py

Records: the 320 train episodes of the signal pilot (Co-NavGPT, unchanged) and the per-stop scores of its report.
"""

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

HAB = Path(__file__).resolve().parent / "results"
N = NormalDist()


def load():
    eps = {}
    for line in open(HAB / "pilot-dev320/episodes.jsonl"):
        e = json.loads(line)
        eps[f"{e['scene']}/{e['episode_id']}"] = (e["steps"], e["metrics"]["success"] > 0)
    stops = {}
    for line in open(HAB / "pilot-signals-report.md"):
        m = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(m) == 10 and m[0] in eps and m[0] not in stops:
            stops[m[0]] = (eps[m[0]][1], int(m[4]), float(m[9]) if m[9] not in ("None", "-", "") else np.nan)
    return eps, stops


def clean(eps, stops):
    """Without the episodes whose annotated boxes were read in the wrong axes (THEORY-TEAM-DECISION.md, correction)."""
    ok = {f"{e['scene']}/{e['episode_id']}" for e in map(json.loads, open(HAB / "pilot-dev320/episodes.jsonl"))
          if e["pilot"]["semantic_axes"] == "identity"}
    return {k: v for k, v in eps.items() if k in ok}, {k: v for k, v in stops.items() if k in ok}


def value_of_time(eps):
    """V(t): share of the episodes still running at step t that end in success. No censoring: every episode ends."""
    end, ok = np.array([v[0] for v in eps.values()]), np.array([v[1] for v in eps.values()])
    return lambda t: float(ok[end > t].mean()) if (end > t).any() else 0.0


def gate_gain(cut, ok, score, v, wrongly_rejected_value):
    """Change in episode success when candidates scoring at or below `cut` are refused and the search goes on."""
    refuse = np.nan_to_num(score, nan=np.inf) <= cut
    return np.where(refuse, np.where(ok, wrongly_rejected_value * v - 1.0, v), 0.0)


def fused_auroc(single, n, rho):
    """AUROC after n equally correlated Gaussian views of one object (Proposition 1)."""
    d2 = 2 * N.inv_cdf(single) ** 2
    return N.cdf((d2 / (rho if np.isinf(n) else (1 + (n - 1) * rho) / n) / 2) ** 0.5)


def main():
    eps, stops = load()
    print("== all 320 episodes ==")
    numbers(eps, stops)
    print("\n== without the mislabelled episodes ==")
    numbers(*clean(eps, stops))


def numbers(eps, stops):
    V, n = value_of_time(eps), len(eps)
    print("V(t):", {t: round(V(t), 3) for t in (0, 50, 100, 200, 300, 400, 450)})
    keys = sorted(stops)
    ok, step, score = (np.array([stops[k][i] for k in keys]) for i in range(3))
    ok, v = ok.astype(bool), np.array([V(t) for t in step])
    print(f"stopping episodes {len(keys)}, true share q {ok.mean():.3f}, no score for {int(np.isnan(score).sum())}; "
          f"V at false stops {v[~ok].mean():.2f}, at true stops {v[ok].mean():.2f}")
    r = lambda a, b: float((np.nan_to_num(score, nan=np.inf)[a] <= b).mean())      # noqa: E731
    for f in (0.05, 0.10, 0.15, 0.20, 0.30):
        c = np.nanquantile(score, f)
        print(f"  refuse {f:.2f}: false caught {r(~ok, c):.2f}, true lost {r(ok, c):.3f}, gain "
              f"{100 * gate_gain(c, ok, score, v, 0.0).sum() / n:+.1f} to {100 * gate_gain(c, ok, score, v, 1.0).sum() / n:+.1f} points")
    scene = np.array([k.split("/")[0] for k in keys])
    scenes = sorted({k.split("/")[0] for k in eps})
    size = {s: sum(k.startswith(s + "/") for k in eps) for s in scenes}
    rng = np.random.default_rng(0)
    fold = {s: i % 5 for i, s in enumerate(rng.permutation(scenes))}
    fold = np.array([fold[s] for s in scene])
    for w in (0.0, 1.0):
        g = np.zeros(len(keys))
        for f in range(5):
            tr = fold != f
            cuts = [-np.inf] + list(np.nanquantile(score[tr], np.arange(0.02, 0.31, 0.02)))
            best = max(cuts, key=lambda c: gate_gain(c, ok[tr], score[tr], v[tr], w).sum())
            g[~tr] = gate_gain(best, ok[~tr], score[~tr], v[~tr], w)
        by = {s: g[scene == s].sum() for s in scenes}
        boot = [sum(by[s] for s in d) / sum(size[s] for s in d) for d in (rng.choice(scenes, len(scenes)) for _ in range(2000))]
        print(f"  cut chosen out of fold, a wrongly refused goal is worth {w:.0f} x V: {100 * g.sum() / n:+.1f} points, "
              f"95% {100 * np.percentile(boot, 2.5):+.1f} to {100 * np.percentile(boot, 97.5):+.1f}")
    print("AUROC limit of fusion (n -> infinity):", {(a, rho): round(fused_auroc(a, np.inf, rho), 3)
                                                     for a in (0.60, 0.66, 0.71) for rho in (0.3, 0.5, 0.57, 0.73)})
    # what it takes to go from our Co-NavGPT run (val, 1000 episodes) to DM3-Nav's 74.6, for a stop check of a given AUROC
    good, wrong, late, need, v_stop = 65.8, 19.0, 15.2, 74.6 - 65.8, float(v[~ok].mean())
    for a in (0.74, 0.80, 0.90, 0.95, 1.0):
        d, z = (2 ** 0.5 * N.inv_cdf(a) if a < 1 else np.inf), np.linspace(-4, 4, 801)
        lost = np.array([N.cdf(x) for x in z])
        caught = np.array([N.cdf(x + d) if np.isfinite(d) else 1.0 for x in z])
        g = max(0.0, float((wrong * v_stop * caught - good * lost).max()))
        print(f"  stop check AUROC {a:.2f} (Gaussian model): {g:+.1f} points, so {100 * max(0, need - g) / late:.0f}% of the timeouts must be saved too to reach 74.6")
    t = sum(1 for e in eps.values() if not e[1] and e[0] >= 498) / n
    print(f"timeouts {100 * t:.1f}% of episodes; success of episodes alive at 450: {100 * V(450):.1f}%")


if __name__ == "__main__":
    main()
