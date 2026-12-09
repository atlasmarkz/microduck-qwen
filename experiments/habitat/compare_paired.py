"""Paired comparison of two Habitat runs on the episodes both finished.

    python experiments/habitat/compare_paired.py A_DIR [A_DIR ...] -- B_DIR [B_DIR ...]

Each DIR is searched for episodes.jsonl (all parts, resumes included); an episode is keyed by scene/episode_id, so a
resumed run's records join its first run's. Prints SR and SPL (habitat's: success within 0.2 m of a goal view point),
the failure split (timeout: the 500-step limit; wrong stop: stopped earlier without success), the per-goal SR, and an
exact two-sided McNemar test on the success pairs.
"""

import json
import sys
from math import comb
from pathlib import Path

MAX_STEPS = 500


def load(dirs):
    eps = {}
    for d in dirs:
        for f in sorted(Path(d).rglob("episodes.jsonl")):
            for line in open(f):
                r = json.loads(line)
                eps[f"{r['scene']}/{r['episode_id']}"] = r
    return eps


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(name, rows):
    n = len(rows)
    sr = sum(r["metrics"]["success"] for r in rows) / n
    spl = sum(r["metrics"]["spl"] for r in rows) / n
    fail = [r for r in rows if not r["metrics"]["success"]]
    timeout = sum(r["steps"] >= MAX_STEPS for r in fail)
    print(f"{name:>4}: n={n}  SR {100 * sr:.1f}  SPL {100 * spl:.1f}  failures {len(fail)} "
          f"(timeout {timeout}, wrong stop {len(fail) - timeout})  mean steps {sum(r['steps'] for r in rows) / n:.0f}")


def main():
    args = sys.argv[1:]
    cut = args.index("--")
    a, b = load(args[:cut]), load(args[cut + 1:])
    keys = sorted(set(a) & set(b))
    print(f"A {len(a)} episodes, B {len(b)}, paired {len(keys)}")
    describe("A", [a[k] for k in keys])
    describe("B", [b[k] for k in keys])
    only_a = sum(a[k]["metrics"]["success"] > b[k]["metrics"]["success"] for k in keys)
    only_b = sum(b[k]["metrics"]["success"] > a[k]["metrics"]["success"] for k in keys)
    print(f"success only in A: {only_a}, only in B: {only_b}, exact McNemar p = {mcnemar(only_a, only_b):.3f}")
    goals = sorted({a[k]["goal"] for k in keys})
    for g in goals:
        ks = [k for k in keys if a[k]["goal"] == g]
        sa = sum(a[k]["metrics"]["success"] for k in ks)
        sb = sum(b[k]["metrics"]["success"] for k in ks)
        print(f"  {g:<11} n={len(ks):>2}  A {int(sa):>2}  B {int(sb):>2}")


if __name__ == "__main__":
    main()
