"""Aggregate bench_score records into the protocol v1 table (experiments/benchmark-v1/PROTOCOL.md, section 5).

    python -m microduck_qwen.bench_report scores.jsonl [...] --arm-of RUN_PREFIX=ARM ... --out table.md

SR: Wilson 95 % interval. SPL / SoftSPL / DTG: mean with a 95 % bootstrap interval resampling layouts. Paired arm
comparisons: exact two-sided McNemar on the same tasks, Holm-Bonferroni across the family.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

FAMILIES = ("find_return", "find", "move")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap(records, key, rounds=2000, seed=0):
    """Mean of `key` and a 95 % interval from resampling layouts (seed) with replacement."""
    by_layout = defaultdict(list)
    for r in records:
        if r.get(key) is not None:
            by_layout[r["seed"]].append(float(r[key]))
    layouts = list(by_layout)
    if not layouts:
        return (float("nan"),) * 3
    values = [v for layout in layouts for v in by_layout[layout]]
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        sample = [v for layout in (rng.choice(layouts) for _ in layouts) for v in by_layout[layout]]
        means.append(sum(sample) / len(sample))
    means.sort()
    return sum(values) / len(values), means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def rate(records, key="success"):
    k = sum(bool(r.get(key)) for r in records)
    return (k, len(records), *wilson(k, len(records)))


def arm_rows(records):
    """AMENDMENT-1 groups: objectnav (d* >= 1 m), instance_approach (d* < 1 m), move."""
    valid = [r for r in records if r.get("valid")]
    objectnav = [r for r in valid if r.get("group") == "objectnav"]
    instance = [r for r in valid if r.get("group") == "instance_approach"]
    moves = [r for r in valid if r.get("group") == "move"]
    out = {"SR": rate(valid), "SR_objectnav": rate(objectnav), "SR_instance": rate(instance), "SR_move": rate(moves),
           "SR_objectnav_return": rate([r for r in objectnav if r["kind"] == "find_return"]),
           "SR_objectnav_find": rate([r for r in objectnav if r["kind"] == "find"]),
           "strict_objectnav": rate(objectnav, "strict_success"),
           "collision_free": rate(valid, "collision_free_success")}
    for key in ("spl", "soft_spl", "dtg_m"):
        out[key] = bootstrap(objectnav, key)
    for key in ("path_m", "contacts", "vlm_calls", "vlm_latency_s", "sim_s"):
        out[key] = bootstrap(valid, key)
    return out


def fmt_rate(cell):
    k, n, lo, hi = cell
    return f"{k}/{n} ({100 * k / n:.1f}%, {100 * lo:.1f}–{100 * hi:.1f})" if n else "–"


def fmt_mean(cell, digits=3):
    mean, lo, hi = cell
    return "–" if mean != mean else f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def table(arms, title):
    lines = [f"### {title}", "",
             "ObjectNav columns: episodes with d* ≥ 1 m (AMENDMENT-1). SR cells: k/n (%, Wilson 95%); means: [bootstrap "
             "95% over layouts].", "",
             "| Arm | SR (all) | ObjectNav SR | ObjectNav SR (find+return) | ObjectNav SR (find) | SPL | SoftSPL | DTG (m) | "
             "Strict-reach SR (ObjectNav eps) | Instance-approach SR | Move SR | Collision-free SR | Contacts/ep | "
             "VLM calls/ep | Sim s/ep |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in arms.items():
        lines.append(f"| {name} | {fmt_rate(rows['SR'])} | {fmt_rate(rows['SR_objectnav'])} | "
                     f"{fmt_rate(rows['SR_objectnav_return'])} | {fmt_rate(rows['SR_objectnav_find'])} | "
                     f"{fmt_mean(rows['spl'])} | {fmt_mean(rows['soft_spl'])} | {fmt_mean(rows['dtg_m'], 2)} | "
                     f"{fmt_rate(rows['strict_objectnav'])} | {fmt_rate(rows['SR_instance'])} | {fmt_rate(rows['SR_move'])} | "
                     f"{fmt_rate(rows['collision_free'])} | {fmt_mean(rows['contacts'], 1)} | "
                     f"{fmt_mean(rows['vlm_calls'], 2)} | {fmt_mean(rows['sim_s'], 1)} |")
    return lines


def paired(by_arm, pairs):
    keyed = {arm: {(r["seed"], r["task"]): bool(r["success"]) for r in rs if r.get("valid")} for arm, rs in by_arm.items()}
    rows = []
    for a, b in pairs:
        common = sorted(set(keyed[a]) & set(keyed[b]))
        only_a = sum(keyed[a][t] and not keyed[b][t] for t in common)
        only_b = sum(keyed[b][t] and not keyed[a][t] for t in common)
        rows.append([a, b, len(common), only_a, only_b, mcnemar_exact(only_a, only_b)])
    for row, adj in zip(rows, holm([r[5] for r in rows])):
        row.append(adj)
    lines = ["| A | B | Tasks | Only A | Only B | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {n} | {oa} | {ob} | {p:.4g} | {h:.4g} |" for a, b, n, oa, ob, p, h in rows]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", nargs="+")
    parser.add_argument("--arm-of", nargs="+", required=True, help="RUN_PREFIX=ARM, e.g. free-frozen=frozen")
    parser.add_argument("--pairs", nargs="*", default=[], help="A:B arm pairs for paired tests")
    parser.add_argument("--title", default="Results")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    mapping = [item.split("=", 1) for item in args.arm_of]
    by_arm = defaultdict(list)
    for path in args.scores:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            arm = next((name for prefix, name in mapping if record["run"].startswith(prefix)), None)
            if arm:
                by_arm[arm].append(record)
    ordered = {name: arm_rows(by_arm[name]) for _, name in mapping if name in by_arm}
    lines = table(ordered, args.title)
    if args.pairs:
        lines += ["", "Paired comparisons (same tasks):", ""] + paired(by_arm, [p.split(":") for p in args.pairs])
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
