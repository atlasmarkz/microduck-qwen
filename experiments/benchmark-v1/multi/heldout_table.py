"""Table of one multi-robot held-out repeat (PROTOCOL-MULTI.md sections 3 and 5) from team_score's jsonl.

    python experiments/benchmark-v1/multi/heldout_table.py experiments/benchmark-v1/multi/heldout/rep1.jsonl --repeat 1

Paired tests (fixed in this script before the scores of repeat 1 were read): every K = 2 coordination method against
Independent K = 2 on the same layouts, Holm-corrected over those 8 tests; team SR by exact McNemar, MSPL by a
two-sided sign-flip permutation test on the per-layout differences.
"""

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from microduck_qwen.bench_report import bootstrap, holm, mcnemar_exact, wilson  # noqa: E402

K2 = ["independent", "greedy", "cost_utility", "random", "multi_semexp", "conavgpt", "mcoconav", "dm3nav", "vlfm"]
K34 = ["independent", "cost_utility", "multi_semexp"]
NAMES = {"independent": "Independent", "greedy": "Greedy Frontier", "cost_utility": "Cost-Utility",
         "random": "Random Sampling", "multi_semexp": "Multi-SemExp", "conavgpt": "Co-NavGPT", "mcoconav": "MCoCoNav",
         "dm3nav": "DM3-Nav", "vlfm": "VLFM"}
CONFIGS = [(1, "independent")] + [(2, m) for m in K2] + [(k, m) for k in (3, 4) for m in K34]
LAYOUTS = range(130000, 130032)


def permutation(differences, rounds=20000, seed=0):
    rng = random.Random(seed)
    observed = abs(sum(differences))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in differences)) >= observed - 1e-12 for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", type=Path)
    parser.add_argument("--repeat", required=True)
    args = parser.parse_args()
    runs = {}
    for line in args.scores.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (int(r["run"].split("-k")[1][0]), r["arm"])
        assert r["ducks"] == key[0] and r["run"].startswith(f"{r['arm']}-k"), r["run"]
        assert r["seed"] not in runs.setdefault(key, {}), (key, r["seed"])
        runs[key][r["seed"]] = r
    assert set(runs) == set(CONFIGS), set(runs) ^ set(CONFIGS)
    assert all(set(v) == set(LAYOUTS) for v in runs.values()), "a configuration misses layouts"

    def eligible(key):
        return {s: r for s, r in runs[key].items() if r["group"] == "objectnav"}

    def label(key):
        return "Single Agent" if key[0] == 1 else NAMES[key[1]]

    def mean(rows, field, scale=100, digits=1):
        m, lo, hi = bootstrap(rows, field)
        return f"{m * scale:.{digits}f} [{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]"

    print(f"### Multi-robot held-out set, run {args.repeat} (32 layouts, seeds 130000-130031; native Windows, RTX 3060)\n")
    print("Episodes with d* >= 1 m. SR: k/n (%, Wilson 95%); means: [bootstrap 95% over layouts]. Makespan and cooperation "
          "gain (K=1 makespan / team makespan) over successful episodes (for the gain, layouts where both succeed).\n")
    print("| K | Method | SR | SPL (%) | MSPL (%) | SoftSPL (%) | SCT (%) | DTG (m) | Makespan (s) | Gain | Redundancy | "
          "Contact steps | No declaration | Wrong declaration | Falls | VLM calls | Messages |")
    print("|" + "---|" * 17)
    single = eligible((1, "independent"))
    for key in CONFIGS:
        rows = list(eligible(key).values())
        n, k = len(rows), sum(r["success"] for r in rows)
        lo, hi = wilson(k, n)
        won = [r for r in rows if r["success"]]
        gains = [single[r["seed"]]["makespan_sim_s"] / r["makespan_sim_s"] for r in won
                 if key[0] > 1 and r["seed"] in single and single[r["seed"]]["success"]]
        falls = sum(r["fell"] for r in rows)
        silent = sum(r["declaring_duck"] is None and not r["fell"] for r in rows)
        average = lambda field: (lambda v: f"{sum(v) / len(v):.1f}" if v else "-")([r[field] for r in rows if r[field] is not None])
        print(f"| {key[0]} | {label(key)} | {k}/{n} ({100 * k / n:.1f}%, {100 * lo:.1f}-{100 * hi:.1f}) | "
              f"{mean(rows, 'team_spl')} | {mean(rows, 'mspl')} | {mean(rows, 'soft_spl')} | {mean(rows, 'sct')} | "
              f"{mean(rows, 'dtg_m', 1, 2)} | {mean(won, 'makespan_sim_s', 1)} | "
              f"{f'{sum(gains) / len(gains):.2f} (n={len(gains)})' if gains else '-'} | "
              f"{mean(rows, 'redundancy', 1, 2) if key[0] > 1 else '-'} | "
              f"{average('duck_duck_contact_steps') if key[0] > 1 else '-'} | {silent} | {n - k - silent - falls} | {falls} | "
              f"{average('vlm_calls')} | {average('messages')} |")

    base = eligible((2, "independent"))
    tests = []
    for method in K2[1:]:
        other = eligible((2, method))
        shared = sorted(set(base) & set(other))
        only_base = sum(base[s]["success"] and not other[s]["success"] for s in shared)
        only_other = sum(other[s]["success"] and not base[s]["success"] for s in shared)
        delta = [other[s]["mspl"] - base[s]["mspl"] for s in shared]
        tests.append((method, len(shared), only_other, only_base, mcnemar_exact(only_base, only_other),
                      100 * sum(delta) / len(delta), permutation(delta)))
    print("\nPaired comparisons with Independent (K = 2, same layouts; Holm over the 8 methods):\n")
    print("| Method | Layouts | Only method succeeds | Only Independent succeeds | SR p (McNemar) | SR Holm p | MSPL difference | "
          "MSPL p (permutation) | MSPL Holm p |")
    print("|" + "---|" * 9)
    for t, sr, ms in zip(tests, holm([t[4] for t in tests]), holm([t[6] for t in tests])):
        print(f"| {NAMES[t[0]]} | {t[1]} | {t[2]} | {t[3]} | {t[4]:.3g} | {sr:.3g} | {t[5]:+.1f} | {t[6]:.3g} | {ms:.3g} |")

    short = {f"{label(key)} K={key[0]}": len(LAYOUTS) - len(eligible(key)) for key in CONFIGS if len(eligible(key)) < len(LAYOUTS)}
    print(f"\nEpisodes with d* < 1 m, reported separately: {short or 'none'}.")


if __name__ == "__main__":
    main()
