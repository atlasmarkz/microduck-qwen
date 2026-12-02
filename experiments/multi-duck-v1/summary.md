# Multi-MicroDuck Cooperative Search Benchmark (`multi-duck-v1`)

Controlled 58-episode evaluation on **fresh unseen MuJoCo layouts** comparing single-robot and multi-robot (2–4 MicroDucks) cooperative visual search under full 50 Hz rigid-body bipedal dynamics (`alpha_walking.onnx`) and a shared 4-bit `Qwen3-VL-4B` (`lang-v2`) planner on Colab Tesla T4.

## Protocol & Fairness Controls

- **Scene composition**: 1, 2, or 4 MicroDucks composed into one shared MuJoCo world via `MjSpec.attach` (`duck_a/`–`duck_d/`) with XL330 actuator torque clamping (`0.64 Nm`).
- **Zero spatial head start**: All robots spawn inside `start_room`, and every procedural seed queries the unique ball color absent from `start_room` (present in exactly one non-start room).
- **Scoring**: Physical target reach (`<= 37.5 cm`), full return completion (finder reaches target, returns within `25 cm` of its start slot—all 30 passing runs finished `<= 16.6 cm`—and emits terminal `done`), right-censored sighting latency (capped at `95.0 s` / `115.0 s`), repeated non-start room overlap, 50 Hz inter-robot contact steps, and message count.
- **Boundary**: Navigation uses simulator pose and known room topology for A* planning with `0.44 m` dynamic peer inflation alongside calibrated `640x360` first-person RGB-D perception.

## Experiment A — 2×2 Coordination Ablation (10 unseen seeds `99500–99509`, 95.0 s cap)

| Configuration | Sight | Reach | Full Return | Censored Sight (s) | Makespan (s) | Uniq. Rooms | Overlap (tot.) | Inter-Duck Contacts | Msgs / ep | Qwen Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_1duck` | 7/10 | 7/10 | 5/10 | 41.5 | 81.7 | 1.40 | 0 | 0 | 0.0 | 2.9 |
| `indep_2duck` | 9/10 | 8/10 | 4/10 | 29.5 | 89.0 | 1.70 | 10 | 59 | 0.0 | 5.9 |
| `decent_2duck` (DM³-Nav) | **10/10** | **10/10** | **7/10** | **20.3** | **73.9** | 1.50 | **0** | **0** | 3.6 | 5.7 |
| `central_2duck` (Co-NavGPT) | **10/10** | **10/10** | **7/10** | 21.2 | **73.9** | 1.50 | **0** | **0** | 3.0 | 5.7 |

### Exact Paired Tests (Two-Sided Sign Test, `n = 10`)
- **Overlap reduction** (`decent`/`central` vs. `indep`): 8/10 improved, 0 worse (**`p = 0.0078`**; `10 → 0`).
- **Makespan reduction** (`decent`/`central` vs. `indep`): 7/10 faster, 0 slower (**`p = 0.0156`**; `89.0 s → 73.9 s`).
- **Censored sighting latency** (`decent`/`central` vs. `single`): 5/10 faster, 0 slower (`p = 0.0625`; `41.5 s → 20.3–21.2 s`).
- **Failure diagnosis**: All 3 missed coordinated episodes (`99500`, `99504`, `99505`) physically reached the unique target ball (`25.4–27.8 cm`) at `64.0–72.8 s`, but hit the `95.0 s` simulation budget on the return leg (`2.42–4.10 m` from home).

## Experiment B — 3×3 (9-Room) Team Scaling (6 unseen seeds `99600–99605`, 115.0 s cap)

| Configuration | Sight | Reach | Full Return | Censored Sight (s) | Makespan (s) | Uniq. Rooms | Overlap (tot.) | Inter-Duck Contacts | Msgs / ep | Qwen Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_1duck` | 3/6 | 3/6 | 2/6 | 72.6 | 100.1 | 2.17 | 0 | 0 | 0.0 | 2.3 |
| `central_2duck` | 3/6 | 3/6 | 2/6 | 74.9 | 100.1 | 2.50 | 6 | 0 | 2.5 | 3.7 |
| `central_4duck` | **5/6** | **4/6** | **3/6** | **53.4** | **99.0** | **3.50** | 16 | 12 | 4.8 | 7.5 |

Scaling to 4 ducks increases target discovery (`3/6 → 5/6`) and unique room coverage (`2.17 → 3.50`), while exposing doorway transit congestion when four bipeds exit the same starting room (`16` transit overlaps, `12` contact steps on seed `99605`, min separation `0.11 m`).

## Files
- `results.json` — Raw per-episode records for all 58 episodes.
- `run_benchmark.py` — Reproducible Colab T4 benchmark runner.
- `../../assets/multi-duck-benchmark.png` — Two-panel summary figure.
