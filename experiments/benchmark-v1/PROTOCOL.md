# Benchmark protocol v1 — FROZEN 2026-12-04

Status: approved by the user and frozen before any held-out run. Its sha256 goes into every result file; changing it
means a new version (v2), not an edit. Multi-agent section 6.1 is added (and the file re-frozen as v1.1) once its
design is agreed, before any multi-agent run.

## 1. Goal

Replace the project's own metrics (37.5 cm reach, 17.5 cm return, completion counts) with the protocols used by the
navigation literature, and report the existing harness under them:

- Step 1 (this machine, MuJoCo + MicroDuck): Habitat ObjectNav / PointNav definitions applied to our own task.
- Step 2 (Colab Pro, Habitat + HM3D): the same harness on the mainstream benchmarks. A separate protocol section is
  written before step 2 starts.

| | Single agent | Multi agent |
|---|---|---|
| Step 1, MuJoCo | ObjectNav + PointNav metrics on our find-and-return task | to be decided (see 6) |
| Step 2, Habitat | HM3D v2 ObjectNav val; HM3D-OVON val (as HarnessVLN reports) | 2-robot ObjectNav on HM3D v0.2 val (Co-NavGPT / MCoCoNav protocol); HM3D-M3 val (K = 2–4) |

## 2. Definitions (step 1)

Taken from habitat-lab (`config/habitat/task/objectnav.yaml`, `default_structured_configs.py`) and Anderson et al. 2018.

- **Map for geodesics.** A 5 cm grid built from the scene file (walls, pillars, balls). A cell is navigable when its
  centre is at least 0.14 m (the navigator's body radius) from every obstacle. Geodesic distance is the shortest
  8-connected path over navigable cells. Built from the scene's truth, used only for scoring.
- **Viewpoints of a ball.** Navigable cells within 1.0 m (Euclidean) of the ball centre from which the straight line at
  camera height to the ball centre crosses no wall or pillar. This is habitat's viewpoint construction.
- **Declared arrival** (habitat's STOP). The planner's first decision after the robot has stopped moving that is
  `return_home`, `done` or `stop`. For a task without a return, it is the terminal decision.
- **Find success (ObjectNav).** At declared arrival, the geodesic distance from the robot to the nearest viewpoint of
  any target instance is ≤ 0.1 m.
- **Return success (PointNav).** The episode ends with `done`, and the final pose is ≤ 0.2 m (geodesic) from the start.
- **Task success (SR, headline).** Find success and return success (when the instruction asks for a return), no fall,
  and the episode ends within its decision limit.
- **Strict reach (reported alongside).** Find success with the old 0.375 m bound to the ball centre in place of the
  viewpoint rule.
- **Path length L.** Trunk x-y from the 10 Hz pose log, resampled to keep a point only after 5 cm of displacement, so
  gait sway does not add length. Summed from the start to the end of the episode.
- **Optimal length L\*.** 2 × geodesic(start, nearest viewpoint) for find-and-return tasks; geodesic(start, nearest
  viewpoint) for tasks without a return.
- **SPL** = SR × L\* / max(L, L\*). **SoftSPL** for the find leg, as in habitat: max(0, 1 − d_arrival / d\*) × d\* / max(L_find, d\*).
- **DTG** = geodesic distance from the declared-arrival pose to the nearest viewpoint (0 when inside the set).
- **Collisions.** As in habitat, contact does not fail an episode; a fall does. Contact steps between the robot and
  walls, pillars or balls are reported per episode, together with a collision-free SR (task success and zero contact
  steps).

Task families: cross-room search (find + return) and "approach the leftmost ball and return" (instance goal, same
metrics) are scored as above. The fixed 20 cm move tasks are not navigation; they keep the executor tolerance (±5 cm,
lateral < 8 cm) and are reported in a separate column.

## 3. Arms

Same walker (`alpha_walking.onnx`), same executor build:

Baselines
- B1. Scripted planner + harness (no VLM): the fixed skill sequence the instruction implies (explore → approach →
  return_home → done; approach → return_home → done; move → done), with the target colour read from the task
  definition. Shows what the VLM adds over plain rules.
- B2. Primitive-only: frozen Qwen3-VL-4B with bounded move/turn primitives and no harness skills, up to 40 decisions
  (0/80 on the dev set). Run once on the held-out set: harness vs no harness.

VLM arms (five-decision limit)
1. frozen Qwen3-VL-4B + harness
2. frozen + harness + termination rules
3. LoRA (`lang-v2`) + harness
4. LoRA + harness + termination rules (new; the cell missing from the report)

Repeats: the runs are not deterministic (wall-clock budgets in the harness, 5 Hz camera timing; earlier repeated runs of
one baseline ranged 11–15 of 18). B1 and arms 1–4 are run 3 times on the held-out set; B2 once. Per-arm numbers are the
mean ± std over runs; paired tests compare per-task outcomes pooled over the 3 runs (exact sign / McNemar on run-level
majority, both reported). Estimated compute: about 2.5–3 days on the RTX 3060.

Platforms: runs are split between this machine (Windows, RTX 3060) and Colab Pro (Linux) through the Colab CLI. A whole
repeat runs every arm on one platform, so the platform is a blocking factor balanced across arms and never coincides
with one arm. Each result file records the platform and GPU. Before held-out runs start, the same 8 dev tasks are run
on both platforms with one arm to check that the platform does not change outcomes beyond run-to-run variation.

## 4. Data

- **Dev set (re-scored offline, no new runs).** The 4 × 80 uncut episodes in `runs/lang/free-*-99200/99300`
  (16 layouts). The termination rules were developed on these failures, so these numbers are labelled development.
- **Held-out set (new runs).** Layout seeds 120000–120031 (32 layouts, 160 tasks per arm, same task mix as the dev
  set: 1 approach-and-return, 1 fixed move, 3 cross-room searches per layout). No seed at or above 100000 has been used
  by any earlier run. Nobody looks at these layouts before the runs finish. Estimated time: about 4.4 h per arm on the
  RTX 3060, about 18 h for four arms.

## 5. Statistics

- SR with a Wilson 95% interval per arm and task family.
- Paired arm comparisons: exact two-sided McNemar on the same tasks.
- SPL, SoftSPL, DTG: mean with a 95% bootstrap interval, resampling layouts (tasks within a layout are not independent).
- Every number names its set (dev or held-out). Dev and held-out are never pooled.
- The family of paired arm comparisons on the held-out set is corrected with Holm–Bonferroni; uncorrected p-values are
  shown next to the corrected ones.
- Cost per episode is reported for every arm: wall time, simulated time, number of VLM calls, mean VLM latency.

## 5.1 Scope and disclosed privileges

- Step 1 is an in-domain study on a custom environment (a small biped with a 50 Hz learned gait in MuJoCo). Its
  numbers are not comparable with published HM3D results; comparability is the job of step 2.
- Like habitat's ObjectNav (GPS + compass sensor), the harness reads the simulator pose. Maps are built from simulated
  depth only. Ball detection uses RGB colour thresholds, never simulator segmentation. The true scene is used for
  scoring and for the executor's safety stop (fall / clearance), not for choosing routes or frontiers.
- The LoRA training data comes from layout seeds 61700–97202 (checked in `data/lang-v2`), disjoint from the held-out
  range.
- No real-robot experiment is part of this protocol.

## 6. Multi-agent in MuJoCo

`experiments/multi-duck-v1/run_benchmark.py` is not the harness: rooms are visited in an order computed from the true
room layout, paths are planned on the true map, and Qwen's decisions are requested but never change what the robots do
(only the final `done` is recorded). Scene contacts (walls, pillars, balls) are logged but not part of success; 22 of
the 30 recorded team successes have scene contacts. Those 58 episodes are not re-scored as harness results.

Decision (2026-12-04): build a real multi-duck harness. Each duck runs the single-agent harness (its own depth map,
frontier exploration, Qwen decisions that are executed), with a coordination layer on top (independent, decentralized
messages, centralized assignment). It is scored with the metrics of section 2 plus team metrics (team SR, makespan,
inter-robot contacts, repeated room entries). Its design is agreed separately and added here as section 6.1 before
any multi-agent run.

Decisions taken: C1 collisions follow habitat (section 2); C3 held-out size 32 layouts (section 4).

## 7. Freeze rules

- After freezing: no change to the harness, the adapters, the scorer or the thresholds until all held-out runs finish.
- The scorer is validated first on the dev runs (reproducing the old verdicts where the definitions coincide), before
  any held-out run starts.
- Each result file records the protocol sha256, the git commit, the adapter hash and the walker hash.
- Results are committed and pushed after each completed arm. The report is updated only after all results are in and
  checked.
