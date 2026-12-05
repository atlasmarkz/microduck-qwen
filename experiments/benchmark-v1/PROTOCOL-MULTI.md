# Benchmark protocol v1, section 6.1: multi-MicroDuck cooperative search — DRAFT (not frozen)

Status: draft. To be reviewed with the user and frozen (sha256 recorded, committed) before any multi-agent held-out
run. Design decisions behind it: `MULTIAGENT-DESIGN.md`. Scoring definitions reuse section 2 of `PROTOCOL.md` and
AMENDMENT-1.

## 1. Task

- Cooperative object search, find only. Instruction: a held-out (valid split) phrasing of "find the <colour> ball in
  another room" with no return tail. Target: the one ball colour absent from the start room and present in exactly
  one other room of the 2 x 2 world (`team_run.unique_target`); a layout without such a colour is skipped, in seed order.
- All ducks start in the start room in a side-by-side row (`sim_native.spawn_slots`); duck 0 at the single-agent start.
- Each duck runs the deployed single-agent loop (frozen Qwen3-VL-4B + termination rules, at most 5 decisions); one
  shared model. The first `stop` / `done` of any duck is the team's declaration; teammates are then cancelled.
- A fall fails the episode (PROTOCOL.md section 2). All ducks share one physics world, so a fall stops the simulator
  for the whole team: the episode is recorded (`team.json` "fell") and scored as a failure, never re-run.

## 2. Methods and team sizes

- K = 1 (the same code path with one duck): one configuration.
- K = 2: Independent, Greedy, Cost-Utility, Random Sample on Map, Multi-SemExp, Co-NavGPT, MCoCoNav, DM3-Nav, VLFM.
- K = 3 and K = 4: Independent plus the two best methods at K = 2 on the development set (selection rule in 4).
- Implementations: `microduck_qwen/coordination.py`; Multi-SemExp policy: `experiments/benchmark-v1/semexp-v2/policy.pt`
  (frozen before any development run that selects methods). Its long-term goals are sampled from the policy, as SemExp
  does at test time, from a generator seeded with the episode seed.
- Development selection result (2026-12-05, `experiments/benchmark-v1/multi/dev-select/`): every K = 2 method reached
  10/10; by MSPL the top two are DM3-Nav (0.651) and Cost-Utility (0.626). K = 3/4: Independent, DM3-Nav, Cost-Utility.

## 3. Metrics (`team_score.py`)

Per episode: team success (viewpoint rule; d* = shortest geodesic from any duck's start to the success region, episodes
with d* < 1 m reported separately), team SPL (standard geodesic SPL of the duck whose declaration succeeded), MSPL
(SR * d* / max(d*, max_j L_j)), DTG, makespan (simulation time to the declaration), time to first sighting,
exploration redundancy (overlap of visited 0.25 m cells), cooperation gain (K = 1 makespan / team makespan on the same
layout), duck-duck and scene contact steps, messages, VLM calls, VLM queue time.

## 4. Data

- Training (Multi-SemExp only): layout seeds 124000–124999.
- Development: 125000–125099. Method selection for K = 3/4: run every K = 2 method on the first 10 valid development
  layouts; rank methods other than Independent by team SR, then MSPL; take the top two.
- Held-out: the first 32 valid layouts from seed 130000 on. No seed at or above 126000 has been used by any run.

## 5. Statistics

As section 5 of `PROTOCOL.md`: Wilson intervals for team SR, layout bootstrap for continuous metrics, paired tests on
the same layouts with Holm correction across the K = 2 method family; 3 repeats per configuration, mean ± std.

## 6. Platform

Held-out runs: Colab Linux T4 (AMENDMENT-2). Development runs (method selection) ran on the local Windows machine
(RTX 3060), since the single Colab T4 session was running single-agent repeat 1. Episodes per runtime in parallel only if the parallel measurement (planned after
single-agent repeat 1) shows an unchanged real-time factor and negligible VLM queue time; the degree of parallelism is
then the same for every method and team size, and recorded per run.
