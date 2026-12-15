# Benchmark protocol v1, section 6.1: multi-MicroDuck cooperative search

Status: frozen 2026-12-15 for the baselines, before any multi-robot held-out episode was run (sha256 in
`PROTOCOL-MULTI.sha256`). The project owner asked for the baselines to run first; CoVer-Nav (Ours) is not part of this
version and is added by an amendment before its own held-out run, on the same layouts, platform and scorer.
Design decisions behind it: `MULTIAGENT-DESIGN.md`. Scoring definitions reuse section 2 of `PROTOCOL.md` and
AMENDMENT-1.

## 1. Task

- Cooperative object search, find only. Instruction: a held-out (valid split) phrasing of "find the <colour> ball in
  another room" with no return tail. Target: the one ball colour absent from the start room and present in exactly
  one other room of the 3 x 3 world (house scale; `team_run.py --world 3 3`) (`team_run.unique_target`); a layout without such a colour is skipped, in seed order.
- All ducks start in the start room in a side-by-side row (`sim_native.spawn_slots`); duck 0 at the single-agent start.
- Each duck runs the deployed single-agent loop (frozen Qwen3-VL-4B + termination rules, at most 5 decisions); one
  shared model. The first `stop` / `done` of any duck is the team's declaration; teammates are then cancelled.
- A fall fails the episode (PROTOCOL.md section 2). All ducks share one physics world, so a fall stops the simulator
  for the whole team: the episode is recorded (`team.json` "fell") and scored as a failure, never re-run.

## 2. Methods and team sizes

- K = 1 (the same code path with one duck): one configuration.
- K = 2: Independent, Greedy, Cost-Utility, Random Sample on Map, Multi-SemExp, Co-NavGPT, MCoCoNav, DM3-Nav, VLFM.
- K = 3 and K = 4: Independent plus the two best methods at K = 2 on the development set (selection rule in 4).
- Implementations: `microduck_qwen/coordination.py`; Multi-SemExp policy: `experiments/benchmark-v1/semexp-v3/policy.pt`
  (3 x 3 world; frozen before any development run that selects methods). Its long-term goals are sampled from the policy, as SemExp
  does at test time, from a generator seeded with the episode seed.
- Development selection result, 3 x 3 (2026-12-05, `experiments/benchmark-v1/multi/dev-select-3x3/`, native Windows):
  team SR / MSPL: Cost-Utility 10/10, 0.603; Multi-SemExp 10/10, 0.513; DM3-Nav 8/10, 0.479; VLFM 8/10, 0.476 (one fall);
  Co-NavGPT 8/10, 0.460; MCoCoNav 7/10, 0.425; Greedy 7/10, 0.408; Random 6/10, 0.328; Independent K = 2 8/10, 0.437;
  K = 1 4/10, 0.288. K = 3/4: Independent, Cost-Utility, Multi-SemExp.
- The 2 x 2 pilot (`experiments/benchmark-v1/multi/dev-select/`) reached 10/10 for every K = 2 method and does not
  discriminate; it is kept as a pilot and not used for selection.

## 3. Metrics (`team_score.py`)

Per episode: team success (viewpoint rule; d* = shortest geodesic from any duck's start to the success region, episodes
with d* < 1 m reported separately), team SPL (standard geodesic SPL of the duck whose declaration succeeded), MSPL
(SR * d* / max(d*, max_j L_j)), SoftSPL (habitat's progress-weighted SPL of the declaring duck, or of the duck with
the most progress when nobody declared; 0 after a fall), SCT (Yokoyama et al. 2021: SR * C* / max(C*, makespan), C* =
d* / 0.12 m/s, the duck's measured cruising speed), DTG, makespan (simulation time to the declaration), time to first
sighting, time from first sighting to the declaration,
exploration redundancy (overlap of visited 0.25 m cells), cooperation gain (K = 1 makespan / team makespan on the same
layout), duck-duck and scene contact steps, messages, VLM calls, VLM queue time.

## 4. Data

- Training (Multi-SemExp only): layout seeds 124000–124999.
- Development: 125000–125099. Method selection for K = 3/4: run every K = 2 method on the first 10 valid development
  layouts; rank methods other than Independent by team SR, then MSPL; take the top two.
- Held-out: the first 32 valid layouts from seed 130000 on. No seed at or above 126000 has been used by any run.

## 5. Statistics

As section 5 of `PROTOCOL.md`: Wilson intervals for team SR, layout bootstrap for continuous metrics, paired tests on
the same layouts with Holm correction across the K = 2 method family; 3 repeats per configuration, mean ± std. Numbers
from fewer than 3 finished repeats are labelled with the repeats they come from.

## 6. Platform

Every multi-robot MuJoCo run, development and held-out, on the local native
Windows machine (RTX 3060), one episode at a time, at zero Colab compute units (Colab is reserved for the Habitat main
study). WSL2 cannot be used: its D3D12 rendering is 5-15x slower and the 3 x 3 multi-robot cameras go stale
(AMENDMENT-3, rendering-cost section). The development selection above ran on this platform.

## 7. Freeze rules and execution

- Runner: `scripts/pipelines/eval-multi-heldout.sh REPEAT`. All layouts 130000–130031 are valid, so the held-out set is
  exactly these 32. They run in four groups of eight; every K <= 2 configuration finishes a group before the next group
  starts, then K = 3/4 in the same way.
- An interrupted group (machine switched off) is moved aside unscored and redone from its first layout; a finished group
  is never re-run. A repeat is scored only after all of its 64 groups have finished.
- Code: git tree of `microduck_qwen/` `e921881c899af93a25fbdc5ff52e816a1ea8fa13` (commit 972554d). The runner refuses any
  other tree. Runs execute from a separate checkout so that development in the main one cannot change them.
- Environment: `MICRODUCK_TERMINATION=1 MICRODUCK_MAP_ESCAPE=0 MICRODUCK_LEGALITY=0`, no adapter.
- The development selection ran on commit d591904. Later changes to shared code act only for CoVer-Nav (its hooks are
  no-ops for the other methods) or add metrics to the scorer.
- K = 3 and K = 4 were checked for function only, on development layout 125070, before the freeze.
- Each start writes a meta file with the protocol hash, code tree, commit, walker and Multi-SemExp policy hashes,
  library versions and GPU.
