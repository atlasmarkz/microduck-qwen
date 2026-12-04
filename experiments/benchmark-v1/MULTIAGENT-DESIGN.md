# Multi-MicroDuck harness — design (agreed 2026-12-04)

Replaces `experiments/multi-duck-v1`, which was a scripted controller on the true map (rooms visited in an order
computed from the true layout, A* on the true map, Qwen's decisions requested but never executed, scene contacts not
counted). Several MicroDucks share one MuJoCo world; each runs the real single-agent harness; a coordination layer sits
on top; evaluation follows the multi-robot ObjectNav protocol of the literature. Decisions below were agreed with the
user one by one; "default" marks technical choices proposed here and open to change before protocol 6.1 is frozen.

## 1. Task (agreed)

- Cooperative object search, find only (mainstream multi-robot ObjectNav: Co-NavGPT, MCoCoNav, HM3D-M³ have no return
  leg). Instruction: find the <colour> ball in another room; the target colour is unique and absent from the start room.
- All ducks start in the same start room as the single-agent tasks (MCoCoNav style), so team and single-robot runs
  share the start and the coordination effect is not confounded by a spatial head start.
- Team success: any duck declares arrival within the ObjectNav success region (viewpoint rule; AMENDMENT-1 filter
  d* ≥ 1 m).

## 2. Team sizes and scope (agreed)

- K = 1 (single-duck baseline on the same multi-agent code path), 2, 3, 4.
- Every method at K = 2 (the main comparison, as in Co-NavGPT and MCoCoNav).
- K = 3 and K = 4: Independent plus the two best methods at K = 2, chosen on the development set before any held-out
  run.

## 3. Methods (agreed: what the related work compares against)

| Arm | Source (used as baseline by) | Map | Who picks each duck's next exploration goal |
|---|---|---|---|
| Independent | lower bound (HM3D-M³ uses VLFM this way) | own | each duck alone (single-agent harness) |
| Greedy | Visser et al. 2013 (Co-NavGPT, MCoCoNav) | shared | each duck takes its nearest frontier |
| Cost-Utility | Juliá et al. 2012 (Co-NavGPT, MCoCoNav) | shared | assignment maximising frontier size − travel cost |
| Random Sample on Map | Co-NavGPT, MCoCoNav | shared | random explored-map goal per duck |
| Multi-SemExp | Chaplot et al. 2020 (Co-NavGPT, MCoCoNav) | shared | learned global policy (RL, trained on our training seeds) |
| Co-NavGPT | Yu et al. 2026 (MCoCoNav, DM³-Nav, HM3D-M³) | shared | central Qwen assigns frontiers from a map prompt |
| MCoCoNav | Shen et al. 2025 (DM³-Nav) | shared | each duck's Qwen scores frontiers (multimodal chain of thought), scores fused |
| DM³-Nav | Kashiri et al. 2026 (HM3D-M³) | own | decentralised intent broadcast: claims and sightings exchanged, no central planner |
| VLFM | Yokoyama et al. 2024 (HM3D-M³) | shared | value-map frontier choice, Qwen as the scorer in place of BLIP-2, independent decisions |

Multi-SemExp training (agreed 2026-12-04): SemExp's learned part is its global policy, which sees only the top-down
map and outputs a long-term goal; RL needs about a million steps and full MuJoCo runs at real time. The global policy
is therefore trained with PPO in a 2-D top-down version of the same procedural worlds (same room layouts and ball
placement, same depth field of view and map representation, simplified grid motion), on training seeds
124000–124999 only, then frozen and evaluated in full MuJoCo like every other method; each duck runs it on the shared
map (Multi-SemExp as in Co-NavGPT's baseline). The adaptation is disclosed.

Dropped: EGO-Swarm (an aerial swarm trajectory planner, not a goal-allocation method).
Planner (agreed 2026-12-04): every duck in every arm uses the frozen Qwen3-VL-4B with the termination rules (no LoRA).
As in the related work (Co-NavGPT, MCoCoNav, DM³-Nav, HM3D-M³ all keep one frozen, training-free VLM fixed across the
compared methods), the model is held constant and only coordination varies; whether fine-tuning helps is answered by
the single-agent study, not repeated here.

All arms share the walker, perception (RGB ball proposals + depth map), navigator, clearance guard, approach skill and
the declaration rule; they differ only in how exploration goals are chosen and what is shared. Each is an adaptation to
this setting, documented per arm with what was kept and what was changed from the paper.

## 4. Metrics (from the benchmarks' own code)

- Team SR (any duck succeeds), team SPL as MCoCoNav (max over ducks of each duck's SPL), MSPL as DM3-Nav / HM3D-M³
  (SR · d* / max(d*, max_j L_j)), DTG.
- Time to first sighting and makespan (simulation time), cooperation gain (1-duck makespan / team makespan),
  exploration redundancy (overlap of explored cells), duck–duck contact steps, scene contact steps, messages, VLM calls
  and VLM queue time.
- Statistics as protocol v1: Wilson intervals, layout bootstrap, paired tests with Holm; 3 repeats.

## 5. Implementation plan

1. Simulator: N ducks in one world (upstream `World(scene, count)`); our BAM override per duck (one motor controller
   per duck or per-duck slices), N ONNX gaits, N cameras at 5 Hz, one observer/control port pair per duck, per-duck
   scene-contact and duck–duck contact counters.
2. Runner: one process, one thread per duck with its own `SkillExecutor`; one shared Qwen model behind a lock.
3. Coordination interface: a hook in the explore skill's frontier choice (`Explorer.step`) plus a message bus and a
   map merger; each arm implements the hook.
4. Multi-SemExp: RL training of the global goal policy on training seeds (Colab or the local GPU), frozen before dev.
5. Team scorer (`bench_score` extension) and report.
6. Real-time factor per K on the Colab T4 (2 CPU cores). If physics or rendering cannot keep up with wall time, the
   multi-agent harness switches its wall-clock budgets to simulation time for every arm (default).
7. Protocol section 6.1 (seeds: training 124000–124999, development 125000–125099, held-out 130000–130031 — default),
   frozen before held-out runs; development runs choose the K = 3/4 methods.

## 6. Compute

- Held-out evaluation runs on Colab Linux T4 (AMENDMENT-2). Only one T4 session at a time is available, and the
  single-agent repeats occupy it for about three days; multi-agent development and the Multi-SemExp training run in the
  meantime (development locally; final numbers only from Colab).
