# Plan v2: our multi-robot method and the experiments that test it (approved by the user 2026-12-06)

Goal: a paper claiming that **our multi-robot method beats existing multi-robot methods on HM3D v0.2 multi-robot
ObjectNav, with the same small open VLM and the same perception.** Constraints from the user: no extra compute units;
MCoCoNav is included; baseline numbers must be checked against the official ones.

## 1. Evidence: where existing multi-robot methods fail

| Source (HM3D v0.2, 2 robots, val 1000 episodes) | Predicted segmentation SR / SPL | Ground-truth segmentation SR / SPL |
| :--- | :---: | :---: |
| Co-NavGPT (GPT-3.5), MCoCoNav Table 1 | 0.661 / 0.331 | 0.757 / 0.448 |
| MCoCoNav (GLM-4V-9B), MCoCoNav Table 1 | 0.716 / 0.387 | 0.872 / 0.464 |

- Perfect perception adds 10-16 SR points, three times the gap between the two methods (5.5 points).
- The Co-NavGPT paper attributes about 20% of failures to object-detection errors and 14% to exploration.
- MCoCoNav counts "detection traps" (robots drawn to false detections): 156 for 2 robots.

So the largest headroom is not in which frontier each robot takes, but in **acting on wrong detections**. That is
the one problem a team can solve better than a single robot: it has independent viewpoints.

Related work checked (2026-12-06). Single-robot "verify before stop" is crowded: FaT (Bayesian sequential test),
RTNav (first-token log-prob verification), AECNav and PredNav (multi-view verifier), ZONDA (view buffer +
VLM cross-check). In the multi-robot setting, DM3-Nav averages a second detection score and uses log-odds map decay
(passive), and GoalVLM shares a Bayesian value map (perception only, no closed-loop navigation). **No method we found
decides, as part of team allocation, which robot should verify which hypothesis from which viewpoint, against the value
of exploring instead.** That is the claimed novelty; a full related-work pass is step 0 below.

Step 0 result (2026-12-06; DM3-Nav, HM3D-M3, GoalVLM, AECNav, FaT read in full):

| Component | Closest prior work | Status |
| :--- | :--- | :--- |
| (a) team-shared hypothesis posterior, rejection shared by the team | AECNav: per-cluster log-odds with negative evidence, single robot. FaT: rejected hypotheses quarantined, single robot. DM3-Nav: cell-level log-odds map merged across robots. HM3D-M3: a declared goal is removed for every robot (no rejection sharing). | not done |
| (b) VLM yes/no answers read as token log-probabilities, calibrated | RTNav uses first-token log-probs for single-robot candidate checks; none of the five calibrates them | not done in multi-robot |
| (c) explore-or-verify team allocation with verification viewpoints | HiGA (in HM3D-M3) re-solves a Hungarian goal assignment on events, without verification tasks. AECNav: information gain per travel cost, single-robot frontier choice. | not done |
| (d) stop at a viewpoint when the posterior passes a calibrated threshold | AECNav, FaT, DM3-Nav, LaViRA-M3 use hand-set thresholds | partly done |

The claim is the combination, with (a) and (c) as the clearest gaps. Supporting evidence from HM3D-M3: 41.8% of
LaViRA-M3's misses were declared more than 1 m from a valid viewpoint.

Bars a reviewer will hold us to (HM3D v0.2 val, success at 0.2 m, predicted semantics):
- Multi-robot (2 robots): DM3-Nav 74.6 / 38.2 is the strongest published, with MCoCoNav 71.6 / 38.7 and
  Co-NavGPT 66.1 / 33.1 (DM3-Nav's table). DM3-Nav is cited with its detector difference noted; its code is public
  (Multi-Agent-Robotics-and-Autonomy-Lab/DM3_Nav) if compute allows a re-run.
- Single robot: AECNav 84.7 / 45.3 and FaT 79.1 / 40.1 use newer detectors and are higher than any 2-robot result.
  CoVer-Nav at K=1 will be reported, and the perception-matched comparison argued.

## 2. The method (**CoVer-Nav**: Cooperative Verification for Multi-Robot Object Navigation; name agreed 2026-12-06)

One decision-theoretic team loop on the shared map; the VLM is a calibrated sensor, not a free-text dispatcher.

1. **Target hypotheses with a team posterior.** Every detection becomes (or updates) a hypothesis h on the shared map
   with log-odds p(h). Evidence: detector score, VLM verification, multi-view consistency, and **negative evidence**
   (h in view without a detection). A hypothesis rejected by one robot is rejected for the whole team, so no robot falls
   into a trap another robot has already seen through.
2. **Calibrated VLM likelihoods.** The VLM answers closed questions (is the target in this crop: yes/no; is this
   frontier likely to lead to the target), read from its token log-probabilities, with the legal-answer decoding we
   already use for the single-robot skill contract (`legality.py`). No JSON parsing, so no failed or truncated replies
   (the failure we fixed in Co-NavGPT), and the scores are probabilities that can be calibrated on train.
3. **Explore-or-verify team allocation.** Tasks: explore frontier f (value: VLM prior of the target beyond f, times new
   area, per travel time), verify h from viewpoint v (value: expected information gain on h per travel time, v chosen
   for a new angle or a closer view), go to a confirmed h. Robots are matched to tasks by maximising total expected
   value (Hungarian assignment), re-solved on events (new hypothesis, posterior change, frontier exhausted, robot stuck).
   The finder can keep exploring while the best-placed teammate verifies.
4. **Stop rule.** A robot stops only at a viewpoint of h with p(h) above a threshold calibrated on the train split.

Ablations (each isolates one claim):
- A1, no team verification: each robot verifies its own hypotheses (as the single-robot verifiers do).
- A2, no shared negative evidence.
- A3, free-text VLM scores in place of log-prob likelihoods.
- A4, Co-NavGPT's allocation with our posterior and stop rule.
- K = 1 / 2 / 3.

Fallback if the gate in section 4 fails: distil a team planner into Qwen3-VL-4B with LoRA from privileged (map-aware)
plans on train scenes, trained locally (no CU). Proposed only if CoVer-Nav's headroom is too small.

## 3. Baselines and agreement with the official numbers

Official HM3D v0.2 2-robot numbers (Co-NavGPT v3 Table I; MCoCoNav Table 1 has identical rows):

| Method | Official SR / SPL | Our run | Check |
| :--- | :---: | :--- | :--- |
| Greedy | 0.611 / 0.328 | cited; local run if WSL Habitat works | - |
| Cost-Utility | 0.625 / 0.323 | cited; local run if WSL Habitat works | - |
| Random Sampling | 0.636 / 0.336 | **full val (~12 CU)** | pipeline check: no VLM, so it must agree within ±0.03 |
| Multi-SemExp | 0.612 / 0.327 | cited | - |
| Co-NavGPT | GPT-4o 0.666 / 0.368; GLM-4V re-run 0.598 / 0.316 | Qwen3-VL-4B, full val, running | expected inside 0.60-0.67 |
| MCoCoNav | GLM-4V-9B 0.716 / 0.387 | Qwen3-VL-4B, measured first | reported with the VLM difference |
| **CoVer-Nav (ours)** | - | full val | - |

- **Tolerance.** With n = 1000 the 95% interval of SR is about ±0.03, so "agrees" means within ±0.03 SR and SPL.
- **Success distance.** The two papers state different success distances (Co-NavGPT v3: 0.1 m; MCoCoNav: 0.2 m) but
  share the same baseline rows, and Co-NavGPT2's code uses 0.2 m. We log the stop distance, so every run reports both,
  and the Random check shows which distance the official rows correspond to.
- **Detector.** The detector stays the Co-NavGPT2 one for every method (MCoCoNav's paper used YOLOv10m + RedNet; noted).
- If a baseline falls outside the tolerance, we stop and find the cause before running more methods.

## 4. Order of work, compute and time (no extra CU; balance 129.9, ~100 after the Co-NavGPT run)

| Step | CU | Time | Gate |
| :--- | :---: | :---: | :--- |
| 0. Full related-work pass (DM3-Nav, HM3D-M3, GoalVLM, FaT, AECNav) to confirm the novelty | 0 | 0.5 day | if taken, revise before building |
| 1. Co-NavGPT (Qwen) full val finishes (running) | ~28 | tonight | its band check (section 3) |
| 2. Random full val: pipeline check | ~12 | ~5 h | within ±0.03 of 0.636 |
| 3. Train split: failure breakdown of Co-NavGPT (Qwen) + oracle-verification ceiling (~150 episodes) | ~6 | ~4 h | **go/no-go**: ceiling gain ≥ 5 SR points |
| 4. Build CoVer-Nav in `conav_hooks.py` (local, starts after step 0) | 0 | ~1-2 days | - |
| 5. Develop and calibrate on train (3-4 iterations) | ~12 | ~1-2 days | freeze and register before val |
| 6. CoVer-Nav full val | ~40 | ~18 h | - |
| 7. MCoCoNav (Qwen): cost on 5 val_mini episodes, then full val if it fits, else a fixed subset | ~1 + rest | - | MCoCoNav reports ~883 s per episode, about 4x Co-NavGPT |

Total ≈ 98 CU before MCoCoNav's main run. Because every run logs per-episode results, a MCoCoNav subset (for example
10 episodes per scene, 360) is compared with CoVer-Nav and Co-NavGPT on exactly the same episodes at no extra cost.
Zero-CU capacity: local WSL (12 threads, RTX 3060 8 GB, about 2 parallel processes) once the single-robot MuJoCo runs
end in about 3 days, if habitat-sim renders there (to be tested). Ablations run there or in MuJoCo.

MuJoCo multi-robot (local, 0 CU) stays the legged-robot complement: CoVer-Nav is added to Table 2.

## 5. Decisions (2026-12-06)

1. Method direction (approved): CoVer-Nav (cooperative verification + explore-or-verify allocation), with the gate in step 3.
2. Name: CoVer-Nav (agreed).
3. MCoCoNav on full val only if its measured cost fits; otherwise the matched subset.
