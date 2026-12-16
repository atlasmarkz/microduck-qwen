# Plan v2: our multi-robot method and the experiments that test it (approved by the user 2026-12-06)

Goal: a paper claiming that **our multi-robot method beats existing multi-robot methods on HM3D v0.2 multi-robot
ObjectNav, with the same small open VLM and the same perception.** Constraints from the user: no extra compute units;
MCoCoNav is included; baseline numbers must be checked against the official ones.

> **Update 2026-12-16: the method in section 2 is under redesign; sections 1-5 below are the plan as of 2026-12-08.**
> - CoVer-Nav v1 did not beat Co-NavGPT on the 100-episode val subset (both on Kaggle, Qwen3-VL-4B): SR 63.0 / SPL 28.5 against
>   71.0 / 33.0, exact McNemar p = 0.17. It had fewer wrong stops (15 against 20) but more timeouts (22 against 9).
> - The signal pilot on train scenes does not support verification by a second robot as a claim, and leaves stop-time
>   verification undecided ([PILOT-SIGNALS.md](PILOT-SIGNALS.md) section 9).
> - MCoCoNav (step 7b) is done on the 100-episode subset instead of 360 episodes: SR 65.0 / SPL 33.5, against 71.0 / 33.0 for
>   Co-NavGPT on the same episodes (p = 0.41). 34 of its episodes ran on Kaggle and 66 on Colab, so the same-platform rule of
>   section 4 holds for the first 34 only. No full val is planned at 20 min per episode.
> - Records: [habitat/results](habitat/results/README.md).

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

Decision (user, 2026-12-06): the non-VLM baselines are **cited** from the papers, marked †; only the VLM methods
are re-run with our VLM and detector. Those four come from the Co-NavGPT paper, whose code and detector our pipeline
uses, so they share our evaluation setup and need no re-run. The main claim ("better with the same VLM and the same
perception") rests on the re-run rows.

| Method | Official SR / SPL | Our run | Check |
| :--- | :---: | :--- | :--- |
| Greedy † | 0.611 / 0.328 | cited | - |
| Cost-Utility † | 0.625 / 0.323 | cited | - |
| Random Sampling † | 0.636 / 0.336 | cited (Kaggle full val optional, only if quota is left over) | - |
| Multi-SemExp † | 0.612 / 0.327 | cited | - |
| Co-NavGPT | GPT-4o 0.666 / 0.368; GLM-4V re-run 0.598 / 0.316 | **re-run**, Qwen3-VL-4B, full val (Colab, 1000/1000, 36 scenes): **0.658 ±0.029 / 0.313** [0.295, 0.333] at 0.2 m; 0.411 / 0.190 at 0.1 m | **passes**: SR inside 0.60-0.67, SPL as the GLM-4V re-run (0.316), below GPT-4o (0.368) |
| MCoCoNav | GLM-4V-9B 0.716 / 0.387 | **re-run**, Qwen3-VL-4B (Kaggle; matched subset first, then full val) | reported with the VLM and detector differences |
| DM3-Nav † | 0.746 / 0.382 | cited, with its detector difference noted | - |
| **CoVer-Nav (ours)** | - | full val (Colab) | - |

- **MCoCoNav's own success measure differs** (read in its code, 2026-12-07; to be confirmed on runs). Its log counts an
  episode by the first robot (by index) that has the goal class in its predicted map: a success if that robot's
  ground-truth-semantics map has it too (`agent.Find_Goal and agent_GT.Find_Goal`), else a failure, without STOP within 0.2 m of a goal view point, and its SPL uses the
  straight-line distance between start and end (`get_spl`). Its 0.716 / 0.387 may therefore not be habitat's SUCCESS /
  SPL that the other rows use. Our MCoCoNav runs record both (`metrics` = habitat, `mcoconav_internal` = its own).
- **MCoCoNav smoke test on Kaggle (2026-12-07, commit 84bf9aa, scene q3zU7Yy5E5s, 5 episodes): runs end to end.**
  Fixes needed on the way, all outside its decision logic: the `img/` folder it writes its legend to, and
  `SIMULATOR.AGENTS` listing exactly NUM_AGENTS agents (its 2-robot task file kept the 3-agent default). Habitat success
  2/5 (bed, toilet; 64 and 69 steps); 3 episodes ran to 500 steps. MCoCoNav's internal success 1/5: on the bed episode
  both robots' predicted maps had the bed but neither ground-truth-semantics map did, so its own log counts a failure
  where habitat counts a success (the hook reproduces its log: internal SR 0/4 after 4 episodes). **Cost: 32 min per
  episode on average** (7 min for the quick successes, 47-51 min at 500 steps); 476 Qwen calls, of which 138 free-text
  captions (425 tokens, 31 s each) make up 4290 of the 4640 s of VLM time; the rest of an episode is per-step
  perception (RedNet, Mask R-CNN, YOLOv10 for two robots). At this rate the full val is ~530 GPU hours and a 360-episode
  subset ~190 h for one process: the subset size has to be decided again (Co-NavGPT took 5.6 min per episode).
- **MCoCoNav 100-episode subset, first Kaggle try (2026-12-08, mcoco100a-1 on w1): no episode ran.** main.py died at
  start-up on a 10 s read timeout fetching the YOLOv10m weights from the Hugging Face CDN, after the 11 min setup; Kaggle
  showed the version as COMPLETE. The b half was never pushed. Fix: mcoco_setup.sh fetches YOLOv10m and the Mask R-CNN
  weights with retries, main.py runs with HF_HUB_OFFLINE=1, and a run with no finished episode now exits non-zero.
  At ~32 min per episode with the Qwen calls serialised, one session (deadline 11.3 h, P=1) finishes about 20 episodes,
  so each half takes about 3 sessions: the next ones resume with CONAV_SKIP_DONE (a committed list of the done keys).
- **MCoCoNav run settings** are its own (its task config: sliding off, depth 0.5-5 m; Co-NavGPT2's: sliding on,
  depth 0-5 m), its perception (RedNet + Mask R-CNN + YOLOv10m), and Qwen3-VL-4B in place of GLM-4V-9B through its
  answer-probability protocol (first-token probabilities; greedy decoding where its server sampled at T = 0.8).
- **Tolerance.** With n = 1000 the 95% interval of SR is about ±0.03, so "agrees" means within ±0.03 SR and SPL.
- **Success distance.** The two papers state different success distances (Co-NavGPT v3: 0.1 m; MCoCoNav: 0.2 m) but
  share the same baseline rows, and Co-NavGPT2's code uses 0.2 m. We log the stop distance, so every run reports both.
  The Co-NavGPT (Qwen) re-run settles it: 0.658 at 0.2 m against 0.411 at 0.1 m (1000/1000), so the official rows
  are at 0.2 m.
- **Detector.** The detector stays the Co-NavGPT2 one for every method (MCoCoNav's paper used YOLOv10m + RedNet; noted).
- If a baseline falls outside the tolerance, we stop and find the cause before running more methods.

## 4. Order of work, compute and time (no extra CU)

Platforms (split agreed 2026-12-06). Colab CU are measured: the Co-NavGPT (Qwen) K=2 full val takes ~18.3 h on the
high-RAM T4 (P=5, 2.17 CU/h), so ~40 CU, not the ~28 first estimated; balance 112.4 CU on 2026-12-06 at 495/1000.

| Platform | Capacity | Runs |
| :--- | :--- | :--- |
| Local (Windows / WSL2, RTX 3060) | free | multi-robot MuJoCo 3×3 incl. CoVer-Nav; offline calibration fits. Single-robot held-out: run 1 only (user, 2026-12-06: single-robot results are not in the paper; runs 2-3 cancelled) |
| Colab, high-RAM T4 | 112 CU | step 1; step 3 (gate) + CoVer-Nav smoke test; step 6 (CoVer-Nav full val). ~40 CU left after that |
| Kaggle, T4 ×2, 4 vCPU, ≤12 h per session | 45 h/week (Colab Pro linked) | step 7 (MCoCoNav: matched subset first, extended to full val over the following weeks) with a Co-NavGPT (Qwen) anchor on the same subset; K=1/3. Random only with leftover quota |
| Modal, T4 only | $30/month (~$1.2/h for T4 + 8 cores + 32 GB) | step 5 (CoVer-Nav dev iterations on train) and ablations A1-A4 on a fixed 200-episode matched val subset; only if EGL renders there |
| Azure | reserve | unused unless a deadline needs it |

Rules for the cloud platforms: the main comparison (Co-NavGPT vs CoVer-Nav full val) stays on Colab; Kaggle and Modal
use the same pinned stack (habitat-sim / habitat-lab 0.2.2, Co-NavGPT2 commit, Qwen revision, `conav_patch.py`), a T4
GPU and Colab's agent package versions, and each platform is admitted only after (a) an EGL / habitat-sim probe and
(b) re-running episodes already done on Colab with identical outcomes; every record carries its platform. HM3D is
downloaded per session with the user's token (a platform secret the user sets) or kept in a private Modal volume; never
re-hosted. Kaggle runs are scene shards that finish within one session (~4 vCPU gives about half the Colab throughput,
2-3 processes); MCoCoNav's full val is ~140 Kaggle hours, so its matched subset comes first.

Cross-platform result (2026-12-06): Kaggle repeats itself exactly (4/4 episodes identical across two sessions) but
matches Colab on only 1/4; the episodes diverge before the first VLM call, so the difference is on the Habitat
side (detector / mapping; 4 vs 8 vCPU or cuDNN algorithm choice are the suspects), not in Qwen. Exact per-episode
agreement across platforms is therefore dropped as an admission test. Instead, **a method run on Kaggle is compared
only with runs on Kaggle**: Co-NavGPT (Qwen) is re-run on Kaggle on the same MCoCoNav subset as the anchor, so
MCoCoNav vs Co-NavGPT is same-platform, and its Colab full-val number links the subset to the full val. Whether
Colab repeats itself is checked once after the Colab val (the same 4 episodes, <1 CU).

| Step | Where | Cost | Time | Gate |
| :--- | :--- | :---: | :---: | :--- |
| 0. Full related-work pass (DM3-Nav, HM3D-M3, GoalVLM, FaT, AECNav) to confirm the novelty | local | 0 | done | if taken, revise before building |
| 1. Co-NavGPT (Qwen) full val finishes (running) | Colab | ~40 CU | ~23:00 GMT 12-06 | its band check (section 3) |
| 2. ~~Random full val~~: dropped (user, 2026-12-06); Random is cited, and step 1 is the pipeline check | - | 0 | - | - |
| 3. Train-derived dev split (120 episodes): failure breakdown of Co-NavGPT (Qwen) + oracle-verification ceiling | Colab | ~10 CU | ~5 h | **go/no-go**: ceiling gain ≥ 5 SR points |
| 4. Build CoVer-Nav in `conav_hooks.py` | local | 0 | done (bf87307) | - |
| 5. Develop and calibrate on train (3-4 iterations) | Modal (else Colab) | ~$11 | ~1-2 days | freeze and register before val |
| 6. CoVer-Nav full val | Colab | ~40 CU | ~18 h | - |
| 7a. Integrate MCoCoNav into the cloud pipeline (upstream cloned at runtime, never vendored: no licence; Qwen in place of GLM-4V) | local | 0 | ~1 day | runs on 5 val_mini episodes on Kaggle |
| 7b. MCoCoNav (Qwen) + Co-NavGPT (Qwen) anchor on the matched subset (10 per scene, 360), then MCoCoNav full val | Kaggle | quota | weeks | MCoCoNav reports ~883 s per episode, about 4x Co-NavGPT |
| A1-A4. Ablations on a fixed 200-episode matched val subset | Modal (else Kaggle) | ~$18 | ~1 day | - |

Because every run logs per-episode results, subsets are compared with CoVer-Nav and Co-NavGPT on exactly the same
episodes at no extra cost. Zero-cost capacity besides: local WSL (12 threads, RTX 3060 8 GB, about 2 parallel
processes) once the single-robot MuJoCo run 1 ends, if habitat-sim renders there (to be tested).

MuJoCo multi-robot (local, 0 CU) stays the legged-robot complement: CoVer-Nav is added to Table 2.

## 5. Decisions (2026-12-06)

1. Method direction (approved): CoVer-Nav (cooperative verification + explore-or-verify allocation), with the gate in step 3.
2. Name: CoVer-Nav (agreed).
3. MCoCoNav on full val only if its measured cost fits; otherwise the matched subset.
