# Pilot: which signals tell a true goal from a false one? (preregistered diagnostic)

Status: designed 2026-12-09; both batches (160 + 160 episodes, amendment 1 in section 8) run and analysed 2026-12-15.
**Correction (2026-12-24).** The axes of the annotated boxes were chosen per episode from the data and came out wrong in 53 of the 320
episodes (`pilot.semantic_axes` other than `identity`), so object labels there are unreliable. The numbers below are left as reported.
Without those episodes the combined AUROC is 0.773 (0.697-0.846), the best VLM signal 0.708; both verdicts stay the same. The hook is fixed.

**Result: Rule 1 falls in the "decide with the user" band (AUROC 0.738); Rule 2 fails.** See section 9. The
decision rules in section 5 are fixed before any pilot data is seen; a run that fails one is reported as failing it,
and the rules are not moved afterwards.

## 1. Why a diagnostic, not a method test

Every version of CoVer-Nav so far rests on one unknown: in this setting (HM3D v0.2, Co-NavGPT2's YOLO-World
detector, Qwen3-VL-4B), which signals separate a true goal candidate from a false one, and how their errors depend on
each other.
- v1 (team posterior + yes/no VLM check) lost on val-100: SR 63.0 vs Co-NavGPT 71.0. Its VLM check did not
  discriminate: 76% of VLM-confirmed hypotheses were true against a 75% base rate.
- v2 (plug-in stop-time verification, contrastive VLM, team veto) scored 6/10 in a novelty check (Antigravity,
  2026-12-09): its components exist in CLOSER (arXiv 2610.28476), Frontier-as-Token (2611.40343), CoRelNav
  (2609.27720).
- v3 (two robots as independent annotators, label-free calibration) scored 5.5/10 in review (Antigravity,
  2026-12-09; trace in `.aris/traces/idea-review/`): with the same models on both robots the annotator model is not
  identifiable, one robot with three distinct views could do the same, and calibration cannot create
  discrimination a signal lacks.

The next idea should be built on measured signals, not on an assumed one. This pilot measures them. Co-NavGPT runs
unchanged; nothing here is a method.

## 2. Data: train split only

No val episode is touched. Episodes come from the train-derived `dev` split (`make_dev_split.py`): the first 40 train
scenes with semantic annotations (`hm3d_download.py --train-subset 40`), 4 episodes per scene, seed 0:
**160 episodes** (about 32 wrong stops expected at Co-NavGPT's val rate of 20%).

Co-NavGPT (Qwen3-VL-4B, 2 robots, P=2) runs unchanged. The logging reads and returns nothing to the agent, so its
behaviour is identical with logging on or off.

## 3. Labels and instances

- **Instance**: every goal-class detection is matched to the nearest annotated object of the scene's semantic scene
  graph (habitat `semantic_scene.objects`, object centre and bounding box, same floor) by the detection's world
  centroid; the matched object id is the instance. Detections more than 1.0 m from any annotated object form their
  own instances (complete-linkage clustering, 1.0 m).
- **Label**: true if the matched object's category is the episode's goal category (HM3D ObjectNav category mapping);
  false otherwise. The view-point label used so far (`on_target`, within 1.5 m of a goal view point) is logged too and
  compared, not used.
- Build-time check before the run: the semantic scene loads in Co-NavGPT2's environment for the dev split. If it does
  not, the pilot falls back to `goal_idx` (nearest goal view point's object) plus complete-linkage clustering, and
  says so in its report.

## 4. What is logged and scored

### 4.1 Per goal-class detection (extends `conav_hooks._log_detection`, `CONAV_DET=1`)
Already logged: episode, robot, step, detector confidence, box, median depth, mask pixels, `on_target`.
Added: world centroid of the detection's points; robot world position and heading; matched instance id, its category
and the label; point-cloud extent (3D box size) and height above the floor.

Crops: at most one per (robot, instance, viewpoint bin), a bin being the robot's bearing to the instance in 30°
sectors × distance in 1 m rings. Two crops per kept view: tight (box + 20%) and context (box + 100%).

### 4.2 Per episode
For each robot: the step it first set `found_goal`, the instance it was heading to at the end, and whether the
episode ended with that robot's stop. This identifies the **stop-triggering candidate** of every episode.

### 4.3 VLM scoring (same Kaggle job, after the run, same Qwen server, `/v1/score`)
For every kept crop:
- yes/no: "Is there a {goal} in the centre of this image? Answer Yes or No." → p_yes;
- contrastive multiple choice: target, two confusers, "none of these". Scored in **two balanced orders** (target at
  A and at C, confusers and "none" rotated) and averaged, so position bias cancels; → p(target), and
  margin = p(target) − max(p(confuser 1), p(confuser 2), p(none)).
Confusers, fixed now: chair → sofa, stool; sofa → bed, armchair; bed → sofa, table; plant → lamp, picture;
toilet → sink, bathtub; tv_monitor → picture, window.

### 4.4 Signals per instance (computed offline)
Detector: max and mean confidence, number of detections, number of distinct viewpoint bins. VLM: max and mean p_yes,
p(target), margin, each on tight and context crops. Geometry: extent and height against the category's typical
range (from the train annotations of the 40 scenes, excluding the instance's own scene).

## 5. Analyses and decision rules

All uncertainty by **scene-level** bootstrap (1000 resamples over the 40 scenes). Any model fitted to labels is
evaluated **out of fold by scene** (5 folds of 8 scenes). Minimum sample: 60 true and 60 false instances overall,
and 20 stop-triggering false candidates; below that, the verdict is "insufficient".

### D1. Discrimination (primary)
Instance-level AUROC of each signal, and of a logistic combination of all signals (out of fold). Reported overall
and per category.
**Rule 1**: the out-of-fold combined AUROC ≥ 0.80 → stop-time verification is worth building in this setting. Below
0.70 → the signals available here cannot carry a verification method; the next idea must change the perception
(a different detector or verifier family) or leave verification. In between → decide with the user.

### D2. Error dependence
Within-label Spearman ρ of the best signal (by D1) between pairs of views of the same instance: (a) detector vs VLM
on the same view; (b) one robot, consecutive frames; (c) one robot, distinct viewpoint bins; (d) different robots.
Reported for true and false instances separately.
**Rule 2**: a claim that the second robot adds verification information is allowed only if ρ(d) is below ρ(c) by at
least 0.2 in both labels (scene-bootstrap 95% interval of the difference excluding 0). Otherwise no
multi-robot-verification claim is made from this setting.

### D3. Anatomy of stops (descriptive)
For every stop-triggering candidate (about 160, of which about 32 false): its label, category, signal values, distance
of the stop from the goal, whether the other robot had seen it. Operating curve of the out-of-fold combined score
over stop-triggering candidates: share of wrong-stop candidates caught vs share of successful-stop candidates lost.
Descriptive only (too few wrong stops for a hard bar); its interval is reported.

### D4. Overlap (descriptive)
Share of instances seen by both robots, for all instances and for stop-triggering candidates separately, and how
long before the stop the second robot saw it.

### D5. Label check (descriptive)
Agreement between the semantic-instance label and the `on_target` view-point label; disagreements are listed.

## 6. Cost and time

| Item | Estimate |
|---|---|
| Code: dev split in `cloud_job.py`, logger fields and semantic matching, crop binning, scorer, analysis | ~0.5–1 day, local |
| Kaggle: setup ~10 min, 40-scene train download ~40–60 min, 160 episodes at ~3.6 min with P=2 ~5 h, scoring ~3k–6k crops × 3 prompts ~40 min | one session, ~7 h of the 45 h weekly quota |
| Analysis | local, minutes |

If one session is too short, the run is split into two sessions of 20 scenes with `CONAV_SKIP_DONE`, as for val.

## 7. What this pilot does not decide

It does not test any method and produces no main-table number. Its output is the measured signal matrix (D1, D2) and
the anatomy of the stops (D3, D4) that the next method idea must start from; that idea goes through novelty check and
review again before it is built.

## 8. Amendment 1 (2026-12-15): a second batch of 40 train scenes

**Why.** Section 5 sets a minimum sample, and below it the verdict is "insufficient". This file had no rule for
extending the sample. An interim count on the first 36 of the 160 episodes (pilot-dev160) found 28 true instances,
12 false instances and 4 stop-triggering false candidates. Projected to 160 episodes that gives about 53 false
instances and 18 stop-triggering false candidates, both below the minimum (60 and 20).

**What was seen before this amendment.** Only these counts, and the share of detections matched to an instance.
No signal value, score, AUROC or correlation had been computed or looked at. The run's own SR (0.75 on 160
episodes) was in the job log.

**Change.**
- Batch 2: the next 40 train scenes in archive order that have semantic annotations and ObjectNav episodes
  (`--dev-skip 40`). The split fails if it repeats a batch-1 scene (`--dev-exclude
  experiments/habitat/subsets/pilot-dev-scenes-1.txt`). 4 episodes per scene, seed 0: 160 more episodes, still
  train only, no val episode touched.
- Same agent, detector, logger, crop binning, scorer and prompts as batch 1.
- The analysis pools both batches. Batch 1 is not analysed on its own before batch 2 is done.
  - Totals: 320 episodes from 80 scenes.
  - Bootstrap: over the 80 scenes.
  - Out-of-fold evaluation: 5 folds of 16 scenes.
  - Geometry typical ranges: from the annotations of the 80 scenes, still excluding the instance's own scene.
  - Batch 1 alone may be reported as a secondary, descriptive line.
- Unchanged: the minimum sample, Rules 1 and 2 with their thresholds, and every signal definition.
- This is the only extension. If the pooled 320 episodes are still below the minimum, the verdict is
  "insufficient", and no further batch is added under this preregistration.

## 9. Results (2026-12-15)

Full report: [habitat/results/pilot-signals-report.md](habitat/results/pilot-signals-report.md), written by
`habitat/analyze_signals.py` on the pooled batches. 320 episodes, 80 scenes, 3531 detections, 0 run errors. The sample is above the
minimum: 361 instances (227 true, 134 false), 261 stops, 46 of them in failed episodes, 37 of those labelled false.

**Preregistered verdicts**
- **Rule 1: between the thresholds.** Out-of-fold combined AUROC 0.738 (95% CI 0.669-0.805): neither "build" (0.80) nor
  "stop" (below 0.70).
- **Rule 2: fails.** rho(c) - rho(d) is 0.018 (CI -0.315 to 0.392) for true and -0.113 (CI -0.433 to 0.264) for false
  instances, so no multi-robot verification claim is made. Only 27 and 23 cross-robot pairs exist: this is a lack of
  evidence for the claim, not evidence that a second robot adds nothing.

**Descriptive**
- The best single signal is geometry (size, 0.724). The best VLM signal is the plain yes/no probability (0.660); the
  contrastive margin (0.622-0.642) is no better.
- D3: rejecting the 10% of stops with the lowest score catches 46% of the 46 wrong stops and loses 2% of the good ones;
  rejecting 20% catches 57% and loses 12%.
- D4: 14% of instances and 15% of stop candidates were seen by both robots.
- D5: the two labels agree on 70% of the semantically matched instances.

**Exploratory (chosen after seeing the results; not part of any verdict)**
- The label decides the side of the thresholds: 122 of 361 instances have conflicting labels, and the combined AUROC is
  0.680 (0.611-0.746) with the view-point label and 0.809 (0.713-0.888) on the instances where both labels agree (easier
  cases, so probably too high). The disputed labels were not checked by eye.
- SR on these episodes is 66.9%: 106 failures, 60 of them timeouts and 46 wrong stops. Catching wrong stops at the 10% point
  would add at most about 5 SR points, and only if every caught episode then succeeded.
- In 59 of the 60 timeouts neither robot had a single accepted detection of the goal class. Co-NavGPT2 accepts a detection
  only above confidence 0.85 (0.5 for plants). tv_monitor times out in 23 of 48 episodes, the other classes in 37 of 272.
  Weaker detections and trajectories were not logged, so whether the goal had been in view is unknown.

**Consequence.** Stop-time verification is not carried forward as the paper's main claim. The next method is not decided.
