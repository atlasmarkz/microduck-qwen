# Research question and gate 1: weak, wrong detections in team search

Status: **on hold, not run** (2026-12-23): theory goes first, see `THEORY-TEAM-DECISION.md`, which replaces the 8-hour run with a
detector-only probe. Written 2026-12-23, before any data of this gate exists. The rules in section 3 are not moved afterwards; a failed
rule is reported as failed. Train split only; no val episode is touched.

## 1. The question

**When the detector both misses the goal and mistakes other objects for it, how should a robot team decide what to go and
look at, where to keep searching, and when to stop, so that misses and wrong stops both go down?**

One-sentence claim to be tested: *a hard confidence threshold makes a team fail twice (it throws weak true detections
away, and it commits the whole team to a single strong false one); accumulating evidence over views and robots, and
sending one robot to look while the others keep searching, fixes both at no extra compute.*

Final bar: beat every multi-robot row of README Table 3 on HM3D v0.2 val (strongest published: DM3-Nav 74.6 / 38.2) and
a Co-NavGPT whose threshold has been tuned as carefully as our method.

## 2. What is known, and what is assumed

Known (320 train episodes, Co-NavGPT with Qwen3-VL-4B, `habitat/results/pilot-dev320`; upstream code at 891ba09):
- 106 failures: 60 timeouts and 46 wrong stops. In 59 of the 60 timeouts no detection was ever accepted.
- The detector returns boxes from confidence 0.1; the agent drops goal-class boxes at or below 0.85 (plant 0.5).
- tv_monitor (prompt `tv_screen`) succeeds in 33% of episodes; the other classes in 70-80%.
- One accepted frame is enough to set `found_goal`, and nothing ever unsets it: the object cloud only grows.
- While any robot has `found_goal`, no robot gets a new frontier: a single false detection stops the team's search.
- CoVer-Nav v1's hook sat behind the 0.85 cut and its runs did not change it. v1 could reject candidates but never saw a
  weak one, which fits its result (wrong stops 20 -> 15, timeouts 9 -> 22 on val-100).

Assumed, not measured: in the timeouts, the goal was in view and left weak detections. This gate measures it.

## 3. Gate 1 (diagnostic; the agent is unchanged)

Run: Co-NavGPT, 2 robots, the 160 train episodes of pilot batch 2 (`--dev-scenes 40 --dev-skip 40`), `CONAV_WEAK=1`. Every step
of every robot logs its pose, the visible area of annotated goal objects within 5 m, and every goal-class box from
confidence 0.1 with its 3D position and label. Logging reads only.

Labels: a box is true if it lies on a goal object of the episode or within 1.5 m of a goal view point (`on_target`).
"In view" means at least 640 pixels (0.2% of the image) of a goal object within 5 m, in any frame.

- **Rule A, is there evidence to recover?** Share of timeouts with at least one true weak box. At least 40%: the question stands.
  Below 20%: it falls. If the goal was in view in at least 40% of timeouts the detector is replaced; otherwise the paper's question
  becomes exploration. Between 20% and 40%: decide with the user. Fewer than 25 timeouts: insufficient.
- **Rule B, is a tuned threshold enough?** Offline commit test: each policy commits to the first candidate that passes; an episode counts
  when that candidate is true. Compared out of fold by scene (5 folds), the bar tuned per class on one common grid and `w` shared by all classes:
  - tuned threshold: commit when one box has confidence above t;
  - evidence: commit when `S = m1 + w * (m2 + m3 + ...)` passes the same kind of bar, `m = -log(1 - conf)` being the best box of each
    (robot, viewpoint bin) on one candidate, largest first. `w` is the knob: **w = 0 is exactly the tuned threshold.**

  Evidence must be better by at least 3 points of episodes. Otherwise a tuned threshold is the honest answer and no fusion claim is made.

Limits: after the baseline stops, the log ends, so Rule B sees only what the baseline's path showed. It can end the idea,
not prove it; the proof is a closed-loop run.

## 4. The method, if the gate passes (each part has a switch that returns the baseline)

1. **Accumulate**: a team-shared list of 3D candidates with score S above, plus negative evidence for close, clear views without a box.
2. **Look, do not freeze**: a candidate between the two bars is a place to inspect. The robot that is cheapest to send goes; the
   others keep getting frontiers. Rejected candidates are removed for the whole team.
3. **Commit by the deadline**: when the steps left are just enough to reach the best candidate, go there. Today those episodes
   are certain failures.
4. **Budget**: segmentation runs on every box of all six classes although only the goal class is used. Restricting it pays for the
   extra candidates. Detector, segmentation and VLM time are reported for every row.

Main comparison rows: Co-NavGPT; + tuned threshold; + each part; full method.
