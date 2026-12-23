# When is the team decision rule better than a baseline? Theory first, then the smallest experiment

Written 2026-12-23. Numbers: `python3 experiments/habitat/theory_numbers.py` (committed records of 320 train episodes) and
`theory_sim.py` (synthetic). Proved statements hold under the listed assumptions only.

## Correction (2026-12-24): some pilot labels were wrong

The pilot chose the axes of the annotated boxes per episode from the data. In 53 of 320 episodes it did not choose the scene's own axes
(34 scenes got different axes in different episodes, which is impossible), so their object labels cannot be trusted. Without them:
- both preregistered verdicts of the pilot stand (combined AUROC 0.773 instead of 0.738, still between 0.70 and 0.80; Rule 2 still fails);
- the best VLM signal is 0.71 instead of 0.66, and views of false objects correlate at 0.73 instead of 0.57;
- **the gain of a stop check is no longer established** (point 1 below).

`conav_hooks._semantic_start` is fixed and `PILOT-SIGNALS.md` carries a correction. The detector probe never used that code.

## Setup

A base explorer (Co-NavGPT, DM3-Nav, ...) searches for T = 500 steps. Candidates appear; candidate i is the goal with probability
`p_i` given everything the team saw. `V(t)` is the base's chance of still succeeding when nothing is committed at step t.

- **A1** `p_i` is calibrated. **A2** After refusing a false candidate the search is worth `V(t)`, as in episodes with no commitment
  yet. **A3** A wrongly refused goal leaves `w V(t)`, `0 <= w <= 1`.

## Proposition 1: the bar must fall over time

Accepting is worth `p`; refusing is worth `p w V + (1 - p) V`. Accepting is better exactly when

    p >= b(t) = V(t) / (1 + (1 - w) V(t)).

`b` increases with `V`, and `V` falls as steps run out, so the best bar falls. A constant bar is optimal only if `V` is constant.
Measured `V`: 0.67 at step 0, 0.58 at 100, 0.34 at 200, 0.16 at 300, 0.05 at 400. The bar (w = 0) falls from 0.40 to 0.04.
At the deadline any remembered candidate is worth trying: the alternative succeeds in 1.6% of cases.

## Proposition 2: improvement over any base explorer

Let `Q(s, a)` be the base's value after action a (accept, refuse, go back to a remembered candidate), and let the new rule take the
action with the largest `Q`. Then its success rate is at least the base's. If the values used are wrong by at most `e`, the loss is
at most `2 e E[K]`, with K the number of candidate decisions.

*Proof.* The performance difference identity gives `SR(new) - SR(base) = E_new[ sum_k Q(s_k, new) - Q(s_k, base) ]`. Every term is
non-negative when `Q` is exact. With estimates, the chosen action has the larger estimate, so its true value is at most `2e` lower.

So the rule can be mounted on any explorer, the strongest included, without losing success beyond the calibration error. It says
nothing about the size of the gain, and nothing about beating an explorer it is not mounted on.

## Proposition 3: repeated views saturate

If one view separates true from false with distance `d` (equal-variance Gaussians) and views of an object correlate by `rho`, then n
views give `d_n^2 = n d^2 / (1 + (n - 1) rho)`, which never exceeds `d^2 / rho`. Measured on the clean episodes: the best VLM signal has
AUROC 0.71 (taken here as the quality of one view) and its rank correlation across views is 0.50 (true) and 0.73 (false), so the limit is
about **0.74-0.78**; this is an estimate that inherits the Gaussian model. More looks with the same models cannot fix this; a signal with independent errors
adds its own `d^2`.

## Proposition 4: why a team

Inspecting costs time. If the whole team waits d steps it pays `V(t) - V(t + d)`. If one robot goes and the others search, waiting is
still one of their options, so the price is at most that and lower whenever their search finds anything. Co-NavGPT pays the full
price: while one robot has a candidate, nobody gets a new frontier.

## What the numbers say

1. **The rule alone is not shown to help.** Refusing weak stops gains +0.3 points (95% -2.2 to +2.6) if a refused goal is lost and +2.1
   (0.0 to +4.4) if it can be found again; with the check refitted on clean labels (raw records, not in the script), -0.6 and 0.0. (With the wrong labels included it looked
   like +1.8 and +2.4.) In the synthetic check (made-up arrival rates, `p` calibrated by construction) the full rule
   gains 0 to 2.6 points over the best fixed threshold in the 19 settings tried, more when the signal is better.
2. **Discrimination is the large lever.** In the same check, raising AUROC from 0.66 to 0.90 gains 5 to 21 points for the best fixed threshold.
3. **Checking stops cannot win alone.** From 65.8 (our Co-NavGPT, val) to 74.6 (DM3-Nav) takes 8.8 points. The measured check gives
   0 to 2. Under a Gaussian model a check of AUROC 0.90 gives 2.8 and one of 0.95 gives 4.9, leaving 39% and 26% of the timeouts to be
   saved as well. (At an AUROC of 0.74 to 0.80 it gives 0.2 to 0.7, in line with the clean records.)

**Consequence.** The paper cannot rest on "accumulate evidence" (Proposition 3) or on the stop rule alone (points 1 and 3). The method
has to (a) see goals that are missed today, with a detector or prompt whose errors differ from the current one, and (b) spend that
signal through the falling bar and the one-robot inspection, which make weak evidence safe to use. This replaces Rule B's fusion
claim in `PLAN-WEAK-EVIDENCE.md` as the main idea.

## Closest work found (not a full search)

BAT-Nav (2605.16932, first version titled MORN, one robot): commits by a sequential test with a fixed bar, and gives a goal up when the remaining budget makes
finding it unlikely. Frontier-as-Token (2611.40343, one robot): commits when summed evidence passes a bar that does not depend on
the budget. RATE-Nav (2506.02354, one robot): ends the search of a region, not the acceptance of a goal. AnyGoal (2606.13878, two
robots, GOAT-Bench): no budget-dependent bar and no inspect-while-searching split stated. In none of the four did we find a commit bar set
by the value of searching on, or a guarantee like Proposition 2. AnyGoal and RATE-Nav were read partly through summaries.

AnyGoal also reports the trade-off this method targets: 80.2% of failures are false stops with its high-recall detector (SAM3), while
42.3% are exhausted budgets with YOLO-World. A better detector alone moves failures from one kind to the other.

## The one number theory cannot give

How often a goal in plain view is missed, and by which detector. It needs no navigation and no VLM: place the camera at goal view
points of train scenes (1-5 m), render, and run the detector. The same number of views without the goal gives the false rate. Small model first (YOLO-World-S) to compare
prompts (the current ones against plain ones, `tv` for `tv_screen`), then one pass of L, the detector in use, on the same images: S cannot
stand in for the miss rate of L. Output: miss rate and false rate per class and distance.

Script: `habitat/detector_probe.py` (Kaggle mode `detprobe`), verdict: `habitat/analyze_detector.py`. Fixed before any data: classes are weighted
by their timeouts in the pilot (tv 23, chair 14, toilet 12, plant 5, sofa 3, bed 3); cuts are fitted out of fold by scene; S picks one of four
prompt sets at 1% false alarms; no verdict when a class with 10 or more timeouts has under 50 views or 10 objects.

- **Go** if some prompt or detector at equal false rate removes at least 40% of the misses on the classes that time out.
  40% is about what a stop check of AUROC 0.90 would still need from the timeouts to reach 74.6.
- **Stop** if it does not: the timeouts are then not a prompt or detector-size problem, and the goal has to be found by exploring.
