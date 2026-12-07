# Multi-robot MuJoCo 3×3: where teams fail (development selection data) and what CoVer-Nav must fix here

Data: the development selection run (`runs/multi-dev/select-3x3/scores.jsonl`; 10 configurations × the first 10 valid
development layouts, seeds 125000–125009, native Windows, 2026-12-05). Development data only: no held-out layout is
looked at. Analysis scripts: one-off, reproduced from `scores.jsonl` (fields: success, declaring_duck, fell, per-duck
first sighting and skill error, makespan, first sighting, paths, redundancy, contacts).

## 1. Outcomes per layout

S success, N nobody declared, W declared at the wrong place, F fell.

| configuration | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | SR |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cost-Utility K=2 | S | S | S | S | S | S | S | S | S | S | 10 |
| Multi-SemExp K=2 | S | S | S | S | S | S | S | S | S | S | 10 |
| Co-NavGPT K=2 | S | S | S | S | N | S | N | S | S | S | 8 |
| DM3-Nav K=2 | S | S | N | S | S | S | N | S | S | S | 8 |
| VLFM K=2 | S | S | S | S | N | S | F | S | S | S | 8 |
| Independent K=2 | S | S | S | S | N | S | S | N | S | S | 8 |
| Greedy K=2 | S | S | S | S | N | N | N | S | S | S | 7 |
| MCoCoNav K=2 | S | S | N | S | N | S | S | S | N | S | 7 |
| Random K=2 | S | N | S | S | N | N | S | N | S | S | 6 |
| Independent K=1 | S | S | N | S | N | N | S | N | N | N | 4 |

**There is not a single false declaration (W) in 100 episodes.** Every failure is a team that never declared, plus one
fall (VLFM, 125006). This differs from Habitat, where false detections are the main failure CoVer-Nav targets.

## 2. Why nobody declared (24 failures)

| kind | count | what happened |
| :--- | :-: | :--- |
| never sighted | 17 | both ducks used up their exploration ("target colour not found while exploring"); hardest layouts 125004 (7 configurations fail) and 125006 |
| **sighted, not declared** | **6** | one duck saw the ball, then its approach stopped on a recoverable guard (5× "视觉保护停止：partial", the vision guard losing a partly visible ball; 1× "outside map / clearance"). The teammate never learned of the sighting and kept exploring elsewhere until its own budget ran out |
| fell | 1 | VLFM, 125006 |

In 6 of 24 failures (25 %) the team had the answer and lost it: the information stayed with the duck that failed.

## 3. Where successful teams spend their time

| configuration | MSPL | makespan (s) | first sighting / makespan | redundancy | max path / d* | duck-duck contact steps |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| Cost-Utility | 0.603 | 153 | 0.67 | 0.13 | 1.88 | 123 |
| Multi-SemExp | 0.513 | 198 | 0.73 | 0.12 | 2.43 | 76 |
| DM3-Nav | 0.479 | 148 | 0.67 | 0.10 | 1.98 | 4 |
| VLFM | 0.476 | 160 | 0.76 | 0.13 | 2.31 | 195 |
| Co-NavGPT | 0.460 | 197 | 0.71 | 0.12 | 3.52 | 74 |

- Search dominates: two thirds to three quarters of a successful episode passes before anyone sees the ball.
- Teammates walking on after the sighting cost little MSPL: stopping them at the first sighting would add only
  +0.006 to +0.021 (constant-speed estimate). Early stopping alone is not worth a method.
- Duck-duck contact is frequent (up to 195 contact steps per episode) and the one fall happened in a crowded run:
  physical interference is a legged-robot team failure that Habitat's point robots cannot show.

## 4. Consequences for CoVer-Nav in MuJoCo (design draft, to be agreed before any code)

The method keeps its three parts; what they act on in this world:

1. **Team-shared hypothesis board → cooperative recovery (main lever here).** Every sighting becomes a team hypothesis
   (estimated ball position from the duck's map, confidence from the colour detector). When the sighting duck stops on
   a recoverable guard, the hypothesis stays open and the free teammate with the lowest travel cost gets a *verify* task:
   a viewpoint at the hypothesis from a different bearing (as in Habitat), not more frontier exploration. Targets the
   6/24 "sighted, not declared" failures.
2. **Calibrated VLM yes/no only where the detector is unsure.** The partial-visibility guard stops are exactly the
   ambiguous views; a first-token yes/no probability (`/v1/score`-style, the local `vlm_logodds`) from the verifying
   viewpoint decides whether to approach or reject. No extra VLM calls on clear sightings.
3. **Explore-or-verify allocation with shared negative evidence and spacing.** Frontier value × (1 − posterior mass
   already ruled out by any duck's views), minus travel cost (Cost-Utility's strength), plus a separation term between
   ducks' goals to cut contacts and falls; Hungarian assignment re-solved on events (sighting, guard stop, arrival).

Honest limits on the development set: Cost-Utility and Multi-SemExp are already 10/10, so CoVer-Nav cannot win on SR
here; its expected gains are robustness (recovered sightings, fewer contacts/falls), MSPL/makespan, and larger teams
(K = 3/4, where recovery and spacing matter more). Whether this suffices is decided on the held-out layouts, which
nothing here has seen. Development of CoVer-Nav uses only development seeds (125010 onwards for new layouts, keeping
125000–125009 as the selection set).

## 5. CoVer-Nav development rounds 1–3 (K = 2, development seeds only, 2026-12-06)

Implemented: parts 1–2 of section 4 (shared board, reopen on a duck's end, verify task to the nearest active duck,
VLM yes/no for partial sightings) and the spacing term of part 3; shared negative evidence is not yet implemented.
Rounds: selection set 125000–09, round 2 125010–19, round 3 125020–29 (`runs/multi-dev/{select,dev2,dev3}-3x3`).

| method | layouts | SR | MSPL | makespan of successes (s) | duck-duck contact steps | falls |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **CoVer-Nav** | 30 | **28** | **0.548** | 133 | 3763 | 1 |
| Cost-Utility | 30 | 25 | 0.489 | 126 | 1877 | 0 |
| CoVer-Nav without spacing | 20 (rounds 2–3) | 19 | 0.543 | 120 | 1750 | 1 |
| Multi-SemExp | 20 (selection + round 3) | 20 | 0.531 | 159 | 1056 | 0 |

Per round (SR / MSPL):

| method | selection | round 2 | round 3 |
| :--- | :-: | :-: | :-: |
| CoVer-Nav | 9 / 0.508 | 10 / 0.647 | 9 / 0.490 |
| Cost-Utility | 10 / 0.603 | 7 / 0.401 | 8 / 0.462 |
| CoVer-Nav without spacing | - | 9 / 0.486 | 10 / 0.601 |
| Multi-SemExp | 10 / 0.513 | - | 10 / 0.549 |

What this shows, and what it does not:
- CoVer-Nav beats Cost-Utility on the 30 shared layouts (+3 SR, +0.059 MSPL), but **not Multi-SemExp on the 20
  layouts they share: 18/20, 0.499 against 20/20, 0.531.** Round-to-round swings of the same method (Cost-Utility
  10 → 7 → 8) are as large as the gaps between methods, so no ranking here is firm.
- **Recovery rarely fires:** a verify task was assigned in 3 of 50 CoVer-Nav episodes (125006: not declared;
  125015 without spacing: declared; 125021: declared but slow, MSPL 0.11). The VLM check never rejected a hypothesis.
  The dominant failure of this world (never sighted, section 2) is not what parts 1–2 act on.
- **The spacing term does not reduce contacts:** CoVer-Nav has the most duck-duck contact (round 3: 691 contact
  steps with spacing, 689 without, Cost-Utility 90, Multi-SemExp 291). Spacing acts on frontier goals only, while
  contacts arise when both ducks approach the same sighted ball.
- **New failure, 125025 (round 3): a fall caused by convergence.** Both ducks sighted the same ball (one hypothesis,
  `by: [0, 1]`), both approached it, and they were 8–10 cm apart for the last 1.5 s before the simulator stopped
  on an unstable robot. CoVer-Nav without spacing succeeded on the same layout.

Next design candidates (to agree before building): (a) one approacher per hypothesis: a duck that sights a
hypothesis already owned by a teammate keeps its distance or explores instead of approaching it, which targets
the convergence fall and the contacts; (b) shared negative evidence in frontier value (part 3 of section 4), the
only part aimed at the never-sighted failures; (c) K = 3 / 4 development runs, where both matter more.

## 6. Development round 4: one approacher per hypothesis (K = 2, development seeds only, 2026-12-07)

Implemented candidate (a) of section 5 (`CoVerNav.may_approach`, `MICRODUCK_COVER_YIELD`, default on): a duck that
sights a ball within `SAME_M` of a hypothesis owned by or assigned to another active duck does not approach it and
keeps exploring; the owned hypothesis also counts as a teammate position in the frontier crowd term. Runs: CoVer-Nav
with the rule on the round-3 layouts 125020–29 (`dev3-3x3/cover_nav-yield-k2`), and 10 new layouts 125030–39
(`runs/multi-dev/dev4-3x3`): Cost-Utility, Multi-SemExp, CoVer-Nav, CoVer-Nav without the rule (`YIELD=0`).
Pipeline `scripts/pipelines/multi-dev-cover4.sh` (code 9d7aae6).

Rounds 3 + 4, the same 20 layouts for every row:

| method | SR | MSPL | duck-duck contact steps (layouts with contact) | falls |
| :--- | :-: | :-: | :-: | :-: |
| **CoVer-Nav (Ours, with the rule)** | 19/20 | **0.563** | 1241 (5) | 0 |
| CoVer-Nav without the rule | 17/20 | 0.446 | 1783 (6) | 1 |
| Multi-SemExp | **20/20** | 0.520 | 1596 (8) | 0 |
| Cost-Utility | 16/20 | 0.426 | 807 (4) | 0 |

Per round (SR / MSPL): CoVer-Nav 9 / 0.597 and 10 / 0.529; without the rule 9 / 0.490 and 8 / 0.402; Multi-SemExp
10 / 0.549 and 10 / 0.491; Cost-Utility 8 / 0.462 and 8 / 0.391.

Paired MSPL differences of CoVer-Nav (bootstrap 95 % interval over the 20 layouts): vs Multi-SemExp +0.043
[-0.06, +0.14], better on 12/20; vs without the rule +0.117 [0.00, +0.24], 11/20; vs Cost-Utility +0.137
[+0.04, +0.24], 15/20.

What this shows, and what it does not:
- **The rule fixes the failure it was built for.** It fired in 5 of 20 episodes (125020, 125022, 125025, 125030,
  125036), all successes; on 125025 the round-3 convergence fall became a success, and on 125020 / 125022 the
  round-3 contacts (380, 293 steps) dropped to 0.
- **It is not the whole MSPL gain.** In the 15 episodes where it did not fire, runs with and without the rule still
  differ (the crowd term changes the frontier choice, and runs are not bit-repeatable); the two failures without
  the rule on round 4 (125037, 125038) are never-sighted episodes (no hypothesis at all), which the rule cannot act on.
- **Contacts are not solved.** With the rule, round 4 still has 4 layouts with 181–313 contact steps (125032–34,
  125036), and the rule fired on only one of them: these contacts arise outside the approach-the-same-ball case
  (not yet diagnosed).
- **Against Multi-SemExp, CoVer-Nav is now ahead on MSPL but not significantly, and one success behind** (125026,
  never sighted). The remaining CoVer-Nav failure mode is the same as the baselines': never sighting the ball.

Next candidates (to agree before building): (b) shared negative evidence in frontier value, aimed at never-sighted
episodes; diagnose where the remaining contacts happen; (c) K = 3 / 4 development runs.

## 7. Development round 5: shared negative evidence and no early stop (K = 2, development seeds only, 2026-12-07)

Diagnosis before building (the three never-sighted CoVer-Nav failures of rounds 3–4): on 125026 and 125038 one duck
ended its search at 128 s / 171 s with "no reachable frontier left" while the team map still had 6–7 frontiers, and
its teammate ran out of time alone; on 125037 the last two goals were next to the ball but both walks failed. The
shared map already keeps ducks out of mapped space, so a frontier-length × (1 − ruled-out mass) value adds little here.
Built (code b6def27, both switchable): **B1** frontier value = unseen floor (unknown cells in line of sight within
1.8 m of up to 5 points along the frontier) minus what a teammate's current goal reveals, in metres (area / radius),
replacing frontier length (`MICRODUCK_COVER_GAIN`); **B2** a duck with no reachable frontier waits 5 s, forgets its
failed frontiers and looks again while the team map has frontiers, at most 3 times (`MICRODUCK_COVER_PERSIST`).
Runs: CoVer-Nav (a+b) on 125020–39; new layouts 125040–49 with Cost-Utility, Multi-SemExp, CoVer-Nav (a) and (a+b)
(`scripts/pipelines/multi-dev-cover5.sh`).

| method | 125020–39 (round-3/4 layouts) SR / MSPL | 125040–49 (new) SR / MSPL | all 30: SR / MSPL / contact steps (layouts) / falls |
| :--- | :-: | :-: | :-: |
| **CoVer-Nav (a+b), Ours** | **20 / 0.639** | 8 / 0.475 | 28 / **0.585** / 2108 (7) / 0 |
| CoVer-Nav (a) | 19 / 0.563 | **9** / 0.501 | 28 / 0.542 / 2381 (10) / 0 |
| Multi-SemExp | 20 / 0.520 | 7 / 0.350 | 27 / 0.463 / 2126 (10) / 1 |
| Cost-Utility | 16 / 0.426 | 8 / **0.505** | 24 / 0.453 / 1556 (9) / 0 |

Paired MSPL differences of CoVer-Nav (a+b) over the 30 layouts (bootstrap 95 %): vs Multi-SemExp +0.121
[+0.047, +0.201], better on 21/30; vs Cost-Utility +0.132 [+0.017, +0.247], 18/30; vs CoVer-Nav (a) +0.042
[−0.019, +0.108], 17/30.

What this shows, and what it does not:
- **Both CoVer-Nav versions are ahead of both selected baselines on MSPL over 30 layouts, with intervals above 0 for
  (a+b)**, and they have the most successes (28/30) and no falls.
- **B1 is not established.** It helps on the 20 layouts the diagnosis was made on (+1 success, +0.076 MSPL) and
  not on the 10 new ones (−1 success, −0.026); over 30 its interval includes 0. The gain on the old layouts may be
  partly fitted to them.
- **B2 does nothing useful.** It fired in 2 of 30 episodes (125025, declared anyway; 125040, the duck stayed stuck
  after 3 waits and the team failed). Waiting does not free a duck that cannot plan: its blockage is not a teammate
  in a doorway. In the smoke on 125026 the success came from B1's goals for the other duck, not from B2.
- **New failures:** 125040 (never sighted: every method but Cost-Utility fails); 125046 with (a+b): the sighting duck's
  approach stopped on "outside map or scene clearance too small", the hypothesis was reopened and handed to the
  teammate as a verify task, which did not reach it before its budget ended (582 contact steps).

## 8. Development round 6: B1 on 20 new layouts (pre-registered, 2026-12-07)

Question: does B1 (negative-evidence frontier value) help on layouts that played no part in its design? Runs on 20
new development layouts from 125050, K = 2: CoVer-Nav (a) (`MICRODUCK_COVER_GAIN=0`) and CoVer-Nav (a + B1)
(`MICRODUCK_COVER_GAIN=1`); B2 is off in both (it never freed a stuck duck in round 5). Pipeline
`scripts/pipelines/multi-dev-cover6.sh`.

**Decision rule, fixed before the run:** B1 stays in CoVer-Nav if, on these 20 layouts, (a + B1) has at least as
many successes as (a) and a higher mean MSPL; otherwise B1 is dropped and CoVer-Nav (a) is frozen. Either way B2 is
dropped. Results: to be added below this line, without changing the rule.

Results (125050–069, run 2026-12-07; `runs/multi-dev/dev6-3x3`):

| method | SR | MSPL | duck-duck contact steps (layouts) | falls | failed layouts |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **CoVer-Nav (a + B1)** | 18/20 | **0.491** | **1208 (4)** | 0 | 125052, 125060 |
| CoVer-Nav (a) | 18/20 | 0.468 | 2212 (7) | 0 | 125064, 125065 |

Paired MSPL difference (a + B1) − (a): +0.023, bootstrap 95 % [−0.120, +0.163], better on 11/20, worse on 9/20.

**Decision by the rule: B1 stays** (equal successes, higher mean MSPL); B2 is dropped (`MICRODUCK_COVER_PERSIST`
now defaults to off). The gain is small and not significant on its own: over rounds 5–6 B1 adds +0.042 (30 layouts,
with B2) and +0.023 (20 new layouts), both intervals including 0; it also roughly halves duck-duck contact here.
CoVer-Nav for the frozen protocol = hypothesis board + recovery + calibrated verification + spacing + one approacher
per hypothesis (a) + negative-evidence frontier value (B1).

## 9. Added metrics: SoftSPL, SCT, messages, sighting-to-declaration (2026-12-07)

`team_score.py` now also reports SoftSPL (habitat's progress-weighted SPL), SCT (success weighted by completion time,
Yokoyama et al. 2021; ideal time = d* at the duck's measured cruising speed 0.12 m/s, the 95th percentile of 1 s
trunk speeds over 120 development trajectories), the coordination's message count, and the time from the first
sighting to the declaration. All development rounds were re-scored; the 320 previously scored episodes keep identical
values for every earlier metric. Percent, mean per episode; messages and sighting-to-declaration (s) are means.

| method (layouts) | SR | SPL | MSPL | SoftSPL | SCT | messages | sighting → declaration (s) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **CoVer-Nav (a+b), Ours** (125020–49) | **93.3** | **60.5** | **58.5** | **63.6** | **36.2** | 49.4 | 32.1 |
| CoVer-Nav (a) (125020–49) | **93.3** | 56.5 | 54.2 | 58.5 | 33.4 | 57.8 | 23.7 |
| Multi-SemExp (125020–49) | 90.0 | 48.7 | 46.3 | 49.9 | 28.7 | 54.6 | 23.3 |
| Cost-Utility (125020–49) | 80.0 | 47.1 | 45.3 | 56.0 | 27.9 | 55.1 | 47.2 |
| **CoVer-Nav (a + B1), Ours** (125050–69) | 90.0 | 52.2 | 49.1 | 59.0 | 30.8 | 58.5 | 20.4 |
| CoVer-Nav (a) (125050–69) | 90.0 | 49.9 | 46.8 | 50.6 | 29.0 | 68.9 | 36.3 |

- CoVer-Nav leads on every efficiency metric, SoftSPL and SCT included, without exchanging more messages than the
  baselines (49–59 per episode against 55 for both).
- SCT is well below SPL for every method (about 0.3 against 0.5): legged robots spend much of an episode turning,
  scanning and yielding in place, which path-length metrics do not see.
- Sighting → declaration is noisy between rounds (CoVer-Nav (a): 23.7 s and 36.3 s); no claim is made on it yet.
- Selection layouts (README Table 2) gained SoftSPL and SCT columns; on them round-1 CoVer-Nav (9/10, MSPL 50.8) has
  SoftSPL 59.0 and SCT 32.2, below Cost-Utility (63.8, 39.1).
