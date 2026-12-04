# Amendment 1 to protocol v1 (scoring only) — adopted 2026-12-04

Adopted by the user ("follow the field's standard practice") after it was found on the dev set and before any held-out
episode was scored. Held-out runs started at 17:58 the same day and are unaffected: the amendment changes offline
scoring only, not what is run. PROTOCOL.md stays byte-identical (its frozen hash is still checked by the runner).

## Problem found on the dev set

In the "approach the leftmost ball in the photo and return" family (task id 3) the target is in the first frame,
usually within a metre. With habitat's ObjectNav viewpoint rule (success within 0.1 m of a navigable cell within 1.0 m
of the object, object visible), the start is within the success distance of a viewpoint in 7 of the 16 dev layouts
(d* = 0 in 4), and d* ≤ 0.25 m in 13 of 16. Find success is then met before the robot moves, and SPL's L* ≈ 0 makes
SPL 0 or near 0 for a perfect run. The cross-room family has d* between 2.3 and 6.7 m on the dev set.

## Standard practice applied

habitat-lab's navigation episode generator (`habitat/datasets/pointnav/pointnav_generator.py`,
`is_compatible_episode`, `closest_dist_limit = 1`) discards episodes whose start is less than 1 m geodesic from the
goal, so such episodes never enter ObjectNav / PointNav metrics.

1. ObjectNav measures (viewpoint find success, SPL, SoftSPL, DTG) are computed on episodes with d* ≥ 1.0 m, where d* is
   the geodesic distance from the start to the success region (the goal's viewpoints). These are the headline
   ObjectNav numbers.
2. Episodes with d* < 1.0 m are an instance-approach task, as the instruction says ("walk up to the ball"). Their
   success is the strict reach (arrival within 0.375 m of the ball centre) plus the PointNav return (0.2 m), reported as
   a separate SR column and excluded from the SPL / SoftSPL / DTG means.
3. Fixed moves are unchanged (own column). Overall SR uses each episode's criterion as above.
4. The count of episodes in each group is reported per arm. habitat's other filters (geodesic/Euclidean ratio ≥ 1.1,
   island radius) are not applied: they reject trivially straight or isolated PointNav episodes and do not bear on a
   success-region problem.

On the dev set no pass/fail verdict changes (in every harness arm the strict and viewpoint criteria agree on the
approach family); only the degenerate SPL values are removed.
