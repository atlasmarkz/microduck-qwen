### Multi-robot held-out set, run 1 (32 layouts, seeds 130000-130031; native Windows, RTX 3060)

Episodes with d* >= 1 m. SR: k/n (%, Wilson 95%); means: [bootstrap 95% over layouts]. Makespan and cooperation gain (K=1 makespan / team makespan) over successful episodes (for the gain, layouts where both succeed).

| K | Method | SR | SPL (%) | MSPL (%) | SoftSPL (%) | SCT (%) | DTG (m) | Makespan (s) | Gain | Redundancy | Contact steps | No declaration | Wrong declaration | Falls | VLM calls | Messages |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Single Agent | 13/32 (40.6%, 25.5-57.7) | 22.0 [12.2, 32.3] | 22.0 [12.2, 32.3] | 33.4 [23.9, 43.4] | 12.8 [7.1, 19.0] | 3.16 [1.93, 4.43] | 189.4 [121.7, 264.3] | - | - | - | 19 | 0 | 0 | 1.9 | 0.0 |
| 2 | Independent | 21/32 (65.6%, 48.3-79.6) | 37.1 [26.5, 47.6] | 35.7 [25.6, 45.9] | 48.8 [41.7, 55.5] | 21.3 [15.2, 27.2] | 1.12 [0.32, 2.06] | 170.0 [130.0, 213.0] | 1.14 (n=9) | 0.06 [0.04, 0.08] | 15.4 | 11 | 0 | 0 | 3.6 | 0.0 |
| 2 | Greedy Frontier | 26/32 (81.2%, 64.7-91.1) | 47.0 [37.0, 56.8] | 45.5 [36.0, 54.8] | 50.4 [42.2, 58.7] | 27.5 [21.8, 33.1] | 1.09 [0.09, 2.33] | 179.1 [142.5, 214.6] | 1.37 (n=12) | 0.07 [0.04, 0.11] | 58.1 | 5 | 0 | 1 | 3.8 | 73.4 |
| 2 | Cost-Utility | 26/32 (81.2%, 64.7-91.1) | 42.5 [33.2, 51.8] | 40.5 [31.7, 49.1] | 44.6 [36.1, 53.0] | 25.0 [19.6, 30.4] | 1.32 [0.31, 2.44] | 190.4 [154.4, 229.0] | 1.04 (n=13) | 0.08 [0.06, 0.10] | 103.4 | 6 | 0 | 0 | 3.7 | 76.2 |
| 2 | Random Sampling | 26/32 (81.2%, 64.7-91.1) | 40.7 [32.0, 50.0] | 38.8 [30.5, 47.5] | 43.6 [35.5, 52.1] | 24.5 [19.5, 29.8] | 0.74 [0.12, 1.59] | 208.3 [165.2, 248.3] | 1.13 (n=11) | 0.12 [0.09, 0.15] | 122.2 | 4 | 0 | 2 | 3.9 | 73.5 |
| 2 | Multi-SemExp | 23/32 (71.9%, 54.6-84.4) | 36.2 [25.3, 46.6] | 35.1 [24.5, 45.1] | 41.9 [32.8, 50.5] | 22.0 [15.5, 28.1] | 1.27 [0.47, 2.22] | 197.9 [159.1, 237.0] | 1.16 (n=12) | 0.10 [0.07, 0.13] | 106.8 | 9 | 0 | 0 | 3.6 | 78.2 |
| 2 | Co-NavGPT | 22/32 (68.8%, 51.4-82.0) | 40.5 [29.6, 51.0] | 39.2 [28.5, 49.4] | 46.9 [37.8, 55.8] | 23.2 [16.9, 29.3] | 1.66 [0.63, 2.85] | 169.3 [132.9, 208.3] | 1.27 (n=12) | 0.07 [0.05, 0.10] | 98.4 | 10 | 0 | 0 | 3.6 | 98.3 |
| 2 | MCoCoNav | 15/32 (46.9%, 30.9-63.6) | 30.0 [18.7, 41.7] | 27.1 [17.0, 37.7] | 43.9 [35.4, 52.8] | 12.5 [7.6, 17.6] | 2.91 [1.84, 4.06] | 175.6 [126.8, 230.5] | 0.90 (n=6) | 0.10 [0.08, 0.13] | 75.3 | 17 | 0 | 0 | 3.0 | 67.4 |
| 2 | DM3-Nav | 21/32 (65.6%, 48.3-79.6) | 39.8 [28.9, 50.5] | 36.9 [27.2, 46.6] | 48.4 [39.7, 56.6] | 22.3 [16.2, 28.2] | 1.41 [0.58, 2.44] | 167.0 [130.1, 204.1] | 1.19 (n=9) | 0.08 [0.05, 0.11] | 41.4 | 11 | 0 | 0 | 3.5 | 97.4 |
| 2 | VLFM | 23/32 (71.9%, 54.6-84.4) | 37.0 [27.3, 47.2] | 35.5 [26.1, 45.2] | 43.6 [35.8, 52.0] | 20.4 [15.0, 25.8] | 1.41 [0.36, 2.68] | 207.1 [168.2, 248.9] | 1.19 (n=11) | 0.15 [0.12, 0.18] | 318.9 | 9 | 0 | 0 | 3.7 | 71.0 |
| 3 | Independent | 26/32 (81.2%, 64.7-91.1) | 48.3 [38.4, 57.5] | 45.4 [36.0, 54.3] | 51.6 [43.1, 60.0] | 27.3 [21.6, 32.5] | 1.26 [0.31, 2.42] | 167.9 [131.8, 205.1] | 1.31 (n=13) | 0.13 [0.10, 0.16] | 235.1 | 5 | 0 | 1 | 4.9 | 0.0 |
| 3 | Cost-Utility | 26/32 (81.2%, 64.7-91.1) | 52.5 [42.1, 62.3] | 49.0 [39.2, 58.5] | 54.8 [45.5, 63.5] | 30.0 [24.0, 35.6] | 0.70 [0.16, 1.37] | 162.3 [122.5, 200.8] | 1.56 (n=12) | 0.16 [0.13, 0.19] | 133.7 | 3 | 0 | 3 | 5.0 | 91.4 |
| 3 | Multi-SemExp | 30/32 (93.8%, 79.9-98.3) | 51.9 [45.4, 58.6] | 48.6 [42.2, 55.0] | 54.2 [48.7, 59.6] | 30.3 [26.5, 34.2] | 0.24 [0.00, 0.67] | 180.2 [145.7, 215.0] | 1.31 (n=13) | 0.16 [0.13, 0.19] | 265.8 | 2 | 0 | 0 | 5.2 | 97.0 |
| 4 | Independent | 27/32 (84.4%, 68.2-93.1) | 50.5 [40.9, 59.3] | 47.1 [38.0, 55.4] | 55.2 [48.2, 61.8] | 26.8 [21.6, 31.5] | 0.72 [0.18, 1.41] | 167.6 [131.4, 204.8] | 1.20 (n=12) | 0.12 [0.10, 0.15] | 231.7 | 5 | 0 | 0 | 6.0 | 0.0 |
| 4 | Cost-Utility | 28/32 (87.5%, 71.9-95.0) | 53.2 [43.6, 62.1] | 49.9 [40.9, 58.5] | 53.9 [44.6, 62.3] | 31.2 [25.5, 36.6] | 0.28 [0.00, 0.79] | 183.1 [147.7, 220.2] | 1.58 (n=11) | 0.21 [0.17, 0.26] | 280.2 | 1 | 0 | 3 | 6.1 | 114.8 |
| 4 | Multi-SemExp | 31/32 (96.9%, 84.3-99.4) | 55.4 [48.9, 62.0] | 49.9 [43.8, 56.0] | 56.3 [50.6, 62.2] | 30.6 [26.9, 34.1] | 0.17 [0.00, 0.51] | 183.9 [150.1, 219.6] | 1.33 (n=12) | 0.21 [0.17, 0.24] | 440.4 | 1 | 0 | 0 | 6.4 | 107.3 |

Paired comparisons with Independent (K = 2, same layouts; Holm over the 8 methods):

| Method | Layouts | Only method succeeds | Only Independent succeeds | SR p (McNemar) | SR Holm p | MSPL difference | MSPL p (permutation) | MSPL Holm p |
|---|---|---|---|---|---|---|---|---|
| Greedy Frontier | 32 | 10 | 5 | 0.302 | 1 | +9.8 | 0.161 | 1 |
| Cost-Utility | 32 | 9 | 4 | 0.267 | 1 | +4.8 | 0.41 | 1 |
| Random Sampling | 32 | 8 | 3 | 0.227 | 1 | +3.0 | 0.619 | 1 |
| Multi-SemExp | 32 | 6 | 4 | 0.754 | 1 | -0.6 | 0.925 | 1 |
| Co-NavGPT | 32 | 5 | 4 | 1 | 1 | +3.5 | 0.612 | 1 |
| MCoCoNav | 32 | 2 | 8 | 0.109 | 0.875 | -8.6 | 0.124 | 0.996 |
| DM3-Nav | 32 | 6 | 6 | 1 | 1 | +1.2 | 0.851 | 1 |
| VLFM | 32 | 8 | 6 | 0.791 | 1 | -0.2 | 0.975 | 1 |

Episodes with d* < 1 m, reported separately: none.

Notes:

- Wilson intervals and tests are for one repeat; the protocol asks for 3 (runs 2-3 not run). No K = 2 method differs
  significantly from Independent. K = 3/4 rows are the two methods selected on the development layouts plus Independent;
  differences between team sizes are descriptive (no test was planned for them).
- The comparison family (8 methods against Independent, SR and MSPL) was fixed in `heldout_table.py` before the scores
  were read; PROTOCOL-MULTI.md section 5 names only "the K = 2 method family".
- A fall (10 of 512 episodes) ends the episode for the whole team and counts as a failure.
- One group, independent-k4-130016, stopped at its 4th layout because the runner read the simulator's start-up file
  while it was still empty (a launch race, `sim_runner.start_scene`; unrelated to the method). Following section 7 it was
  moved aside unscored and redone from its first layout.
- Run 2026-12-15 to 2026-12-16 from a checkout pinned at commit 50fa057 (`microduck_qwen/` tree e921881c, the frozen
  one). Scores: `rep1.jsonl`; this table: `../heldout_table.py` plus these notes.
