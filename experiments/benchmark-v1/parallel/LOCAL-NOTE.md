# Parallel episodes, local check (RTX 3060, Windows), 2026-12-04

Rules method (frozen Qwen + termination rules), the 10 dev tasks of layouts 99200-99201, `agent_eval --parallel 1`
vs `--parallel 2` (one shared model behind a lock). Runs: `runs/multi-dev/par-rules-p1`, `par-rules-p2`.

| | correct | wall time | VLM queue per episode |
|---|---|---|---|
| 1 stream | 9/10 | 11.0 min | 0 |
| 2 streams | 9/10 | 8.5 min | 0-11.5 s (4 of 10 episodes > 1 s) |

- Per task 8/10 agree; the two flips go opposite ways (99200 task 201 fails with 1 stream, 99201 task 200 with 2).
- The simulation keeps running while a duck waits for the model, so queue time is added to simulated time: the
  move tasks took 47 s with 1 stream and 56-58 s with 2 (queue 9.7-11.5 s). Parallel episodes therefore bias the
  time metrics (makespan, first sighting) and the wall-clock budgets, not only throughput.
- Speed-up 1.3x. Conclusion: not worth it locally; the T4 measurement after single-agent repeat 1 decides for Colab,
  with this queue-into-sim-time effect as an explicit criterion.
