# Co-NavGPT2 + Qwen3-VL-4B on HM3D v0.2: functional checks and cost (2026-12-05/06, Colab T4; sections 1-3 on the 2-vCPU standard shape)

All runs here are functional checks on `val_mini` (one scene, wcojb4TFT35). They are not results, and no behaviour was
tuned on them.

## 1. VLM reply truncation (fixed in `qwen_openai_server.py`, 5b69be9)

Co-NavGPT2 requests GPT-4o in JSON mode with `max_tokens=100`. Qwen's `reason` text often runs past the cap. In the
first 30-episode run, 145 of 251 replies were cut off and failed to parse. Greedy decoding repeats the same cut on every
retry, so after 5 retries Co-NavGPT2 fell back to `frontier_0` for both robots (29 of 135 assignment rounds). That run
(SR 0.50, SPL 0.22) is invalid and archived on the VM only.

The fix: in JSON mode, a reply cut off in its free text is closed into a valid object. The decision fields come first, so
they are complete. A reply cut off inside a `robot_i` value is passed on unchanged. Offline, all 251 logged replies
parse after closing. In the next check, 8 of 55 replies were cut off and all 8 were closed.

## 2. Configurations (5 episodes each, after the fix)

| Configuration | Successes | Wall time (s) | Note |
| :--- | :---: | :---: | :--- |
| Co-NavGPT (Qwen), K=2 | 3/5 | 1386 | |
| Greedy, K=2 | 3/5 | 1270 | |
| Cost-Utility, K=2 | 3/5 | 1993 | |
| Random, K=2 | 3/5 | 423 | |
| Co-NavGPT (Qwen), K=1 | 4/5 | 715 | replies name `robot_0` only, as required |

Episodes that time out at 500 steps take 780–1060 s whatever the planner. Wall time is dominated by perception and
mapping, not by the VLM (about 7 s per call, 20 calls in a 500-step episode).

## 3. Profile and speed

- py-spy, one Greedy K=2 episode: the main loop is single-threaded. In Co-NavGPT2's `Map_Extraction`, the per-point
  z-buffer loop took about half of the sampled time. YOLO-World + MobileSAM took about 20%, point-cloud building about
  20%, and frontier assignment about 6%.
- `conav_hooks.top_view_update` vectorises that loop and gives identical maps (checked on 300 random cases). It is
  patched in at install time (54a46c5). On the same episode, the steps and metrics are identical and wall time fell from
  205 s to 166 s.
- Parallel processes (`conav_par.sh`; identical outcomes per episode): two processes on 2 vCPU gave 1.32× the throughput
  of one, with the CPU at 100%. Throughput is CPU-bound, so it should scale with vCPUs until the GPU limits it. GPU memory
  is about 3.3 GB for the Qwen server plus about 1.8 GB per process.

## 4. High-RAM T4: parallel scaling (2026-12-06; 8 vCPU = 4 cores × 2 threads, 50 GB RAM, T4 15 GB)

The same 2 val_mini episodes (5 and 6) were run in each of P parallel processes, 20 s apart. Throughput is relative to
one process, from per-episode wall time (start-up excluded). Every process gave identical steps, assignment calls and
outcomes.

| Planner | P | Episode pair, mean per process (s) | Throughput | GPU memory peak |
| :--- | :---: | :---: | :---: | :---: |
| Greedy, K=2 | 1 | 172 | 1.00× | 4.9 GB |
| Greedy, K=2 | 4 | 253 | 2.73× | 10.8 GB |
| Greedy, K=2 | 6 | 296 | 3.50× | 14.3 GB |
| Co-NavGPT (Qwen), K=2 | 1 | 125 | 1.00× | 5.3 GB |
| Co-NavGPT (Qwen), K=2 | 6 | 224 | 3.34× | 14.7 GB |

- One process here is about 12% faster than on the 2-vCPU T4 (episode pair 172 s vs 195 s).
- At P=6 the CPU is near 100% and GPU memory is within 0.7 GB of the T4's 15.4 GB. P=5 leaves about 2.5 GB of headroom.
- Qwen calls are serialised in the server: at P=6 the mean call latency was 13.3 s (max 26.8 s), against about 7 s
  alone. Long episodes (about 20 calls each) will make the Qwen planner more server-bound than these short ones.
- Found during the test: the launch scripts probed the server with an empty POST, which crashed the handler, so every
  process started a second server that loaded about 3 GB before failing to bind. Fixed with `GET /health` (0a0b27a).

## 5. Success at 0.1 m and 0.2 m

Co-NavGPT2's config uses `SUCCESS_DISTANCE: 0.2`. The episode log keeps `distance_to_goal` at the stop. Success at
0.1 m (habitat-lab's ObjectNav default) is success at 0.2 m with `distance_to_goal <= 0.1`, and SPL follows. Both are
reported from one run.
