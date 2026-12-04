# Amendment 2 to protocol v1 (platform) — adopted 2026-12-04

Decision by the user: every held-out repeat runs on Linux, on one platform, as is usual for published experiments.

- Platform: Colab Pro, Linux, NVIDIA T4 runtime (Standard shape). All three repeats, every arm. This replaces the
  "Platforms" paragraph of PROTOCOL.md section 3 (local Windows + Colab with the platform as a blocking factor). With a
  single platform there is no platform factor, and the cross-platform check is no longer required.
- A Windows run of repeat 1 had started (2026-12-04 17:58 local time) and finished one B1 group. It was stopped and
  archived unscored in `runs/bench-v1-windows-abandoned/`; it is not part of any result.
- The dev-set numbers (`experiments/benchmark-v1/dev/`) remain Windows runs from November and stay labelled as the
  development set.
- Code: Linux support for evaluation (commits bbd3394 and c810db1: PyTorch planner, native ONNX + BAM simulator and
  PyTorch weights on every non-macOS platform). The runtime has the eval dataset's split files but not its 1.8 GB of
  training images, so runs pass `--skip-image-hashes` (split-file hashes, leakage and row checks still run; recorded in
  each report.json).
- A runtime may be reclaimed (24 h limit, idle reclaim). Runs resume at seed-group granularity: each finished group is
  packed and copied off the runtime before the next starts, and a restarted runtime skips groups already finished.
