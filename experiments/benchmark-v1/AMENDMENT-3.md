# Benchmark protocol v1, amendment 3: single-robot held-out runs on local WSL2 Ubuntu

Status: adopted 2026-12-05 (approved by the project owner), before any held-out episode of protocol v1 was scored.

## Change

The single-robot held-out runs (PROTOCOL.md section 4, all methods, all 3 runs) move from Colab Linux T4
(AMENDMENT-2) to one local Linux platform:

- WSL2 Ubuntu 26.04 LTS (kernel 6.18) on the project machine: NVIDIA RTX 3060 8 GB, 12 CPU threads, 15 GB RAM.
- Python 3.13.18; torch 2.14.1+cu130, torchvision 0.29.1+cu130, transformers 5.19.0, bitsandbytes 0.50.2, peft 0.21.2,
  mujoco 3.16.0, numpy 2.4.6, pillow 11.3.0, onnxruntime 1.31.0 (the Colab runtime's versions).
- Rendering on the GPU: headless EGL through Mesa's D3D12 driver (`EGL_PLATFORM=surfaceless GALLIUM_DRIVER=d3d12
  MUJOCO_GL=egl`); the software fallback (llvmpipe) is not used.
- Code at commit `e6ef03d` (the commit of the Colab attempt); setup: `experiments/benchmark-v1/wsl_setup.sh`.
  PROTOCOL.md and its hash are unchanged; every run records platform, GPU and versions in its meta file.

All three runs execute on this platform; no run mixes platforms.

## Reason

Compute budget. The multi-robot study (section 6.1, the main study) needs the Colab compute units for its held-out
runs, and the Habitat stage after it. The single-robot runs cost no units locally (about 75 h of machine time).

## The Colab attempt

Held-out run 1 on Colab had finished 11 of 24 seed groups (B1 ×4, Skill-ZS ×4, Skill-ZS + TR 120000/120008/120016)
when the session was stopped. Those groups are archived unscored in `runs/bench-v1-colab-abandoned/` and are not reported, as with the
Windows attempt of AMENDMENT-2. Run 1 restarts from the first group on the new platform.

## Validation before the switch

The 10 development tasks of layouts 99200–99201, Skill-ZS + TR, on three platforms:

| Platform | Correct | Decision latency (median) |
| :--- | :---: | :---: |
| Colab Linux T4 (EGL, NVIDIA) | 9/10 | 1.86 s |
| Local Windows (RTX 3060, WGL) | 9/10 | 1.81 s |
| Local WSL2 Ubuntu (RTX 3060, EGL via D3D12) | 9/10 | 1.73 s |

Each platform fails a different task; any two platforms agree on 8 of 10 tasks, as do two runs on the same Windows
machine (`runs/multi-dev/par-rules-p1` vs `p2`, 8/10). Platform differences are within run-to-run variation.
Runs: `runs/bench-v1-xplat` (Colab), `runs/multi-dev/par-rules-p1` (Windows), `runs/multi-dev/wsl-test` (WSL).

## Rendering cost on WSL (added 2026-12-05)

OpenGL in WSL2 goes through Mesa's D3D12 layer, which reads frames back much more slowly than a native driver.
`tools/render_bench.py` (one RGB + depth frame, 640 × 360, all robots; median):

| World | Native Windows | WSL2 (D3D12) |
| :--- | :---: | :---: |
| 2×2, 1 robot (the single-robot held-out setting) | 17.7 ms | 95.9 ms |
| 3×3, 1 robot | 16.7 ms | 259.8 ms |
| 3×3, 2 robots | 35.5 ms | 548.8 ms |

The camera runs at 5 Hz (200 ms per frame) and a frame older than 1 s stops a skill ("camera stale"). The single-robot
2×2 setting stays within the frame period on WSL, and the validation above had no stale frames, so this amendment
stands for the single-robot study. The multi-robot MuJoCo study (3×3, 2–4 robots) does not fit on WSL (its first
development run there failed on stale frames and was discarded); it runs on native Windows, with its own K = 1
reference on the same platform. One single-robot seed group (B1 120000, run 1) had started on WSL when this was found;
it was stopped unfinished and is redone from the start.
