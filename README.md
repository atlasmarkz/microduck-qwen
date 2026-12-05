<div align="center">

<img src="assets/microduck-logo.svg" width="52" alt="MicroDuck-Qwen" />

# MicroDuck-Qwen

### Language-Controlled Single- and Multi-Robot MicroDuck Navigation in MuJoCo

<br />

<p>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb"><img src="https://img.shields.io/badge/Colab-Single--Robot_Demo-142642?style=flat-square&logo=googlecolab&logoColor=white" alt="Single-Robot Colab Demo" /></a>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb"><img src="https://img.shields.io/badge/Colab-Multi--Robot_Demo_(2--4)-0D8A82?style=flat-square&logo=googlecolab&logoColor=white" alt="Multi-Robot Colab Demo" /></a>
  <a href="https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb"><img src="https://img.shields.io/badge/Colab-Official_Baseline-475569?style=flat-square&logo=googlecolab&logoColor=white" alt="Official MicroDuck Baseline" /></a>
  <a href="https://huggingface.co/atlasmarkz/microduck-skill-agent"><img src="https://img.shields.io/badge/HuggingFace-lang--v2_Weights-8C4A08?style=flat-square&logo=huggingface&logoColor=white" alt="HuggingFace Weights" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT License" /></a>
</p>

<br />

<img src="assets/studio-single-demo.webp" width="100%" alt="Single-robot studio architectural cross-room navigation and return rollout on seed 98107" />

<p align="left">
  <sub><b>Figure 1.</b> Closed-loop cross-room search and return in MuJoCo (seed <code>98107</code>, 5× playback, visual-only architectural skin). Given a natural-language instruction, <code>Qwen3-VL-4B (lang-v2)</code> executes <code>explore → approach → return_home → done</code> in 116.4 s (24.6 cm target reach, 15.4 cm return error, zero contacts; <a href="assets/studio-single-demo.mp4">HD 720p MP4</a> · <a href="assets/microduck-navigation-demo.json">baseline event log</a>).</sub>
</p>

</div>

## Overview

**MicroDuck-Qwen** pairs Pollen Robotics' open-source 50 Hz bipedal walker in MuJoCo with a decoupled **VLM skill planner** (`Qwen3-VL-4B`) and a **geometric execution harness** (occupancy mapping, frontier A*, clearance verification, and outcome feedback). We evaluate single-robot navigation, termination, and LoRA adaptation across 80-task ablations and 32 fresh-layout causal checks, and extend the harness via `MjSpec.attach` to a **58-episode multi-MicroDuck cooperative search benchmark** comparing independent, decentralized (DM³-Nav-style), and centralized (Co-NavGPT-style) coordination across 2×2 and 3×3 layouts.

## Multi-Robot Cooperative Demonstrations

<p align="center">
  <img src="assets/studio-2duck-demo.webp" width="49%" alt="Two-MicroDuck cooperative search in 2x2 studio rooms (seed 98107)" />
  &nbsp;
  <img src="assets/studio-4duck-demo.webp" width="49%" alt="Four-MicroDuck cooperative search in 3x3 studio rooms (seed 98107)" />
</p>

<p align="left">
  <sub><b>Figure 2.</b> Live multi-MicroDuck GPU rollouts on seed <code>98107</code> with independent 50 Hz gait controllers sharing one 4-bit <code>Qwen3-VL-4B (lang-v2)</code> planner. <b>Left (2 robots, 2×2 studio scene, same starting room):</b> full team return in 66.0 s (vs. 116.4 s single-robot), 24.4 cm reach, 14.3 cm return error, 0 overlaps, 0 contacts (<a href="assets/studio-2duck-demo.mp4">HD 720p MP4</a>). <b>Right (4 robots, 3×3 studio scene, 9 rooms):</b> full return in 72.0 s across 5 explored rooms (28.4 cm reach, 14.9 cm return error, 0 overlaps, 0 contacts; <a href="assets/studio-4duck-demo.mp4">HD 720p MP4</a>).</sub>
</p>

## System Architecture

<p align="center">
  <img src="assets/architecture-overview.png" width="100%" alt="Decoupled VLM planner, geometric skill harness, and 50 Hz bipedal walker architecture" />
</p>

<p align="left">
  <sub><b>Figure 3.</b> Decoupled closed-loop architecture. <code>Qwen3-VL-4B</code> observes first-person RGB and execution history to select one bounded JSON skill per decision; the deterministic harness uses simulated depth and odometry for occupancy mapping, frontier A*, guarded approach, and clearance stops before driving the frozen 50 Hz ONNX gait policy.</sub>
</p>

## Experimental Results

### Experiment Progress (Benchmark v1)

Standard embodied-navigation protocols replace the project's earlier metrics: success is Habitat ObjectNav success (stop within 0.1 m of a viewpoint, i.e. a navigable point within 1.0 m of the target with the target visible), with SPL / SoftSPL / DTG; multi-robot runs add team SR, MSPL (DM3-Nav, HM3D-M3), makespan, redundancy and contacts. Protocol: [experiments/benchmark-v1/PROTOCOL.md](experiments/benchmark-v1/PROTOCOL.md) (frozen, sha256 `fd4dc561…`); multi-robot section draft: [PROTOCOL-MULTI.md](experiments/benchmark-v1/PROTOCOL-MULTI.md). `-` = no result yet; held-out cells are filled only after a whole repeat has finished and been scored. Last updated 2026-12-05.

**Single robot, MuJoCo 2×2 rooms** (ObjectNav episodes, d\* ≥ 1 m). Dev = the 16 development layouts, on which the termination rules were written; held-out = 32 unseen layouts (seeds 120000–120031), 3 repeats on Colab Linux T4.

| Method | Dev SR | Dev SPL | Held-out rep 1 SR / SPL | Rep 2 | Rep 3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1 scripted skills, no VLM | - | - | - | - | - |
| B2 frozen Qwen, primitives only | 0/48 | 0.00 | - | n/a (rep 1 only) | n/a |
| Frozen `Qwen3-VL-4B` + harness | 25/48 | 0.31 | - | - | - |
| + termination rules | 45/48 | 0.56 | - | - | - |
| LoRA `lang-v2` + harness | 41/48 | 0.50 | - | - | - |
| LoRA + termination rules | - | - | - | - | - |

<sub>Status: held-out repeat 1 running on Colab T4 (7 of 24 seed groups finished); repeats 2–3 not started.</sub>

**Multi-robot cooperative ObjectNav, MuJoCo 2×2 rooms.** All ducks start in the start room and look for the one ball colour that is in exactly one other room; the first duck to stop declares for the team. Every method uses the same frozen `Qwen3-VL-4B` + termination rules per duck; methods differ only in coordination. Dev = first 10 valid development layouts (seeds from 125000), used to pick the two methods that also run with 3 and 4 ducks.

| Method | Dev SR (K=2) | SPL | MSPL | Makespan (s) | Redundancy | Duck-duck contact steps | Held-out K=2 | K=3 | K=4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single duck (K=1 reference) | 7/10 | 0.45 | 0.45 | 89.0\* | – | – | - | n/a | n/a |
| Independent | 10/10 | 0.60 | 0.57 | 105.8 | 0.06 | 79 | - | - | - |
| Greedy frontier | 10/10 | 0.64 | 0.61 | 101.1 | 0.19 | 171 | - | n/a | n/a |
| Cost-Utility ✓ | 10/10 | 0.67 | 0.63 | 94.1 | 0.12 | 40 | - | - | - |
| Random sample on map | 10/10 | 0.59 | 0.56 | 106.0 | 0.13 | 51 | - | n/a | n/a |
| Multi-SemExp (learned) | 10/10 | 0.58 | 0.55 | 115.4 | 0.17 | 54 | - | n/a | n/a |
| Co-NavGPT (central VLM) | 10/10 | 0.66 | 0.62 | 107.6 | 0.12 | 127 | - | n/a | n/a |
| MCoCoNav | 10/10 | 0.64 | 0.61 | 163.4 | 0.15 | 426 | - | n/a | n/a |
| DM3-Nav ✓ | 10/10 | **0.68** | **0.65** | 94.7 | 0.08 | 3 | - | - | - |
| VLFM (value map) | 10/10 | 0.57 | 0.55 | 124.0 | 0.16 | 200 | - | n/a | n/a |

<sub>Status: dev method selection done. Every K=2 method reached 10/10, so the agreed rule (team SR, then MSPL) picks <b>DM3-Nav</b> and <b>Cost-Utility</b> (✓) to run with 3 and 4 ducks next to Independent. With 10 layouts the MSPL gaps are small; the held-out set (32 layouts from seed 130000, 3 repeats) waits for the multi-robot protocol to be frozen. VLFM's first dev attempt stopped when a duck fell on layout 125005 (the runner then crashed instead of scoring it); the runner now scores a fall as a failed episode and VLFM was re-run in full. Makespan is the mean over episodes with a successful declaration (\*K=1: its 7 successes).</sub>

<table>
  <tr>
    <td width="50%"><img src="assets/bench-v1-k1-125002.gif" width="100%" alt="Single duck fails on dev layout 125002" /></td>
    <td width="50%"><img src="assets/bench-v1-dm3nav-k2-125002.gif" width="100%" alt="Two ducks with DM3-Nav coordination succeed on dev layout 125002" /></td>
  </tr>
  <tr>
    <td><sub><b>Single duck</b>, dev layout 125002: explores the wrong rooms and stops at the clearance guard without declaring; failure.</sub></td>
    <td><sub><b>Two ducks, DM3-Nav</b> (best dev MSPL), same layout and instruction: duck 0 finds the red ball and stops; success, SPL 0.66, MSPL 0.62. This is DM3-Nav's median-MSPL dev episode, replayed from the logged poses (<code>python -m microduck_qwen.team_replay</code>), 8× speed.</sub></td>
  </tr>
</table>

**Habitat (HM3D)** — next stage, after the MuJoCo results.

| Benchmark | Setting | SR | SPL | Status |
| :--- | :--- | :---: | :---: | :--- |
| HM3D v2 ObjectNav (val) | single robot | - | - | waiting for HM3D access |
| HM3D-OVON (val) | single robot, open vocabulary | - | - | waiting for HM3D access |
| 2-robot ObjectNav on HM3D v0.2 (Co-NavGPT / MCoCoNav protocol) | multi robot | - | - | waiting for HM3D access |
| HM3D-M3 | 2–4 robots | - | - | waiting for HM3D access |

The two subsections below report the project's earlier, non-standard metrics; they will be replaced by the benchmark-v1 results above.

### Single-Robot Control & Termination Ablation

Evaluated across 80 instructions on 16 procedural 2×2 layouts using ground-truth MuJoCo state scoring (target ≤ 37.5 cm, return ≤ 17.5 cm, zero contacts). Full records: [experiments/lang-v1/summary.md](experiments/lang-v1/summary.md) · [docs/improvement-evidence.md](docs/improvement-evidence.md).

| Configuration | Approach & Return | Fixed Move | Cross-Room Search | Overall |
| :--- | :---: | :---: | :---: | :---: |
| Frozen `Qwen3-VL-4B` (primitives only) | 0/16 | 0/16 | 0/48 | 0/80 |
| Frozen `Qwen3-VL-4B` + skill harness | 0/16 | 0/16 | 25/48 | 25/80 |
| Frozen `Qwen3-VL-4B` + harness + termination rules\* | **16/16** | **16/16** | **45/48** | **77/80** |
| LoRA (`lang-v2`) + skill harness | **16/16** | **16/16** | 41/48 | 73/80 |

<sub>\*Termination rules were derived from failures on these layouts (descriptive; vs. LoRA McNemar <i>p</i> = 0.219). In a separate paired causal test on <b>32 unseen layouts</b> with the adapter held fixed, enabling move-completion feedback raised 20 cm move completion from <b>26/32 to 32/32</b> (exact McNemar <i>p</i> = 0.031).</sub>

### Multi-MicroDuck Cooperative Search Benchmark (58 Episodes)

Evaluated on fresh unseen seed ranges disjoint from all single-robot splits (`99500–99509` in 2×2, 95 s cap; `99600–99605` in 3×3, 115 s cap). All robots spawn inside `start_room` and search for the unique missing ball colour absent from `start_room`. Full data & runner: [experiments/multi-duck-v1/summary.md](experiments/multi-duck-v1/summary.md) · [results.json](experiments/multi-duck-v1/results.json).

<p align="center">
  <img src="assets/multi-duck-benchmark.png" width="100%" alt="58-episode multi-MicroDuck cooperative search benchmark results across 2x2 coordination and 3x3 scaling" />
</p>

| Suite | Configuration | Sight | Reach | Return | Sight (s) | Makespan (s) | Overlap | Contacts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2×2 (10 seeds) | `1-Duck Baseline` | 7/10 | 7/10 | 5/10 | 41.5 | 81.7 | 0 | 0 |
| 2×2 (10 seeds) | `2-Duck Independent` | 9/10 | 8/10 | 4/10 | 29.5 | 89.0 | 10 | 59 |
| 2×2 (10 seeds) | `2-Duck Decentralized` (DM³-Nav-style) | **10/10** | **10/10** | **7/10** | **20.3** | **73.9** | **0** | **0** |
| 2×2 (10 seeds) | `2-Duck Centralized` (Co-NavGPT-style) | **10/10** | **10/10** | **7/10** | 21.2 | **73.9** | **0** | **0** |
| 3×3 (6 seeds) | `1-Duck Baseline` | 3/6 | 3/6 | 2/6 | 72.6 | 100.1 | 0 | 0 |
| 3×3 (6 seeds) | `2-Duck Centralized` | 3/6 | 3/6 | 2/6 | 74.9 | 100.1 | 6 | 0 |
| 3×3 (6 seeds) | `4-Duck Centralized` | **5/6** | **4/6** | **3/6** | **53.4** | **99.0** | 16 | 12 |

<sub><b>Key findings:</b> (1) Uncoordinated two-robot search regresses in full return (4/10 vs. 5/10) with 10 overlaps and 59 inter-robot contact steps. (2) Decentralized peer messaging (3.6 msgs/ep) matches centralized partitioning (3.0 msgs/ep), eliminating overlap (exact sign test <i>p</i> = 0.0078) and reducing makespan (<i>p</i> = 0.0156) with 10/10 target reach and 0 contacts. (3) Scaling to 4 robots in 3×3 rooms increases discovery (3/6 → 5/6) while exposing doorway transit congestion (12 contact steps on seed <code>99605</code>). All evaluations are in MuJoCo simulation only.</sub>

## Interactive Notebooks & Reproduction

| Notebook | Description | Runtime |
| :--- | :--- | :---: |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-live-demo.ipynb) **Single-Robot Live Demo** | 8-task 4-arm replay gallery + interactive language control | Colab T4 |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-qwen-multi-demo.ipynb) **Multi-Robot Demo (2–4 Ducks)** | 2×2 / 3×3 multi-duck rollout with 3 coordination modes & GIF export | Colab T4 |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atlasmarkz/microduck-qwen/blob/main/notebooks/microduck-baseline.ipynb) **Official MicroDuck Baseline** | 10 official locomotion policies + keyboard teleoperation (no VLM weights) | CPU / GPU |

```bash
# Install locally (Python 3.12 + CUDA; see docs/AGENT_TRAINING.md for full setup)
pip install -e '.[vision-torch,simulation]'
python -m microduck_qwen.vision download

# Record single-robot demo or reproduce the 58-episode multi-robot benchmark
bash scripts/record_demo_world.sh adapters/lang-v2 98107
python experiments/multi-duck-v1/run_benchmark.py
```

---

<div align="center">
  <sub>
    <a href="microduck_qwen/">Source</a> ·
    <a href="notebooks/">Notebooks</a> ·
    <a href="scripts/">Scripts</a> ·
    <a href="docs/AGENT_TRAINING.md">Training Docs</a> ·
    <a href="experiments/">Experiments</a> ·
    <a href="LICENSE">MIT License</a> ·
    <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a>
  </sub>
</div>
