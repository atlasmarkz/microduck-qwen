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

Standard embodied-navigation protocols replace the project's earlier metrics: success is Habitat ObjectNav success (stop within 0.1 m of a viewpoint, i.e. a navigable point within 1.0 m of the target with the target visible), with SPL / SoftSPL / DTG; multi-robot runs add team SR, MSPL (DM3-Nav, HM3D-M3), makespan, redundancy and contacts. Protocol: [experiments/benchmark-v1/PROTOCOL.md](experiments/benchmark-v1/PROTOCOL.md) (frozen, sha256 `fd4dc561…`); multi-robot section draft: [PROTOCOL-MULTI.md](experiments/benchmark-v1/PROTOCOL-MULTI.md). `-` = no result yet; held-out cells are filled only after a whole repeat has finished and been scored. Last updated 2026-12-08.

**Table 1. Single-robot ObjectNav, MuJoCo 2×2 rooms** (episodes with d\* ≥ 1 m). Dev: the 16 development layouts on which the termination rules (TR) were written. Held-out: 32 unseen layouts (seeds 120000–120031), mean ± std over 3 runs.

| Method | VLM planner | Action space | Fine-tuned | TR | Dev SR (%) ↑ | Dev SPL (%) ↑ | Held-out SR (%) ↑ | Held-out SPL (%) ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Scripted Skills† | – | Skills | – | – | - | - | - | - |
| Primitive-ZS | Qwen3-VL-4B | Primitives | ✗ | ✗ | 0.0 | 0.0 | - | - |
| Skill-ZS | Qwen3-VL-4B | Skills | ✗ | ✗ | 52.1 | 31.2 | - | - |
| Skill-ZS + TR | Qwen3-VL-4B | Skills | ✗ | ✓ | **93.8** | **55.9** | - | - |
| Skill-FT | Qwen3-VL-4B + LoRA | Skills | ✓ | ✗ | 85.4 | 50.2 | - | - |
| Skill-FT + TR | Qwen3-VL-4B + LoRA | Skills | ✓ | ✓ | - | - | - | - |

<sub>ZS = zero-shot (frozen VLM); FT = LoRA fine-tuned (`lang-v2`); TR = termination rules. †No VLM: executes the skill sequence implied by the task definition (oracle instruction parsing), isolating what the VLM adds. Primitive-ZS runs in held-out run 1 only. n = 48 dev ObjectNav episodes per method. Status: held-out runs not yet scored. Platform: local WSL2 Ubuntu, RTX 3060 ([AMENDMENT-3](experiments/benchmark-v1/AMENDMENT-3.md)); all three runs on that one platform, run 1 in progress (started 2026-12-05). A validation on 10 dev tasks gave 9/10 on Colab, Windows and WSL alike.</sub>

**Table 2. Multi-robot cooperative ObjectNav, MuJoCo** (K = team size). All robots start in the start room and search for the one ball colour present in exactly one other room; the first robot to stop declares for the team. Every method uses the same frozen Qwen3-VL-4B + TR per robot and differs only in coordination. Dev columns: 3×3 rooms (house scale), first 10 valid development layouts (seeds from 125000). Held-out: 3×3 rooms, 32 layouts from seed 130000.

| Method | Dev SR (%) ↑ | Dev SPL (%) ↑ | Dev MSPL (%) ↑ | Dev SoftSPL (%) ↑ | Dev SCT (%) ↑ | Makespan (s) ↓ | Redundancy ↓ | Inter-robot contacts ↓ | Held-out K=2 | K=3 | K=4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Reference* | | | | | | | | | | | |
| Single Agent (K=1) | 40.0 | 28.8 | 28.8 | 39.8 | 17.4 | 142.7\* | – | – | - | n/a | n/a |
| *No coordination* | | | | | | | | | | | |
| Independent | 80.0 | 46.0 | 43.7 | 50.1 | 25.9 | 176.7 | 0.13 | 63 | - | - | - |
| *Classical frontier allocation* | | | | | | | | | | | |
| Greedy Frontier [1] | 70.0 | 42.7 | 40.7 | 47.6 | 25.4 | 160.7 | 0.16 | 198 | - | n/a | n/a |
| Cost-Utility [2] ✓ | **100.0** | **63.8** | **60.3** | **63.8** | **39.1** | 152.7 | 0.13 | 123 | - | - | - |
| Random Sampling [3] | 60.0 | 33.8 | 32.8 | 44.7 | 21.2 | 147.0 | 0.16 | 121 | - | n/a | n/a |
| *Learning-based* | | | | | | | | | | | |
| Multi-SemExp [4] ✓ | **100.0** | 54.7 | 51.3 | 54.7 | 33.2 | 198.1 | 0.12 | 77 | - | - | - |
| *VLM-based* | | | | | | | | | | | |
| Co-NavGPT [3] | 80.0 | 47.4 | 46.0 | 54.0 | 27.8 | 197.0 | 0.14 | 59 | - | n/a | n/a |
| MCoCoNav [5] | 70.0 | 42.9 | 42.5 | 49.6 | 22.5 | 242.9 | 0.13 | 371 | - | n/a | n/a |
| DM³-Nav [6] | 80.0 | 49.4 | 47.9 | 59.7 | 29.0 | **147.5** | **0.08** | **3** | - | n/a | n/a |
| VLFM [7] | 80.0 | 49.5 | 47.6 | 49.5 | 27.2 | 160.2 | 0.17 | 272† | - | n/a | n/a |
| *Ours* | | | | | | | | | | | |
| **CoVer-Nav (Ours)**‡ | - | - | - | - | - | - | - | - | - | - | - |

<sub>MSPL: success weighted by makespan-normalised path length [6, 8]. SoftSPL: habitat's progress-weighted SPL (failed episodes count their progress). SCT: success weighted by completion time (Yokoyama et al. 2021), ideal time = shortest route at the duck's measured 0.12 m/s cruising speed; it is lower than SPL because legged robots also spend time turning, scanning and yielding. Makespan: simulated seconds to the team's declaration, mean over successful episodes (\*K=1: its 4 successes). Redundancy: overlap of the robots' visited 0.25 m cells. Inter-robot contacts: simulation steps with robot–robot contact, mean per episode (†VLFM: 9 episodes; one robot fell on layout 125006, which fails that episode). ✓: the two methods selected for K=3/4 by the pre-registered rule (team SR, then MSPL; Independent always runs). Baselines are re-implemented in the same harness with a shared frozen VLM (the original works use their own detectors/VLMs). n = 10 layouts per method, so dev differences are indicative only. The 2×2 pilot, where every K=2 method reached 100% SR, is archived in `experiments/benchmark-v1/multi/dev-select/`. Held-out runs wait for the multi-robot protocol to be frozen. ‡CoVer-Nav was developed on separate development layouts (125010–69), so its cells here stay empty until the design is frozen and run on these layouts. Latest development results (rounds 3–5, the same 30 layouts for every method): SR 28/30, MSPL 58.5, SoftSPL 63.6, SCT 36.2, against Multi-SemExp 27/30, 46.3 and Cost-Utility 24/30, 45.3; details in [FAILURE-ANALYSIS-3x3.md §6–9](experiments/benchmark-v1/multi/FAILURE-ANALYSIS-3x3.md).</sub>

<sub>[1] Yamauchi, *Frontier-based exploration using multiple robots*, Agents 1998. [2] Burgard et al., *Coordinated multi-robot exploration*, IEEE T-RO 2005. [3] Yu et al., *Co-NavGPT: Multi-robot cooperative visual semantic navigation using vision language models*, arXiv 2023. [4] Chaplot et al., *Object goal navigation using goal-oriented semantic exploration*, NeurIPS 2020 (multi-robot variant as in [3]). [5] Shen et al., *Enhancing multi-robot semantic navigation through multimodal chain-of-thought score collaboration*, AAAI 2025. [6] *DM³-Nav: Decentralized multi-agent multimodal multi-object semantic navigation*, arXiv 2026. [7] Yokoyama et al., *VLFM: Vision-language frontier maps for zero-shot semantic navigation*, ICRA 2024. [8] *HM3D-M3: A benchmark for multi-agent, multi-modal, multi-object goal navigation*, arXiv 2026.</sub>

<table>
  <tr>
    <td width="50%"><img src="assets/bench-v1-k1-125002.gif" width="100%" alt="Single agent fails on dev layout 125002" /></td>
    <td width="50%"><img src="assets/bench-v1-dm3nav-k2-125002.gif" width="100%" alt="Two robots with DM3-Nav coordination succeed on dev layout 125002" /></td>
  </tr>
  <tr>
    <td><sub><b>Figure 4a. Single Agent (K=1)</b>, dev layout 125002: explores the wrong rooms and stops at the clearance guard without declaring; failure.</sub></td>
    <td><sub><b>Figure 4b. DM³-Nav (K=2)</b>, same layout and instruction: robot 0 finds the red ball and stops; success, SPL 65.6, MSPL 62.5. DM³-Nav's median-MSPL dev episode, replayed from the logged poses (<code>python -m microduck_qwen.team_replay</code>), 8× speed.</sub></td>
  </tr>
</table>

**Table 3. Habitat benchmarks (HM3D v0.2)** — HM3D access granted; success within 0.2 m of a goal view point, as in the official multi-robot rows (at 0.1 m Co-NavGPT gives 41.1 / 19.0).

| Benchmark | Task | Robots | SR (%) ↑ | SPL (%) ↑ | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| HM3D ObjectNav v2 (val) | ObjectNav | 1 | - | - | planned |
| HM3D-OVON (val) | Open-vocabulary ObjectNav | 1 | - | - | planned |
| Multi-robot ObjectNav on HM3D v0.2: Co-NavGPT [3], re-run with Qwen3-VL-4B (val, 1000 episodes) | ObjectNav | 2 | 65.8 | 31.3 | done; official GPT-3.5 row 66.1 / 33.1 |
| Multi-robot ObjectNav on HM3D v0.2: MCoCoNav [5], re-run with Qwen3-VL-4B | ObjectNav | 2 | - | - | smoke test passed (5 episodes, 32 min each); 100-episode matched subset queued on Kaggle |
| Multi-robot ObjectNav on HM3D v0.2: **CoVer-Nav (Ours)** | ObjectNav | 2 | - | - | planned |
| HM3D-M3 (val) [8] | Multi-object, multi-modal goals | 2–4 | - | - | planned |

The two subsections below report the project's earlier, non-standard metrics; they will be replaced by the benchmark-v1 results above.

### Single-Robot Control & Termination Ablation

Evaluated across 80 instructions on 16 procedural 2×2 layouts using ground-truth MuJoCo state scoring (target ≤ 37.5 cm, return ≤ 17.5 cm, zero contacts). Full records: [experiments/lang-v1/summary.md](experiments/lang-v1/summary.md) · [docs/improvement-evidence.md](docs/improvement-evidence.md).

| Method | Approach & Return | Fixed Move | Cross-Room Search | Overall |
| :--- | :---: | :---: | :---: | :---: |
| Primitive-ZS | 0/16 | 0/16 | 0/48 | 0/80 |
| Skill-ZS | 0/16 | 0/16 | 25/48 | 25/80 |
| Skill-ZS + TR\* | **16/16** | **16/16** | **45/48** | **77/80** |
| Skill-FT | **16/16** | **16/16** | 41/48 | 73/80 |

<sub>\*Termination rules were derived from failures on these layouts (descriptive; vs. LoRA McNemar <i>p</i> = 0.219). In a separate paired causal test on <b>32 unseen layouts</b> with the adapter held fixed, enabling move-completion feedback raised 20 cm move completion from <b>26/32 to 32/32</b> (exact McNemar <i>p</i> = 0.031).</sub>

### Multi-MicroDuck Cooperative Search Benchmark (58 Episodes)

Evaluated on fresh unseen seed ranges disjoint from all single-robot splits (`99500–99509` in 2×2, 95 s cap; `99600–99605` in 3×3, 115 s cap). All robots spawn inside `start_room` and search for the unique missing ball colour absent from `start_room`. Full data & runner: [experiments/multi-duck-v1/summary.md](experiments/multi-duck-v1/summary.md) · [results.json](experiments/multi-duck-v1/results.json).

<p align="center">
  <img src="assets/multi-duck-benchmark.png" width="100%" alt="58-episode multi-MicroDuck cooperative search benchmark results across 2x2 coordination and 3x3 scaling" />
</p>

| Suite | Method | Sight | Reach | Return | Sight (s) | Makespan (s) | Overlap | Contacts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2×2 (10 seeds) | Single Agent (K=1) | 7/10 | 7/10 | 5/10 | 41.5 | 81.7 | 0 | 0 |
| 2×2 (10 seeds) | Independent (K=2) | 9/10 | 8/10 | 4/10 | 29.5 | 89.0 | 10 | 59 |
| 2×2 (10 seeds) | Decentralized, DM³-Nav-style (K=2) | **10/10** | **10/10** | **7/10** | **20.3** | **73.9** | **0** | **0** |
| 2×2 (10 seeds) | Centralized, Co-NavGPT-style (K=2) | **10/10** | **10/10** | **7/10** | 21.2 | **73.9** | **0** | **0** |
| 3×3 (6 seeds) | Single Agent (K=1) | 3/6 | 3/6 | 2/6 | 72.6 | 100.1 | 0 | 0 |
| 3×3 (6 seeds) | Centralized (K=2) | 3/6 | 3/6 | 2/6 | 74.9 | 100.1 | 6 | 0 |
| 3×3 (6 seeds) | Centralized (K=4) | **5/6** | **4/6** | **3/6** | **53.4** | **99.0** | 16 | 12 |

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
