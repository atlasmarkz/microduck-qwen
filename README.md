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

### Main Tables

Standard embodied-navigation protocols replace the project's earlier metrics: success is Habitat ObjectNav success (stop within 0.1 m of a viewpoint, i.e. a navigable point within 1.0 m of the target with the target visible), with SPL / SoftSPL / DTG; multi-robot runs add team SR, MSPL (DM3-Nav, HM3D-M3), makespan, redundancy and contacts. Protocol: [experiments/benchmark-v1/PROTOCOL.md](experiments/benchmark-v1/PROTOCOL.md) (frozen, sha256 `fd4dc561…`); multi-robot section: [PROTOCOL-MULTI.md](experiments/benchmark-v1/PROTOCOL-MULTI.md). `-` = no result yet; held-out cells are filled only after a whole repeat has finished and been scored. Earlier progress tables and the project's earlier, non-standard metrics: [docs/results-archive.md](docs/results-archive.md). Last updated 2026-12-16.

**Table 1. Single-robot ObjectNav, MuJoCo 2×2 rooms** (episodes with d\* ≥ 1 m). Dev: the 16 development layouts on which the termination rules (TR) were written. Held-out: 32 unseen layouts (seeds 120000–120031), 98 ObjectNav episodes per method, run 1 of the protocol's 3 (runs 2–3 not run).

| Method | VLM planner | Action space | Fine-tuned | TR | Dev SR (%) ↑ | Dev SPL (%) ↑ | Held-out SR (%) ↑ | Held-out SPL (%) ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Scripted Skills† | – | Skills | – | – | - | - | 96.9 | 63.9 |
| Primitive-ZS | Qwen3-VL-4B | Primitives | ✗ | ✗ | 0.0 | 0.0 | 0.0 | 0.0 |
| Skill-ZS | Qwen3-VL-4B | Skills | ✗ | ✗ | 52.1 | 31.2 | 75.5 | 48.8 |
| Skill-ZS + TR | Qwen3-VL-4B | Skills | ✗ | ✓ | **93.8** | **55.9** | 88.8 | 59.3 |
| Skill-FT | Qwen3-VL-4B + LoRA | Skills | ✓ | ✗ | 85.4 | 50.2 | **89.8** | **59.9** |
| Skill-FT + TR | Qwen3-VL-4B + LoRA | Skills | ✓ | ✓ | - | - | 88.8 | 59.0 |

<sub>ZS = zero-shot (frozen VLM); FT = LoRA fine-tuned (`lang-v2`); TR = termination rules. †No VLM: executes the skill sequence implied by the task definition (oracle instruction parsing), isolating what the VLM adds. Primitive-ZS runs in held-out run 1 only. n = 48 dev ObjectNav episodes per method. Bold: best VLM method per column (the scripted baseline† is excluded: it reads the target from the task definition). Held-out SR differences among the four TR/FT methods are not significant (exact McNemar on all 160 tasks: Skill-ZS + TR vs Skill-FT 9 vs 9, Skill-FT vs Skill-FT + TR 9 vs 9, p = 1); both TR and FT beat Skill-ZS (p < 1e-16, Holm), and the scripted baseline beats Skill-ZS + TR (10 vs 0 tasks, Holm p = 0.008). Full table with Wilson / bootstrap intervals, find vs find+return and paired tests: [heldout/rep1-table.md](experiments/benchmark-v1/heldout/rep1-table.md). Platform: local WSL2 Ubuntu, RTX 3060 ([AMENDMENT-3](experiments/benchmark-v1/AMENDMENT-3.md)), commit e6ef03d, finished 2026-12-09. A validation on 10 dev tasks gave 9/10 on Colab, Windows and WSL alike.</sub>

**Table 2. Multi-robot cooperative ObjectNav, MuJoCo** (K = team size). All robots start in the start room and search for the one ball colour present in exactly one other room; the first robot to stop declares for the team. Every method uses the same frozen Qwen3-VL-4B + TR per robot and differs only in coordination. Dev columns: 3×3 rooms (house scale), first 10 valid development layouts (seeds from 125000). Held-out: 3×3 rooms, 32 unseen layouts (seeds 130000–130031) per configuration, run 1 of the protocol's 3 (runs 2–3 not run); the single agent is the K=1 reference.

| Type | Method | Dev SR (%) ↑ | Dev SPL (%) ↑ | Dev MSPL (%) ↑ | Dev SoftSPL (%) ↑ | Dev SCT (%) ↑ | Makespan (s) ↓ | Redundancy ↓ | Inter-robot contacts ↓ | Held-out K=2: SR / MSPL (%) ↑ | Held-out K=3: SR / MSPL (%) ↑ | Held-out K=4: SR / MSPL (%) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference | Single Agent (K=1) | 40.0 | 28.8 | 28.8 | 39.8 | 17.4 | 142.7\* | – | – | 40.6 / 22.0 | n/a | n/a |
| No coordination | Independent | 80.0 | 46.0 | 43.7 | 50.1 | 25.9 | 176.7 | 0.13 | 63 | 65.6 / 35.7 | 81.2 / 45.4 | 84.4 / 47.1 |
| Frontier allocation | Greedy Frontier [1] | 70.0 | 42.7 | 40.7 | 47.6 | 25.4 | 160.7 | 0.16 | 198 | **81.2** / **45.5** | n/a | n/a |
| | Cost-Utility [2] ✓ | **100.0** | **63.8** | **60.3** | **63.8** | **39.1** | 152.7 | 0.13 | 123 | **81.2** / 40.5 | 81.2 / **49.0** | 87.5 / **49.9** |
| | Random Sampling [3] | 60.0 | 33.8 | 32.8 | 44.7 | 21.2 | 147.0 | 0.16 | 121 | **81.2** / 38.8 | n/a | n/a |
| Learning-based | Multi-SemExp [4] ✓ | **100.0** | 54.7 | 51.3 | 54.7 | 33.2 | 198.1 | 0.12 | 77 | 71.9 / 35.1 | **93.8** / 48.6 | **96.9** / **49.9** |
| VLM-based | Co-NavGPT [3] | 80.0 | 47.4 | 46.0 | 54.0 | 27.8 | 197.0 | 0.14 | 59 | 68.8 / 39.2 | n/a | n/a |
| | MCoCoNav [5] | 70.0 | 42.9 | 42.5 | 49.6 | 22.5 | 242.9 | 0.13 | 371 | 46.9 / 27.1 | n/a | n/a |
| | DM³-Nav [6] | 80.0 | 49.4 | 47.9 | 59.7 | 29.0 | **147.5** | **0.08** | **3** | 65.6 / 36.9 | n/a | n/a |
| | VLFM [7] | 80.0 | 49.5 | 47.6 | 49.5 | 27.2 | 160.2 | 0.17 | 272† | 71.9 / 35.5 | n/a | n/a |
| Ours | **CoVer-Nav (Ours)**‡ | - | - | - | - | - | - | - | - | - | - | - |

<sub>MSPL: success weighted by makespan-normalised path length [6, 8]. SoftSPL: habitat's progress-weighted SPL (failed episodes count their progress). SCT: success weighted by completion time (Yokoyama et al. 2021), ideal time = shortest route at the duck's measured 0.12 m/s cruising speed; it is lower than SPL because legged robots also spend time turning, scanning and yielding. Makespan: simulated seconds to the team's declaration, mean over successful episodes (\*K=1: its 4 successes). Redundancy: overlap of the robots' visited 0.25 m cells. Inter-robot contacts: simulation steps with robot–robot contact, mean per episode (†VLFM: 9 episodes; one robot fell on layout 125006, which fails that episode). ✓: the two methods selected for K=3/4 by the pre-registered rule (team SR, then MSPL; Independent always runs). Baselines are re-implemented in the same harness with a shared frozen VLM (the original works use their own detectors/VLMs). n = 10 layouts per method, so dev differences are indicative only. The 2×2 pilot, where every K=2 method reached 100% SR, is archived in `experiments/benchmark-v1/multi/dev-select/`. Held-out run 1 (protocol frozen 2026-12-15 for the baselines, finished 2026-12-16, native Windows, RTX 3060): no K=2 method differs significantly from Independent on the same 32 layouts (SR: exact McNemar, MSPL: permutation test, all Holm p ≥ 0.87), and the 100% SR of Cost-Utility and Multi-SemExp on the 10 dev layouts did not carry over at K=2. All unsuccessful episodes ended without a declaration or with a fall (10 of 512 episodes), never with a wrong one. Full table with intervals, the other metrics and the paired tests: [multi/heldout/rep1-table.md](experiments/benchmark-v1/multi/heldout/rep1-table.md). ‡CoVer-Nav was developed on separate development layouts (125010–69), so its cells here, dev and held-out, stay empty until the design is frozen and run on these layouts. Latest development results (rounds 3–5, the same 30 layouts for every method): SR 28/30, MSPL 58.5, SoftSPL 63.6, SCT 36.2, against Multi-SemExp 27/30, 46.3 and Cost-Utility 24/30, 45.3; details in [FAILURE-ANALYSIS-3x3.md §6–9](experiments/benchmark-v1/multi/FAILURE-ANALYSIS-3x3.md).</sub>

<table>
  <tr>
    <td width="50%"><img src="assets/bench-v1-k1-125002.gif" width="100%" alt="Single agent fails on dev layout 125002" /></td>
    <td width="50%"><img src="assets/bench-v1-dm3nav-k2-125002.gif" width="100%" alt="Two robots with DM3-Nav coordination succeed on dev layout 125002" /></td>
  </tr>
  <tr>
    <td><sub><b>Figure 4a. Single Agent (K=1)</b>, dev layout 125002: explores the wrong rooms and stops at the clearance guard without declaring; failure.</sub></td>
    <td><sub><b>Figure 4b. DM³-Nav (K=2)</b>, same layout and instruction: robot 0 finds the red ball and stops; success, SPL 65.6, MSPL 62.5. DM³-Nav's median-MSPL dev episode, replayed from the logged poses (<code>python -m microduck_qwen.team_replay</code>), 8× speed.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/bench-v1-heldout-k1-130026.gif" width="100%" alt="Single agent fails on held-out layout 130026" /></td>
    <td width="50%"><img src="assets/bench-v1-heldout-semexp-k4-130026.gif" width="100%" alt="Four robots with Multi-SemExp coordination succeed on held-out layout 130026" /></td>
  </tr>
  <tr>
    <td><sub><b>Figure 4c. Single Agent (K=1)</b>, held-out layout 130026: the search ends before the robot reaches the green ball's room; failure.</sub></td>
    <td><sub><b>Figure 4d. Multi-SemExp (K=4)</b>, the held-out configuration with the highest SR, same layout and instruction: robot 3 finds the green ball and stops; success, SPL 55.8, MSPL 49.1. Its median-MSPL held-out episode, replayed from the logged poses, 12× speed.</sub></td>
  </tr>
</table>

**Table 3. CoVer-Nav main table: multi-robot ObjectNav on HM3D v0.2 val, 2 robots** (the paper's main comparison). Success: STOP within 0.2 m of a goal view point, the distance of the official multi-robot rows. † numbers cited from the papers; the other rows are our runs with the same frozen Qwen3-VL-4B in place of each method's VLM.

| Type | Method | VLM | SR (%) ↑ | SPL (%) ↑ | SR@0.1 m (%) ↑ | DTG (m) ↓ | Wrong stops (%) ↓ | Timeouts (%) ↓ | VLM calls / episode | Episodes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical / learning | Greedy † [1] | – | 61.1 | 32.8 | – | 2.24§ | – | – | 0 | 1000 |
| | Cost-Utility † [2] | – | 62.5 | 32.3 | – | 2.03§ | – | – | 0 | 1000 |
| | Random Sampling † [3] | – | 63.6 | 33.6 | – | 2.05§ | – | – | 0 | 1000 |
| | Multi-SemExp † [4] | – | 61.2 | 32.7 | – | 2.23§ | – | – | 0 | 1000 |
| VLM-based | Co-NavGPT † [3] | GPT-3.5 / GPT-4o | 66.1 / 66.6 | 33.1 / 36.8 | – | – / 1.68§ | – | – | – | 1000 |
| | Co-NavGPT [3] (re-run) | Qwen3-VL-4B | 65.8 | 31.3 | 41.1 | 1.74 | 19.0 | 15.2 | 5.0 | 1000 |
| | MCoCoNav † [5] | GLM-4V-9B | 71.6\* | 38.7\* | – | – | – | – | – | 1000 |
| | MCoCoNav [5] (re-run) | Qwen3-VL-4B | 65.0 | 33.5 | 40.0 | 1.84 | 22.0 | 13.0 | 53.7 | 100‡ |
| | DM³-Nav † [6] | own | **74.6** | 38.2 | – | – | – | – | – | 1000 |
| Ours | **CoVer-Nav (Ours)** | Qwen3-VL-4B | - | - | - | - | - | - | - | 1000 |

<sub>Wrong stops: episodes that end with STOP before the step limit outside the success region (Co-NavGPT: median 2.6 m from the goal; in the 91 episodes with detection logs, 10 of 16 wrong stops followed a false detection). Timeouts: no STOP within 500 steps. Co-NavGPT re-run: 95% interval of SR ±2.9, SPL [29.5, 33.3]; its official GPT-3.5 row is within ±3 SR, the agreement we required before running other methods. \*MCoCoNav's own success measure (the first robot that finds the goal decides, by its predicted and ground-truth semantic maps; straight-line SPL) is not habitat's SUCCESS / SPL; our re-run records both (by its own measure: 73.0 / 38.9). ‡MCoCoNav is run on a 100-episode subset stratified by goal category (`experiments/habitat/subsets/val-100-seed0.txt`) because of its cost (20.0 min per episode there, Co-NavGPT 3.6 min), with its own code and perception (34 episodes on Kaggle, 66 on Colab), so its row is not directly comparable with the 1000-episode rows. Co-NavGPT on the same 100 episodes: 71.0 / 33.0 (SR / SPL) in a separate Kaggle run and 63.0 / 29.3 in the Colab re-run above, so the two runs of one method differ by more than the two methods do. MCoCoNav (95% interval of SR 55.3–73.6) against the Kaggle run: SR difference −6.0, exact McNemar p = 0.41, not significant. Per-episode records of the subset runs: [experiments/habitat/results](experiments/habitat/results/README.md). §DTG (distance to the goal when the episode ends) from Co-NavGPT v3 Table I [3], which reports it for these rows only (unit not stated there; metres in habitat); MCoCoNav and DM³-Nav report SR / SPL only. VLM calls are 0 for the methods without a VLM. With ground-truth semantics instead of a detector the papers report much higher numbers (SR / SPL: Co-NavGPT 75.7 / 44.8, MCoCoNav 87.2 / 46.4, DM³-Nav 89.9 / 52.8); every row here uses predicted semantics. DM³-Nav is cited with its detector difference noted. Status: all baseline rows are filled; a first version of CoVer-Nav did not beat Co-NavGPT on the 100-episode subset (Kaggle runs: SR 63.0 / SPL 28.5 against 71.0 / 33.0, exact McNemar p = 0.17), and a preregistered pilot on train scenes did not support a multi-robot verification claim ([PILOT-SIGNALS.md §9](experiments/PILOT-SIGNALS.md)); the method is being redesigned, so its row stays empty. Plan and checks: [experiments/PLAN-OURS-MULTI.md](experiments/PLAN-OURS-MULTI.md).</sub>

<sub>[1] Yamauchi, *Frontier-based exploration using multiple robots*, Agents 1998. [2] Burgard et al., *Coordinated multi-robot exploration*, IEEE T-RO 2005. [3] Yu et al., *Co-NavGPT: Multi-robot cooperative visual semantic navigation using vision language models*, arXiv 2023. [4] Chaplot et al., *Object goal navigation using goal-oriented semantic exploration*, NeurIPS 2020 (multi-robot variant as in [3]). [5] Shen et al., *Enhancing multi-robot semantic navigation through multimodal chain-of-thought score collaboration*, AAAI 2025. [6] *DM³-Nav: Decentralized multi-agent multimodal multi-object semantic navigation*, arXiv 2026. [7] Yokoyama et al., *VLFM: Vision-language frontier maps for zero-shot semantic navigation*, ICRA 2024. [8] *HM3D-M3: A benchmark for multi-agent, multi-modal, multi-object goal navigation*, arXiv 2026.</sub>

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
