# Results archive

Moved out of the README on 2026-12-08 (citations [n] refer to the reference list in the README), when the README was reduced to its three main tables (single-robot and
multi-robot MuJoCo benchmark-v1, and the CoVer-Nav paper table on HM3D). Nothing here is deleted; the tables below are
the project's earlier progress table and its earlier, non-standard metrics, kept for reference.

## Habitat benchmark progress table (HM3D v0.2), as of 2026-12-08

*Snapshot, not updated. Since then the MCoCoNav re-run has finished (100-episode subset) and a first CoVer-Nav version has been run; current numbers are in Table 3 of the [README](../README.md).*

**Habitat benchmarks (HM3D v0.2)** — HM3D access granted; success within 0.2 m of a goal view point, as in the official multi-robot rows (at 0.1 m Co-NavGPT gives 41.1 / 19.0).

| Benchmark | Task | Robots | SR (%) ↑ | SPL (%) ↑ | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| HM3D ObjectNav v2 (val) | ObjectNav | 1 | - | - | planned |
| HM3D-OVON (val) | Open-vocabulary ObjectNav | 1 | - | - | planned |
| Multi-robot ObjectNav on HM3D v0.2: Co-NavGPT [3], re-run with Qwen3-VL-4B (val, 1000 episodes) | ObjectNav | 2 | 65.8 | 31.3 | done; official GPT-3.5 row 66.1 / 33.1 |
| Multi-robot ObjectNav on HM3D v0.2: MCoCoNav [5], re-run with Qwen3-VL-4B | ObjectNav | 2 | - | - | smoke test passed (5 episodes, 32 min each); 100-episode matched subset queued on Kaggle |
| Multi-robot ObjectNav on HM3D v0.2: **CoVer-Nav (Ours)** | ObjectNav | 2 | - | - | planned |
| HM3D-M3 (val) [8] | Multi-object, multi-modal goals | 2–4 | - | - | planned |

### Single-Robot Control & Termination Ablation

Evaluated across 80 instructions on 16 procedural 2×2 layouts using ground-truth MuJoCo state scoring (target ≤ 37.5 cm, return ≤ 17.5 cm, zero contacts). Full records: [experiments/lang-v1/summary.md](../experiments/lang-v1/summary.md) · [docs/improvement-evidence.md](improvement-evidence.md).

| Method | Approach & Return | Fixed Move | Cross-Room Search | Overall |
| :--- | :---: | :---: | :---: | :---: |
| Primitive-ZS | 0/16 | 0/16 | 0/48 | 0/80 |
| Skill-ZS | 0/16 | 0/16 | 25/48 | 25/80 |
| Skill-ZS + TR\* | **16/16** | **16/16** | **45/48** | **77/80** |
| Skill-FT | **16/16** | **16/16** | 41/48 | 73/80 |

<sub>\*Termination rules were derived from failures on these layouts (descriptive; vs. LoRA McNemar <i>p</i> = 0.219). In a separate paired causal test on <b>32 unseen layouts</b> with the adapter held fixed, enabling move-completion feedback raised 20 cm move completion from <b>26/32 to 32/32</b> (exact McNemar <i>p</i> = 0.031).</sub>

### Multi-MicroDuck Cooperative Search Benchmark (58 Episodes)

Evaluated on fresh unseen seed ranges disjoint from all single-robot splits (`99500–99509` in 2×2, 95 s cap; `99600–99605` in 3×3, 115 s cap). All robots spawn inside `start_room` and search for the unique missing ball colour absent from `start_room`. Full data & runner: [experiments/multi-duck-v1/summary.md](../experiments/multi-duck-v1/summary.md) · [results.json](../experiments/multi-duck-v1/results.json).

<p align="center">
  <img src="../assets/multi-duck-benchmark.png" width="100%" alt="58-episode multi-MicroDuck cooperative search benchmark results across 2x2 coordination and 3x3 scaling" />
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

