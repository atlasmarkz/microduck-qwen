# Per-episode records of the HM3D v0.2 runs (2 robots, Qwen3-VL-4B)

One JSON line per episode. Success is habitat's, within 0.2 m of a goal view point.

| Folder | Run | Platform | Episodes | SR / SPL (%) | Wrong stops / timeouts |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `val100-conavgpt` | Co-NavGPT, `subsets/val-100-seed0.txt` | Kaggle | 100 | 71.0 / 33.0 | 20 / 9 |
| `val100-mcoconav` | MCoCoNav, same episodes | Kaggle 34, Colab 66 | 100 | 65.0 / 33.5 | 22 / 13 |
| `val100-cover-v1` | CoVer-Nav v1 (uncalibrated defaults), same episodes | Kaggle | 100 | 63.0 / 28.5 | 15 / 22 |
| `pilot-dev320` | Co-NavGPT on train scenes, signal pilot | Colab | 320 | 66.9 / 31.4 | 46 / 60 |

Paired comparison of two folders, from the repository root:

```bash
python experiments/habitat/compare_paired.py experiments/habitat/results/val100-mcoconav -- experiments/habitat/results/val100-conavgpt
```

`pilot-signals-report.md` is the full output of `analyze_signals.py` for [PILOT-SIGNALS.md](../../PILOT-SIGNALS.md). The
per-detection records, VLM scores and image crops it needs are not in the repository, and neither are the 1000-episode
Co-NavGPT records; the goal objects' sizes and positions were removed from `pilot-dev320`.
