# Multi-SemExp global policy, 3×3 worlds (`semexp-v3`)

SemExp-style learned global policy (Chaplot et al., NeurIPS 2020) used as the **Multi-SemExp** baseline of the
MicroDuck-Qwen multi-robot benchmark in 3×3-room (house-scale) worlds (multi-robot variant as in Co-NavGPT): every
robot runs this policy on the team's shared top-down map and goes to the reachable frontier nearest to its long-term goal.

- Code: `microduck_qwen/semexp.py` and `microduck_qwen/coordination.py` (`MultiSemExp`) in
  https://github.com/atlasmarkz/microduck-qwen ; set `MICRODUCK_WORLD=3x3`.
- Input: 4 × 72 × 72 start-centred map window (±10.8 m at 0.3 m, covering every room from any start room): obstacles,
  explored, own position, own trajectory. Output: a long-term goal on a 12 × 12 grid (+ value head). 776k parameters.
- Training: PPO (clip 0.2, GAE 0.95, γ 0.99, 4 epochs), 1500 updates × 32 environment processes × 8 global steps
  (~45k episodes, 30 global steps max) on 2-D renditions of training layouts 124000–124999 in 3×3 rooms; reward =
  geodesic progress to the target + 2.5 when it is seen. `policy.pt` = the final update (1500), as for `semexp-v2`.
- Check (`dev-check.jsonl`) on 80 dev layouts from 125020, 3 runs each, goals sampled as SemExp does at test time:
  6.76 global steps to the first sighting vs. 10.60 for random goals (paired difference −3.83, 95% layout-bootstrap
  CI [−5.48, −2.26]); target seen in 95.0% vs. 85.8%.
- `training_log.json`: training curve and periodic greedy dev checks.

```python
import os; os.environ["MICRODUCK_WORLD"] = "3x3"
from microduck_qwen.semexp import load_policy
net = load_policy("semexp-v3/policy.pt")
```

Simulation-only research artefact; MIT license as the code.
