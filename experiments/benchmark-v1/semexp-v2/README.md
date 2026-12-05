# Multi-SemExp global policy, 2×2 worlds (`semexp-v2`)

SemExp-style learned global policy (Chaplot et al., NeurIPS 2020) used as the **Multi-SemExp** baseline of the
MicroDuck-Qwen multi-robot benchmark (multi-robot variant as in Co-NavGPT): every robot runs this policy on the team's
shared top-down map and goes to the reachable frontier nearest to the long-term goal it outputs.

- Code: `microduck_qwen/semexp.py` (environment, network, PPO) and `microduck_qwen/coordination.py` (`MultiSemExp`) in
  https://github.com/atlasmarkz/microduck-qwen
- Input: 4 × 72 × 72 start-centred map window (±7.2 m at 0.2 m): obstacles, explored, own position, own trajectory.
  Output: a long-term goal on a 12 × 12 grid over the window (+ value head). 776k parameters.
- Training: PPO (clip 0.2, GAE 0.95, γ 0.99, 4 epochs), 1500 updates × 32 environment processes × 8 global steps
  (~115k episodes) on 2-D renditions of training layouts 124000–124999 (2×2 rooms); reward = geodesic progress to the
  target + 2.5 when it is seen. `policy.pt` = update 1500 (best greedy check on dev layouts 125000–125019).
- Check on unused dev layouts 125020–125099 (2-D): goals sampled from the policy, as SemExp does at test time, see the
  target in 80/80 layouts in 3.2 global steps on average, vs. random goals 95% in 5.0; greedy argmax goals loop (91%, 4.0).
- `training_log.json`: training curve and periodic dev checks.

```python
from microduck_qwen.semexp import load_policy
net = load_policy("semexp-v2/policy.pt")   # MICRODUCK_WORLD=2x2 (default)
```

For 3×3 worlds use `semexp-v3` (±10.8 m window). Simulation-only research artefact; MIT license as the code.
