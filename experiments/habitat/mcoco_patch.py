"""Install-time patches to the fetched MCoCoNav checkout (their code is not stored in this repository).

    python experiments/habitat/mcoco_patch.py /content/MCoCoNav

As conav_patch.py: every patch replaces one exact anchor, fails loudly when the anchor is missing, and is idempotent.
The patches add bookkeeping only; MCoCoNav's perception, mapping, prompts, scoring and decisions are unchanged:
- one JSON record per episode through experiments/habitat/mcoco_hooks.py, with habitat's own metrics (success within
  0.2 m of a goal view point, SPL; the same measures as every other method here) and MCoCoNav's internal success / SPL
  (what its log reports: the goal class in both its predicted and its ground-truth-semantics map; straight-line SPL);
- the number of VLM calls (counted where its client posts to the server);
- a black first visualisation frame in place of None (a crash when a process's first episode has the toilet goal);
- per-episode deletion of its image dumps (it writes several PNGs per step whatever --print_images says, and
  --print_images also changes its map, so it is left at its default).
"""

import sys
from pathlib import Path

root = Path(sys.argv[1])
PATCHES = {
    "main.py": [
        ("from arguments import get_args\n", "from arguments import get_args\nimport mcoco_hooks\n"),
        ("    while count_episodes < num_episodes:\n        observations = env.reset()\n",
         "    while count_episodes < num_episodes:\n        observations = env.reset()\n"
         "        mcoco_hooks.episode_start(env)\n"),
        # subset / resume (episode_filter.py): skipped episodes are reset past, counted, not run; placed after
        # episode_start so that the anchor above stays unique when the patch is applied twice
        ("        mcoco_hooks.episode_start(env)\n",
         "        mcoco_hooks.episode_start(env)\n"
         "        if mcoco_hooks.skip(env):\n            count_episodes += 1\n            continue\n"),
        ("        logging.info(log)\n        fn = '{}/MCoCoNav_history.log'.format(log_dir)\n",
         "        logging.info(log)\n"
         "        mcoco_hooks.episode_end(env, agent, agent_GT, args, count_episodes, agg_metrics)\n"
         "        fn = '{}/MCoCoNav_history.log'.format(log_dir)\n"),
    ],
    # Visualisation only. mapping() returns before preprocessing at step 0 when the goal is category 3 (toilet), so an
    # agent whose first episode has that goal still has rgb_vis = None and act() crashes in _visualize (Kaggle
    # mcoco100a-2, 2026-12-08). Later episodes reuse the previous frame, which is why runs that do not start with a
    # toilet episode never crash. A black first frame; rgb_vis feeds no decision.
    "agents/vlm_agents.py": [
        ("            self.rgb_vis = None\n", "            self.rgb_vis = np.zeros((480, 640, 3), dtype=np.uint8)\n"),
    ],
    "agents/vlm_agents_gt.py": [
        ("            self.rgb_vis = None\n", "            self.rgb_vis = np.zeros((480, 640, 3), dtype=np.uint8)\n"),
    ],
    "src/vlm.py": [
        ('        response = requests.post(f"{self.base_url}/v1/chat/completions", json=data, stream=use_stream)\n',
         "        __import__('mcoco_hooks').vlm_call()\n"
         '        response = requests.post(f"{self.base_url}/v1/chat/completions", json=data, stream=use_stream)\n'),
    ],
}

MARK = "# patched by microduck-qwen experiments/habitat/mcoco_patch.py" + chr(10)
for name, patches in PATCHES.items():
    path = root / name
    text = path.read_text(encoding="utf-8")
    applied = 0
    for old, new in patches:
        if new in text:
            continue
        if text.count(old) != 1:
            raise SystemExit(f"anchor not found exactly once in {name}: {old[:60]!r}")
        text = text.replace(old, new, 1)
        applied += 1
    if not text.startswith(MARK):
        text = MARK + text
    path.write_text(text, encoding="utf-8")
    print(f"{name}: {applied} patch(es) applied, {len(patches) - applied} already present")
