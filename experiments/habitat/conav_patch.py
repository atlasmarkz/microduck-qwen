"""Install-time patches to the fetched Co-NavGPT2 checkout (their code is not stored in this repository).

    python experiments/habitat/conav_patch.py /content/Co-NavGPT2

Every patch replaces one exact anchor and fails loudly if the anchor is missing, so a different upstream commit cannot
be patched silently. Patches: no cv2 windows (headless VM); VLM model name from CONAV_VLM_MODEL; the VLM request's
robot count from the run; frontier assignment and per-episode logging through experiments/habitat/conav_hooks.py;
the top-view z-buffer loop vectorised (conav_hooks.top_view_update, identical result, speed only); detection
labelling and the oracle-verification switch (conav_hooks.keep_detection / episode_start). Patches are applied one by
one and idempotently, so re-running on an already patched checkout applies only the patches added since.
"""

import sys
from pathlib import Path

root = Path(sys.argv[1])
PATCHES = {
    "utils/chat_utils.py": [
        ('        cv2.imshow("candidate_{}".format(i), opencv_image)\n        cv2.waitKey(1)\n', ""),
        ('        cv2.imshow("map_with_pose_"+str(i), transform_rgb_bgr(np.asarray(map_with_pose)))\n        cv2.waitKey(1)\n', ""),
        ("model='gpt-4o'", "model=__import__('os').environ.get('CONAV_VLM_MODEL', 'gpt-4o')"),
        ('"text": "two robots need to find a " + navigation_instruct,',
         '"text": __import__("conav_hooks").task_text(navigation_instruct),'),
    ],
    # speed only, identical maps: the per-point z-buffer loop was about half of each step's wall time
    "utils/explored_map_utils.py": [
        ("        for i in range(len(points_explored)):\n"
         "            if points_explored[i, 1] > self.z_buffer[exp_i_values[i], exp_j_values[i]]:\n"
         "                self.z_buffer[exp_i_values[i], exp_j_values[i]] = points_explored[i, 1]\n"
         "                self.top_view_map[exp_i_values[i], exp_j_values[i]] = (colors_explored[i] * 255).astype(np.uint8)\n",
         "        __import__('conav_hooks').top_view_update(self.z_buffer, self.top_view_map, points_explored, "
         "colors_explored, exp_i_values, exp_j_values)\n"),
    ],
    # detection labelling and the oracle-verification ceiling (conav_hooks.keep_detection; diagnostics only unless
    # CONAV_ORACLE_VERIFY=1)
    "agents/vlm_agents.py": [
        ("                self.object_pcd += camera_object_pcd\n",
         "                if __import__('conav_hooks').keep_detection(self, camera_object_pcd, "
         "float(detections.confidence[mask_idx]), detections.xyxy[mask_idx], image, depth, mask):\n"
         "                    self.object_pcd += camera_object_pcd\n"),
    ],
    "main.py": [
        ("from utils import chat_utils\n", "from utils import chat_utils\nimport conav_hooks\n"),
        ("        observations = env.reset()\n",
         "        observations = env.reset()\n        conav_hooks.episode_start(env)\n"),
        ("goal_frontiers = chat_utils.chat_with_gpt4v(message)",
         "goal_frontiers = conav_hooks.assign(message, chat_utils.chat_with_gpt4v, target_score, target_point_list, "
         "agent, obstacle_map, num_agents)"),
        ("        metrics = env.get_metrics()\n",
         "        metrics = env.get_metrics()\n        conav_hooks.episode_end(env, metrics, count_episodes, agent, args)\n"),
    ],
}

MARK = "# patched by microduck-qwen experiments/habitat/conav_patch.py" + chr(10)
for name, patches in PATCHES.items():
    path = root / name
    text = path.read_text(encoding="utf-8")
    applied = 0
    for old, new in patches:         # idempotent per patch: re-running applies only patches added since
        if new and new in text:      # already applied (checked first: some anchors are substrings of their patch)
            continue
        if old not in text:
            if not new:              # a removal that was already applied
                continue
            raise SystemExit(f"anchor not found in {name}: {old[:60]!r}")
        text = text.replace(old, new, 1)
        applied += 1
    if not text.startswith(MARK):
        text = MARK + text
    path.write_text(text, encoding="utf-8")
    print(f"{name}: {applied} patch(es) applied, {len(patches) - applied} already present")
