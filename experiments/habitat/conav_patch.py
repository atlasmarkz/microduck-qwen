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
        # weak-evidence diagnostic (CONAV_WEAK=1): all boxes of the frame, before the confidence cut (reads only)
        ("        detections = self.obj_det_seg.detect(image) \n",
         "        detections = self.obj_det_seg.detect(image) \n"
         "        __import__('conav_hooks').raw_detections(self, detections, depth, camera_matrix_T)\n"),
        # CoVer-Nav negative evidence: each robot's current point cloud in the shared frame (no-op for other planners)
        ("        full_scene_pcd.transform(camera_matrix_T)\n",
         "        full_scene_pcd.transform(camera_matrix_T)\n"
         "        __import__('conav_hooks').frame_observed(self, full_scene_pcd)\n"),
    ],
    "main.py": [
        ("from utils import chat_utils\n", "from utils import chat_utils\nimport conav_hooks\n"),
        ("        observations = env.reset()\n",
         "        observations = env.reset()\n        conav_hooks.episode_start(env)\n"),
        # resuming an interrupted run: episodes listed in CONAV_SKIP_DONE are reset past (counted, not run); placed after
        # episode_start (which only seeds and indexes the goals) so the patch above stays a substring and both are idempotent
        ("        conav_hooks.episode_start(env)\n",
         "        conav_hooks.episode_start(env)\n"
         "        if conav_hooks.skip_done(env):\n            count_episodes += 1\n            continue\n"),
        # CoVer-Nav (CONAV_PLANNER=cover) replaces the frontier assignment block and sets each robot's goal every step
        ("            if (agent[0].l_step % args.num_local_steps == args.num_local_steps - 1 or agent[0].l_step == 0)"
         " and not found_goal:\n",
         "            if conav_hooks.MODE != 'cover' and (agent[0].l_step % args.num_local_steps == "
         "args.num_local_steps - 1 or agent[0].l_step == 0) and not found_goal:\n"),
        ("            goal_map = []\n",
         "            if conav_hooks.MODE == 'cover':\n"
         "                goal_points[:] = conav_hooks.cover_step(agent, obstacle_map, explored_map, top_view_map, "
         "map_process, pose_pred)\n"
         "            goal_map = []\n"),
        ("goal_frontiers = chat_utils.chat_with_gpt4v(message)",
         "goal_frontiers = conav_hooks.assign(message, chat_utils.chat_with_gpt4v, target_score, target_point_list, "
         "agent, obstacle_map, num_agents)"),
        # signal pilot (CONAV_DET=1): which robot stopped, on what, and when each robot first set found_goal (reads only)
        ("            observations = env.step(actions)\n",
         "            conav_hooks.actions_taken(agent, actions)\n            observations = env.step(actions)\n"),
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
