#!/usr/bin/env bash
# Run Co-NavGPT2 (fetched and patched by conav_setup.sh) with the local Qwen3-VL-4B server in place of GPT-4o.
#
#   bash experiments/habitat/conav_run.sh OUT_DIR NUM_AGENTS TASK_CONFIG [extra main.py args]
#
# TASK_CONFIG: one of Co-NavGPT2's configs, or multi_objectnav_hm3d_<split>.yaml, generated here from its
# multi_objectnav_hm3d.yaml with only DATASET.SPLIT changed (nothing of theirs is stored in this repository).
# The Qwen server is started once and reused (port 8000). Optional environment: CONAV_PLANNER, CONAV_SEED,
# CONAV_MAX_EPISODES (conav_hooks.py), CONAV_SCENES (below).
set -u
out=$1; agents=$2; task=$3; shift 3
repo=$(cd "$(dirname "$0")/../.." && pwd)
for split in val val_mini train dev; do
  sed "s/^  SPLIT: val$/  SPLIT: $split/" /content/Co-NavGPT2/configs/multi_objectnav_hm3d.yaml     > /content/Co-NavGPT2/configs/multi_objectnav_hm3d_$split.yaml
done
# the Qwen server only for the planners that call it (vlm, cover)
if { [ "${CONAV_PLANNER:-vlm}" = vlm ] || [ "${CONAV_PLANNER:-vlm}" = cover ]; } && ! curl -sf -o /dev/null --max-time 10 http://127.0.0.1:8000/health; then
  (cd "$repo" && nohup python3 -u experiments/habitat/qwen_openai_server.py --port 8000 > /content/qwen-server.log 2>&1 &)
  for _ in $(seq 1 120); do grep -q "QWEN SERVER READY" /content/qwen-server.log 2>/dev/null && break; sleep 5; done
fi
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local CONAV_VLM_MODEL=qwen3-vl-4b-instruct
# conav_hooks.py: CONAV_PLANNER = vlm (Co-NavGPT) | cover (CoVer-Nav, ours) | greedy | cost_utility | random; one JSON line per episode.
mkdir -p "$out"
export PYTHONPATH="$repo/experiments/habitat${PYTHONPATH:+:$PYTHONPATH}" CONAV_EPISODE_LOG="$out/episodes.jsonl"   CONAV_NUM_AGENTS="$agents" CONAV_PLANNER="${CONAV_PLANNER:-vlm}" CONAV_SEED="${CONAV_SEED:-0}"
# CONAV_DET=1: per-detection records and crops in OUT/detections (CoVer-Nav calibration data; train-derived splits only)
export CONAV_DET_DIR="${CONAV_DET:+$out/detections}"
# CONAV_WEAK=1: every step's pose, goal visibility and goal-class boxes from confidence 0.1 in OUT/weak (train split only)
export CONAV_WEAK_DIR="${CONAV_WEAK:+$out/weak}"
cd /content/Co-NavGPT2
# CONAV_SCENES="a,b,...": this process runs only those scenes (DATASET.CONTENT_SCENES; conav_par.sh splits a split's
# scenes across parallel processes this way). The config variant lives next to the output.
if [ -n "${CONAV_SCENES:-}" ]; then
  list=$(echo "$CONAV_SCENES" | sed 's/[^,][^,]*/"&"/g')
  variant="configs/run_$(echo "$out" | tr '/' '_').yaml"
  sed "/^  SPLIT: /a\  CONTENT_SCENES: [$list]" "configs/$task" > "$variant"
  task=$(basename "$variant")
fi
/content/mamba/envs/conav/bin/python -u main.py -d "$out" --num_agents "$agents" --task_config "$task" "$@"
