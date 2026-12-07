#!/usr/bin/env bash
# Run MCoCoNav (fetched and patched by mcoco_setup.sh) with the local Qwen3-VL-4B server in place of GLM-4V-9B.
#
#   bash experiments/habitat/mcoco_run.sh OUT_DIR NUM_AGENTS TASK_CONFIG [extra main.py args]
#
# Same interface as conav_run.sh, so conav_par.sh runs either (CONAV_PLANNER=mcoconav selects this one). TASK_CONFIG is
# multi_objectnav_hm3d_<split>.yaml: generated from MCoCoNav's own task config for NUM_AGENTS (2: multi_objectnav_hm3d,
# 1: _1agent, 3: _3agents) with only DATASET.SPLIT changed, plus CONTENT_SCENES when CONAV_SCENES is set. MCoCoNav's
# own settings stay (sliding off, depth 0.5-5 m, success at 0.2 m, 500 steps). The Qwen server is started once
# (port 8000) if it is not running.
set -u
out=$1; agents=$2; task=$3; shift 3
repo=$(cd "$(dirname "$0")/../.." && pwd)
split=${task#multi_objectnav_hm3d_}; split=${split%.yaml}
cfgdir=/content/MCoCoNav/envs/habitat/configs/tasks
case $agents in 1) base=multi_objectnav_hm3d_1agent ;; 3) base=multi_objectnav_hm3d_3agents ;; *) base=multi_objectnav_hm3d ;; esac
if ! curl -sf -o /dev/null --max-time 10 http://127.0.0.1:8000/health; then
  (cd "$repo" && nohup python3 -u experiments/habitat/qwen_openai_server.py --port 8000 > /content/qwen-server.log 2>&1 &)
  for _ in $(seq 1 120); do grep -q "QWEN SERVER READY" /content/qwen-server.log 2>/dev/null && break; sleep 5; done
fi
mkdir -p "$out"
# the name must keep "objectnav_hm3d": MCoCoNav branches on that substring of --task_config (HM3D category map, GT agent)
variant="multi_objectnav_hm3d_run$(echo "$out" | tr '/' '_').yaml"
sed "s/^  SPLIT: val$/  SPLIT: $split/" "$cfgdir/$base.yaml" > "$cfgdir/$variant"
grep -q "^  SPLIT: $split$" "$cfgdir/$variant" || { echo "split not set in $variant"; exit 1; }
if [ -n "${CONAV_SCENES:-}" ]; then
  list=$(echo "$CONAV_SCENES" | sed 's/[^,][^,]*/"&"/g')
  sed -i "/^  SPLIT: /a\  CONTENT_SCENES: [$list]" "$cfgdir/$variant"
fi
export PYTHONPATH="$repo/experiments/habitat${PYTHONPATH:+:$PYTHONPATH}" CONAV_EPISODE_LOG="$out/episodes.jsonl" \
  CONAV_NUM_AGENTS="$agents" CONAV_PLANNER=mcoconav
cd /content/MCoCoNav
mkdir -p img   # img/legend.png is written at start-up (not in MCoCoNav's repository)
/content/mamba/envs/mcoco/bin/python -u main.py -d "$out/mcoconav" --num_agents "$agents" --task_config "tasks/$variant" \
  --base_url http://127.0.0.1:8000 --yolo_weights jameslahm/yolov10m "$@"
