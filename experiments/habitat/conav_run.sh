#!/usr/bin/env bash
# Run Co-NavGPT2 (fetched by conav_setup.sh) with the local Qwen3-VL-4B server in place of GPT-4o.
#
#   bash experiments/habitat/conav_run.sh OUT_DIR NUM_AGENTS TASK_CONFIG [extra main.py args]
#
# TASK_CONFIG: a file name under experiments/habitat/conav_configs/ (copied into Co-NavGPT2/configs/) or one of
# Co-NavGPT2's own configs. The Qwen server is started once and reused (port 8000).
set -u
out=$1; agents=$2; task=$3; shift 3
repo=$(cd "$(dirname "$0")/../.." && pwd)
cp -f "$repo"/experiments/habitat/conav_configs/*.yaml /content/Co-NavGPT2/configs/ 2>/dev/null || true
if ! curl -s -o /dev/null -X POST http://127.0.0.1:8000/v1/chat/completions -d '{}' ; then
  (cd "$repo" && nohup python3 -u experiments/habitat/qwen_openai_server.py --port 8000 > /content/qwen-server.log 2>&1 &)
  for _ in $(seq 1 120); do grep -q "QWEN SERVER READY" /content/qwen-server.log 2>/dev/null && break; sleep 5; done
fi
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local CONAV_VLM_MODEL=qwen3-vl-4b-instruct
cd /content/Co-NavGPT2
/content/mamba/envs/conav/bin/python -u main.py -d "$out" --num_agents "$agents" --task_config "$task" "$@"
