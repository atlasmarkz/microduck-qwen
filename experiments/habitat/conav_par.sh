#!/usr/bin/env bash
# Run one Co-NavGPT2 (or MCoCoNav: CONAV_PLANNER=mcoconav) configuration over a whole split with P parallel processes (one shared Qwen server):
#
#   CONAV_PLANNER=vlm bash experiments/habitat/conav_par.sh OUT_DIR NUM_AGENTS SPLIT P [SCENE ...]
#
# The split's scenes (or the SCENE arguments) are divided into P groups with balanced episode counts (largest first,
# each to the lightest group); process i runs group i into OUT_DIR/part-i (episodes.jsonl, log). Each process is
# Co-NavGPT2's sequential main.py, so per-episode behaviour does not depend on P; P only changes throughput.
set -u
out=$1; agents=$2; split=$3; P=$4; shift 4
repo=$(cd "$(dirname "$0")/../.." && pwd)
data=/content/data/datasets/objectnav/hm3d/v2/$split
mkdir -p "$out"
groups=$(python3 - "$data" "$P" "$@" <<'PY'
import gzip, json, sys
from pathlib import Path
data, P, wanted = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
counts = {f.name[:-8]: len(json.load(gzip.open(f))["episodes"]) for f in sorted((data / "content").glob("*.json.gz"))}
if wanted:
    counts = {s: counts[s] for s in wanted}
bins = [[0, []] for _ in range(P)]
for scene, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
    b = min(bins, key=lambda b: b[0]); b[0] += n; b[1].append(scene)
for n, scenes in bins:
    print(n, ",".join(scenes))
PY
)
echo "$groups" > "$out/groups.txt"
# start the shared Qwen server once, before the processes (conav_run.sh would otherwise race to start it)
case "${CONAV_PLANNER:-vlm}" in vlm|cover|mcoconav) needs_qwen=1 ;; *) needs_qwen=0 ;; esac
if [ $needs_qwen = 1 ] && ! curl -sf -o /dev/null --max-time 10 http://127.0.0.1:8000/health; then
  (cd "$repo" && nohup python3 -u experiments/habitat/qwen_openai_server.py --port 8000 > /content/qwen-server.log 2>&1 &)
  for _ in $(seq 1 120); do grep -q "QWEN SERVER READY" /content/qwen-server.log 2>/dev/null && break; sleep 5; done
fi
# MCoCoNav has its own codebase and runner (mcoco_run.sh, same interface)
runner=conav_run.sh; [ "${CONAV_PLANNER:-vlm}" = mcoconav ] && runner=mcoco_run.sh
i=0
while read -r n scenes; do
  [ -z "$scenes" ] && continue
  CONAV_SCENES="$scenes" bash "$repo/experiments/habitat/$runner" "$out/part-$i" "$agents" \
    "multi_objectnav_hm3d_$split.yaml" > "$out/part-$i.log" 2>&1 &
  echo "part-$i: $n episodes, scenes $scenes"
  i=$((i + 1))
  sleep 20   # stagger start-up (model loading)
done <<< "$groups"
wait
echo "CONAV PAR DONE $(date +%T)"
