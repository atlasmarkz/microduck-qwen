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
groups=$(python3 - "$data" "$P" "$repo/experiments/habitat" "$@" <<'PY'
import gzip, json, os, sys
from pathlib import Path
data, P, here, wanted = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
sys.path.insert(0, here)
import episode_filter
# a subset (CONAV_ONLY) or a resume (CONAV_SKIP_DONE), see episode_filter.py: only the episodes the run will play are
# counted, and scenes with none are dropped, so the groups balance the actual work
only = episode_filter.keys(os.environ["CONAV_ONLY"]) if os.environ.get("CONAV_ONLY") else None
done = episode_filter.keys(os.environ["CONAV_SKIP_DONE"]) if os.environ.get("CONAV_SKIP_DONE") else set()
# habitat-lab renumbers episodes by their index in the scene file (the raw episode_id values repeat), and that index is
# the episode_id the hooks record, so the index is what is matched here
def plays(e, i):
    k = f"{os.path.basename(e['scene_id'])}/{i}"
    return k not in done and (only is None or k in only)
counts = {f.name[:-8]: sum(1 for i, e in enumerate(json.load(gzip.open(f))["episodes"]) if plays(e, i))
          for f in sorted((data / "content").glob("*.json.gz"))}
counts = {s: n for s, n in counts.items() if n}
if wanted:
    counts = {s: counts[s] for s in wanted if s in counts}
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
