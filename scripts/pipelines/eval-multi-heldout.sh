#!/usr/bin/env bash
# Multi-robot held-out runs of experiments/benchmark-v1/PROTOCOL-MULTI.md (frozen), baselines. One call = one repeat:
#
#   bash scripts/pipelines/eval-multi-heldout.sh REPEAT
#
# 32 layouts (130000-130031, all valid) in four groups of eight. Every K <= 2 method finishes a layout group before the
# next group starts, so slow drifts of the machine hit all methods alike; the K = 3/4 methods follow the same way.
# A finished group is skipped, so an interrupted repeat resumes by running the same command; an unfinished group is
# moved aside and redone from its start.
# Run from a checkout pinned to the frozen code (PROTOCOL-MULTI.md section 7): the script refuses other code.
# Output: runs/multi-heldout/rep<REPEAT>/<method>-k<K>-<group seed>/ plus meta-<start time>.json.
# Score (only after the whole repeat): python -m microduck_qwen.team_score runs/multi-heldout/rep1/*-k?-13???? --out ...
set -u
repeat=${1:?usage: eval-multi-heldout.sh REPEAT}
PY=${PY:-.venv/Scripts/python}
PORT=${PORT:-7931}
root="runs/multi-heldout/rep$repeat"
proto=experiments/benchmark-v1/PROTOCOL-MULTI
export MICRODUCK_TERMINATION=1 MICRODUCK_MAP_ESCAPE=0 MICRODUCK_LEGALITY=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(pwd -W 2>/dev/null || pwd)"   # this checkout's package, not the editable install's

actual=$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" $proto.md)
[ "$(cut -d' ' -f1 $proto.sha256)" = "$actual" ] || { echo "PROTOCOL-MULTI.md does not match its frozen hash"; exit 1; }
tree=$(git rev-parse HEAD:microduck_qwen)
grep -q "$tree" $proto.md || { echo "microduck_qwen tree $tree is not the frozen one"; exit 1; }
[ -z "$(git status --porcelain -- microduck_qwen experiments/benchmark-v1)" ] || { echo "code or protocol has local changes"; exit 1; }

mkdir -p "$root"
lock="$root/RUNNING"   # two copies at once would share the port, the GPU and the output
if [ -f "$lock" ] && kill -0 "$(cat "$lock")" 2>/dev/null; then echo "already running (pid $(cat "$lock"))"; exit 1; fi
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT

"$PY" - "$root/meta-$(date +%Y%m%dT%H%M%S).json" "$repeat" "$actual" "$tree" <<'PYEOF'
import datetime, hashlib, importlib.metadata as md, json, platform, subprocess, sys
from microduck_qwen.sim_native import DEFAULT_POLICY
def run(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except Exception as e: return f"unavailable: {e}"
sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
meta = {"repeat": int(sys.argv[2]), "protocol_sha256": sys.argv[3], "package_tree": sys.argv[4],
        "git_commit": run("git", "rev-parse", "HEAD"), "platform": platform.platform(), "python": platform.python_version(),
        "gpu": run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "walker_sha256": sha(DEFAULT_POLICY), "semexp_sha256": sha("experiments/benchmark-v1/semexp-v3/policy.pt"),
        "versions": {p: md.version(p) for p in ("torch", "transformers", "bitsandbytes", "mujoco", "numpy")},
        "started": datetime.datetime.now().isoformat(timespec="seconds")}
json.dump(meta, open(sys.argv[1], "w"), indent=2)
PYEOF

failed=0
run_block() {  # "K method" ...
  local seed entry out status k method
  for seed in 130000 130008 130016 130024; do
    for entry in "$@"; do
      read -r k method <<< "$entry"   # not `set --`: that would overwrite the list the next seed loops over
      out="$root/$method-k$k-$seed"
      [ -f "$out/DONE" ] && continue
      [ -d "$out" ] && mv "$out" "$root/partial-$method-k$k-$seed-$(date +%s)"
      "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks "$k" --arm "$method" --seeds "$seed" --count 8 --world 3 3 \
        --output "$out" --port "$PORT" > "$out.log" 2>&1
      status=$?
      if [ $status -eq 0 ]; then touch "$out/DONE"; else failed=$((failed + 1)); fi
      echo "$(date '+%m-%d %H:%M') $method-k$k-$seed exit $status"
    done
  done
}
run_block "1 independent" "2 independent" "2 greedy" "2 cost_utility" "2 random" "2 multi_semexp" \
          "2 conavgpt" "2 mcoconav" "2 dm3nav" "2 vlfm"
run_block "3 independent" "3 cost_utility" "3 multi_semexp" "4 independent" "4 cost_utility" "4 multi_semexp"
echo "MULTI HELD-OUT REPEAT $repeat: $(ls "$root"/*/DONE 2>/dev/null | wc -l)/64 groups done, $failed failed in this call"
