#!/usr/bin/env bash
# PROTOCOL-MULTI section 4: method selection for K = 3/4. Every K = 2 method on the first 10 valid development layouts
# (from seed 125000), plus the K = 1 reference on the same layouts. Frozen Qwen + termination rules in every method.
# Resumable: a finished method leaves DONE in its output directory and is skipped on the next start.
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}   # rooms (classic house scale); the 2x2 pilot ran with WORLD="2 2" ROOT=runs/multi-dev/select
root=${ROOT:-runs/multi-dev/select-${WORLD// /x}}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1
mkdir -p "$root"
runs=("1 independent" "2 independent" "2 greedy" "2 cost_utility" "2 random" "2 multi_semexp"
      "2 conavgpt" "2 mcoconav" "2 dm3nav" "2 vlfm")
for entry in "${runs[@]}"; do
  set -- $entry
  out="$root/$2-k$1"
  if [ -f "$out/DONE" ]; then continue; fi
  if [ -d "$out" ]; then mv "$out" "$out-partial-$(date +%s)"; fi
  "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks "$1" --arm "$2" --seeds 125000 --count 10 --world $WORLD \
    --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) $2-k$1 exit $status"
done
echo "MULTI DEV SELECT DONE"
