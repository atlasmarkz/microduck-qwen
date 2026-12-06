#!/usr/bin/env bash
# CoVer-Nav development round 3 (development seeds only): 10 more new layouts from 125020, K = 2, on the same layouts:
# Cost-Utility (the best baseline on the selection set), CoVer-Nav, CoVer-Nav without the spacing term.
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}
root=runs/multi-dev/dev3-${WORLD// /x}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1
mkdir -p "$root"
for entry in "cost_utility cost_utility 1.0" "multi_semexp multi_semexp 1.0" "cover_nav cover_nav 1.0" "cover_nav-nospacing cover_nav 0"; do
  set -- $entry
  out="$root/$1-k2"
  if [ -f "$out/DONE" ]; then continue; fi
  [ -d "$out" ] && mv "$out" "$out-partial-$(date +%s)"
  MICRODUCK_COVER_SPACING=$3 "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm "$2" --seeds 125020 --count 10 \
    --world $WORLD --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) $1-k2 exit $status"
done
"$PY" -X utf8 -m microduck_qwen.team_score "$root"/*-k2 --out "$root/scores.jsonl"
echo "MULTI DEV COVER3 DONE"
