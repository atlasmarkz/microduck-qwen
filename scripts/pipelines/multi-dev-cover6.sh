#!/usr/bin/env bash
# CoVer-Nav development round 6 (development seeds only): does B1 (negative-evidence frontier value,
# MICRODUCK_COVER_GAIN) help on layouts nobody has looked at? 20 new layouts from 125050, K = 2:
# CoVer-Nav (a) and CoVer-Nav (a + B1). B2 (MICRODUCK_COVER_PERSIST) is off in both: it never freed a stuck duck in
# round 5. Decision rule, fixed before the run (FAILURE-ANALYSIS-3x3.md section 8): B1 stays in CoVer-Nav if, on
# these 20 layouts, (a + B1) has at least as many successes as (a) and a higher mean MSPL; otherwise it is dropped.
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1 MICRODUCK_COVER_PERSIST=0
run() {  # root seed name arm [ENV=VALUE ...]
  root=$1 seed=$2 name=$3 arm=$4; shift 4
  out="$root/$name-k2"
  if [ -f "$out/DONE" ]; then return; fi
  [ -d "$out" ] && mv "$out" "$out-partial-$(date +%s)"
  env "$@" "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm "$arm" --seeds "$seed" --count 20 \
    --world $WORLD --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) $out exit $status"
}
root=runs/multi-dev/dev6-${WORLD// /x}
mkdir -p "$root"
run "$root" 125050 cover_nav-a cover_nav MICRODUCK_COVER_GAIN=0
run "$root" 125050 cover_nav-b1 cover_nav MICRODUCK_COVER_GAIN=1
"$PY" -X utf8 -m microduck_qwen.team_score "$root"/*-k2 --out "$root/scores.jsonl"
echo "MULTI DEV COVER6 DONE"
