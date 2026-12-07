#!/usr/bin/env bash
# CoVer-Nav development round 5 (development seeds only): (b) shared negative evidence in frontier value
# (MICRODUCK_COVER_GAIN) and no early stop while the team map has frontiers (MICRODUCK_COVER_PERSIST), on top of
# round 4's one-approacher rule.
# 1) smoke: CoVer-Nav on 125026, where one duck ended at 128 s with 7 frontiers left and the team never saw the ball;
# 2) CoVer-Nav (a+b) on the round-3/4 layouts 125020-125039, against round 4's CoVer-Nav (a) there;
# 3) 10 new layouts from 125040, K = 2: Cost-Utility, Multi-SemExp, CoVer-Nav (a) (GAIN=0 PERSIST=0), CoVer-Nav (a+b).
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1
smoke=runs/multi-dev/cover5-smoke
rm -rf "$smoke"
"$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm cover_nav --seeds 125026 --count 1 --world $WORLD \
  --output "$smoke" --port "$PORT" > "$smoke.log" 2>&1
echo "$(date +%H:%M) cover5 smoke exit $?"
grep -q '"arm": "cover_nav"' "$smoke/seed-125026/team/team.json" 2>/dev/null || { echo "SMOKE FAILED"; exit 1; }

run() {  # root seed name arm [ENV=VALUE ...]
  root=$1 seed=$2 name=$3 arm=$4; shift 4
  out="$root/$name-k2"
  if [ -f "$out/DONE" ]; then return; fi
  [ -d "$out" ] && mv "$out" "$out-partial-$(date +%s)"
  env "$@" "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm "$arm" --seeds "$seed" --count 10 \
    --world $WORLD --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) $out exit $status"
}
dev3=runs/multi-dev/dev3-${WORLD// /x}
dev4=runs/multi-dev/dev4-${WORLD// /x}
run "$dev3" 125020 cover_nav-b cover_nav
run "$dev4" 125030 cover_nav-b cover_nav
"$PY" -X utf8 -m microduck_qwen.team_score "$dev3"/*-k2 --out "$dev3/scores.jsonl"
"$PY" -X utf8 -m microduck_qwen.team_score "$dev4"/*-k2 --out "$dev4/scores.jsonl"
root=runs/multi-dev/dev5-${WORLD// /x}
mkdir -p "$root"
run "$root" 125040 cost_utility cost_utility
run "$root" 125040 multi_semexp multi_semexp
run "$root" 125040 cover_nav-a cover_nav MICRODUCK_COVER_GAIN=0 MICRODUCK_COVER_PERSIST=0
run "$root" 125040 cover_nav cover_nav
"$PY" -X utf8 -m microduck_qwen.team_score "$root"/*-k2 --out "$root/scores.jsonl"
echo "MULTI DEV COVER5 DONE"
