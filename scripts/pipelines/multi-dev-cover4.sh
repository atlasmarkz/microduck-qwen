#!/usr/bin/env bash
# CoVer-Nav development round 4 (development seeds only): the one-approacher rule (coordination.CoVerNav.may_approach).
# 1) smoke: CoVer-Nav on 125025, the round-3 layout where both ducks approached one ball and fell; stops on a crash;
# 2) CoVer-Nav (with the rule) on the round-3 layouts 125020-125029, against round 3's CoVer-Nav there (same layouts);
# 3) 10 new layouts from 125030, K = 2: Cost-Utility, Multi-SemExp, CoVer-Nav, CoVer-Nav without the rule
#    (MICRODUCK_COVER_YIELD=0, i.e. round 3's CoVer-Nav).
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1
smoke=runs/multi-dev/cover4-smoke
rm -rf "$smoke"
"$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm cover_nav --seeds 125025 --count 1 --world $WORLD \
  --output "$smoke" --port "$PORT" > "$smoke.log" 2>&1
echo "$(date +%H:%M) cover4 smoke exit $?"
grep -q '"arm": "cover_nav"' "$smoke/seed-125025/team/team.json" 2>/dev/null || { echo "SMOKE FAILED"; exit 1; }

run() {  # root seed name arm yield
  out="$1/$3-k2"
  if [ -f "$out/DONE" ]; then return; fi
  [ -d "$out" ] && mv "$out" "$out-partial-$(date +%s)"
  MICRODUCK_COVER_YIELD=$5 "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm "$4" --seeds "$2" --count 10 \
    --world $WORLD --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) $out exit $status"
}
dev3=runs/multi-dev/dev3-${WORLD// /x}
run "$dev3" 125020 cover_nav-yield cover_nav 1
"$PY" -X utf8 -m microduck_qwen.team_score "$dev3"/*-k2 --out "$dev3/scores.jsonl"
root=runs/multi-dev/dev4-${WORLD// /x}
mkdir -p "$root"
for entry in "cost_utility cost_utility 1" "multi_semexp multi_semexp 1" "cover_nav cover_nav 1" "cover_nav-noyield cover_nav 0"; do
  set -- $entry
  run "$root" 125030 "$1" "$2" "$3"
done
"$PY" -X utf8 -m microduck_qwen.team_score "$root"/*-k2 --out "$root/scores.jsonl"
echo "MULTI DEV COVER4 DONE"
