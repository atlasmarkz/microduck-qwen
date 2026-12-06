#!/usr/bin/env bash
# CoVer-Nav (arm cover_nav) on the multi-robot MuJoCo development set, native Windows, one episode at a time.
# 1) smoke: one layout (seed 125000), stops here on a crash;
# 2) the 10-layout selection set (125000-125009), K = 2, into the same root as the other methods, so it is scored
#    against them on the same layouts (PROTOCOL-MULTI section 4; development data only).
set -u
PY=${PY:-.venv/Scripts/python}
WORLD=${WORLD:-3 3}
root=runs/multi-dev/select-${WORLD// /x}
PORT=${PORT:-7931}
export MICRODUCK_TERMINATION=1
smoke=runs/multi-dev/cover-smoke
rm -rf "$smoke"
"$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm cover_nav --seeds 125000 --count 1 --world $WORLD \
  --output "$smoke" --port "$PORT" > "$smoke.log" 2>&1
status=$?
echo "$(date +%H:%M) cover smoke exit $status"
grep -q '"arm": "cover_nav"' "$smoke/seed-125000/team/team.json" 2>/dev/null || { echo "SMOKE FAILED"; exit 1; }
out="$root/cover_nav-k2"
if [ ! -f "$out/DONE" ]; then
  [ -d "$out" ] && mv "$out" "$out-partial-$(date +%s)"
  "$PY" -X utf8 -u -m microduck_qwen.team_run --ducks 2 --arm cover_nav --seeds 125000 --count 10 --world $WORLD \
    --output "$out" --port "$PORT" > "$out.log" 2>&1
  status=$?
  [ $status -eq 0 ] && touch "$out/DONE"
  echo "$(date +%H:%M) cover_nav-k2 exit $status"
fi
"$PY" -X utf8 -m microduck_qwen.team_score "$out" --out "$root/scores-cover_nav.jsonl"
echo "MULTI DEV COVER DONE"
