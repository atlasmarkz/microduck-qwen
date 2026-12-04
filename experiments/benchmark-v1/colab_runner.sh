#!/usr/bin/env bash
# One held-out repeat on a Colab Linux runtime (AMENDMENT-2), after colab_setup.py:
#
#   nohup bash experiments/benchmark-v1/colab_runner.sh REPEAT [ARM ...] > /content/rep<REPEAT>.log 2>&1 &
#
# Runs scripts/pipelines/eval-benchmark-v1.sh with the runtime's Python and --skip-image-hashes. A packer packs every
# finished seed group (DONE) into /content/results/rep<R>-<arm>-<seed>.tar.gz with the files the scorer and the audit
# need (no images or depth maps), so a reclaimed runtime loses at most the group in progress. To resume on a new runtime,
# recreate each finished group's directory with its DONE marker and run this again: finished groups are skipped.
set -u
repeat=${1:?usage: colab_runner.sh REPEAT [ARM ...]}; shift
cd /content/microduck-qwen
mkdir -p /content/results
export PY=python EXTRA=--skip-image-hashes MUJOCO_GL=egl HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false

pack() {
  for done in runs/bench-v1/rep"$repeat"/*/DONE; do
    [ -f "$done" ] || continue
    group=$(dirname "$done"); name=$(basename "$group")
    out=/content/results/rep"$repeat"-"$name".tar.gz
    [ -f "$out" ] && continue
    (cd "$group" && find . \( -name 'report.json' -o -name 'DONE' -o -name 'simulator-*.json' -o -name 'simulator-*.log' \
        -o -name '*-states.jsonl' -o -name 'episode.json' -o -name 'step-000-truth.json' -o -name 'skill-*.json' \) -print0 \
        | tar --null -czf "$out.partial" -T -) && mv "$out.partial" "$out"
  done
  cp -f runs/bench-v1/rep"$repeat"/meta*.json /content/results/ 2>/dev/null || true
}

( while true; do pack; sleep 60; done ) &
packer=$!
bash scripts/pipelines/eval-benchmark-v1.sh "$repeat" "$@"
status=$?
pack
kill "$packer" 2>/dev/null
echo "COLAB RUNNER REPEAT $repeat EXIT $status"
