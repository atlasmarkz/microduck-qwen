#!/usr/bin/env bash
# Held-out runs of experiments/benchmark-v1/PROTOCOL.md (frozen). One call = one repeat on one platform:
#
#   bash scripts/pipelines/eval-benchmark-v1.sh REPEAT [ARM ...]      # run from the repository root
#
# Arms: b1 (scripted, no VLM), b2 (primitive-only; repeat 1 only), frozen, rules, lora, lora-rules. Default: all.
# Layout seeds 120000-120031 in four groups of eight. A finished group is skipped, so an interrupted repeat resumes.
# Output: runs/bench-v1/rep<REPEAT>/<arm>-<group seed>/ plus meta-<start time>.json (protocol hash, commit, platform, GPU).
# Score:  python -m microduck_qwen.bench_score runs/bench-v1/rep1/* --out experiments/benchmark-v1/heldout/rep1.jsonl
set -u
repeat=${1:?usage: eval-benchmark-v1.sh REPEAT [ARM ...]}; shift
arms=("$@"); [ ${#arms[@]} -eq 0 ] && arms=(b1 b2 frozen rules lora lora-rules)
PY=${PY:-.venv/Scripts/python}
PORT=${PORT:-7931}
EXTRA=${EXTRA:-}   # Colab: EXTRA=--skip-image-hashes (the runtime has the split files, not the 1.8 GB of images)
root="runs/bench-v1/rep$repeat"
mkdir -p "$root"

expected=$(cut -d' ' -f1 experiments/benchmark-v1/PROTOCOL.sha256)
actual=$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" experiments/benchmark-v1/PROTOCOL.md)
[ "$expected" = "$actual" ] || { echo "PROTOCOL.md does not match its frozen hash"; exit 1; }

"$PY" - "$root/meta-$(date +%Y%m%dT%H%M%S).json" "$repeat" <<'EOF'
import json, platform, subprocess, sys, datetime
def run(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except Exception as e: return f"unavailable: {e}"
meta = {"repeat": int(sys.argv[2]), "protocol_sha256": open("experiments/benchmark-v1/PROTOCOL.sha256").read().split()[0],
        "git_commit": run("git", "rev-parse", "HEAD"), "git_dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
        "platform": platform.platform(), "python": platform.python_version(),
        "gpu": run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "adapter_files_sha256": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(__import__("pathlib").Path("adapters/lang-v2").glob("*")) if p.is_file()},
        "started": datetime.datetime.now().isoformat(timespec="seconds")}
json.dump(meta, open(sys.argv[1], "w"), indent=2)
print(json.dumps(meta, indent=2))
EOF

export MICRODUCK_MAP_ESCAPE=0 MICRODUCK_LEGALITY=0
for arm in "${arms[@]}"; do
  export MICRODUCK_TERMINATION=0
  case "$arm" in
    b1)         options=(--free-run --scripted) ;;
    b2)         options=(--primitive-only --max-steps 40); [ "$repeat" = 1 ] || { echo "b2 runs in repeat 1 only"; continue; } ;;
    frozen)     options=(--free-run) ;;
    rules)      options=(--free-run); export MICRODUCK_TERMINATION=1 ;;
    lora)       options=(--free-run --adapter adapters/lang-v2) ;;
    lora-rules) options=(--free-run --adapter adapters/lang-v2); export MICRODUCK_TERMINATION=1 ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  for seed in 120000 120008 120016 120024; do
    out="$root/$arm-$seed"
    if [ -f "$out/DONE" ]; then continue; fi
    if [ -d "$out" ]; then mv "$out" "$out-partial-$(date +%s)"; fi
    "$PY" -X utf8 -u -m microduck_qwen.agent_eval --data data/lang-v2 "${options[@]}" \
      --output "$out" --rollout --scene-mix world --world-level 2 --seed "$seed" \
      --rollout-seeds 8 --task-ids 3 4 --explore-tasks 3 --port "$PORT" $EXTRA && touch "$out/DONE"
  done
done
echo "BENCHMARK-V1 REPEAT $repeat DONE: ${arms[*]}"
