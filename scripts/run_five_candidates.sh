#!/bin/bash
# Run the five-candidate experiment (generation + judging) and record wall-clock times.
# Usage: bash scripts/run_five_candidates.sh [device]      (device defaults to mps)
# Results go to runs/five_candidates/; timings are appended to runs/five_candidates/timings.csv
set -euo pipefail
cd "$(dirname "$0")/.."

device="${1:-mps}"
out=runs/five_candidates
mkdir -p "$out"
timings="$out/timings.csv"
[ -f "$timings" ] || echo "step,started_at,seconds,device,candidates,output" > "$timings"

run_step() {
    local name="$1" output="$2"; shift 2
    if [ -s "$output" ]; then
        echo "Refusing to overwrite $output - rename or move it first." >&2
        exit 1
    fi
    echo "=== $name started $(date '+%Y-%m-%d %H:%M:%S')"
    local start=$(date +%s) started_at=$(date '+%Y-%m-%d %H:%M:%S')
    "$@"
    local seconds=$(( $(date +%s) - start ))
    local count=$(wc -l < "$output" | tr -d ' ')
    echo "$name,$started_at,$seconds,$device,$count,$output" >> "$timings"
    echo "=== $name finished in ${seconds}s ($count lines written)"
}

run_step generation "$out/candidates_05.jsonl" \
    python scripts/generate_candidates.py --num-candidates 5 --seed 42 --device "$device" \
    --output "$out/candidates_05.jsonl"

run_step judging "$out/candidates_05_judged.jsonl" \
    python scripts/slm_as_judge.py --input "$out/candidates_05.jsonl" --judgments-only \
    --device "$device" --output "$out/candidates_05_judged.jsonl"

echo
echo "Timings saved to $timings:"
cat "$timings"
